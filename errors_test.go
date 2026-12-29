package ai

import (
	"context"
	"errors"
	"fmt"
	"testing"
	"time"
)

// A request the model refuses as given is the caller's to fix: it must not
// read as an outage or a spent account, and the detail must say what to change.
func TestClassify_InvalidInput(t *testing.T) {
	for _, tc := range []struct {
		name string
		err  error
		want string
	}{
		{"checked before sending", &InputError{Model: "m/x", Field: "prompt", Msg: "must be at most 5 characters"}, "m/x: prompt must be at most 5 characters"},
		{"fal schema 422", &FalError{Status: 422, Endpoint: "m/x", Message: "prompt: String should have at most 5000 characters"}, "m/x: prompt: String should have at most 5000 characters"},
		{"fal 400", &FalError{Status: 400, Endpoint: "m/x", Message: "image_url: invalid url"}, "m/x: image_url: invalid url"},
	} {
		t.Run(tc.name, func(t *testing.T) {
			kind, detail := ClassifyError(fmt.Errorf("wrapped: %w", tc.err))
			if kind != ErrInvalidInput || detail != tc.want {
				t.Fatalf("got %v %q, want ErrInvalidInput %q", kind, detail, tc.want)
			}
			if kind.Retryable() || kind.Code() != "ai_invalid_input" {
				t.Fatalf("Retryable=%v Code=%q", kind.Retryable(), kind.Code())
			}
		})
	}
	// a spent fal account still reads as billing, whatever the status
	if kind, _ := ClassifyError(&FalError{Status: 400, Endpoint: "m/x", Message: "User is locked. Reason: TOP_UP"}); kind != ErrBilling {
		t.Fatalf("spent account = %v, want ErrBilling", kind)
	}
}

// A limit the application set for the caller is neither an outage nor a
// spent provider account: it must not be retried in a loop, and the
// application's own message (when it resets) is the detail.
func TestClassify_Quota(t *testing.T) {
	err := fmt.Errorf("guard: %w", &QuotaError{Msg: "daily limit reached; resets at 00:00 UTC", RetryAfter: time.Hour})
	kind, detail := ClassifyError(err)
	if kind != ErrQuota || detail != "daily limit reached; resets at 00:00 UTC" {
		t.Fatalf("got %v %q, want ErrQuota with the application's message", kind, detail)
	}
	if kind.Retryable() || kind.Code() != "ai_quota" {
		t.Fatalf("Retryable=%v Code=%q", kind.Retryable(), kind.Code())
	}
	if kind.ViewerMessage() == ErrUnknown.ViewerMessage() || kind.UserMessage() == ErrUnknown.UserMessage() {
		t.Fatal("quota reads as a generic failure")
	}
	if got := ViewerMessageFor(err); got != "daily limit reached; resets at 00:00 UTC" {
		t.Fatalf("ViewerMessageFor = %q, want the application's message", got)
	}
	if got := ViewerMessageFor(&FalError{Status: 503, Message: "down"}); got != ErrProviderDown.ViewerMessage() {
		t.Fatalf("ViewerMessageFor(outage) = %q", got)
	}
}

// A spent account and a rate limit arrive under the same status from some
// providers, and mean opposite things: one clears by waiting, the other never
// does. The body decides.
func TestClassify_SpentAccountIsNotARateLimit(t *testing.T) {
	for _, tc := range []struct {
		name   string
		status int
		msg    string
		want   ErrorKind
	}{
		{"openai 429 out of credits", 429, "You have no credits remaining. Add credits to continue using the API at https://platform.openai.com/settings/organization/billing/.", ErrBilling},
		{"openai 429 quota", 429, "You exceeded your current quota, please check your plan and billing details", ErrBilling},
		{"openai insufficient_quota code", 429, "error, status code: 429, type: insufficient_quota", ErrBilling},
		{"a real rate limit", 429, "Rate limit reached for gpt-5 in organization org-x on tokens per min", ErrRateLimit},
		{"fal balance lock", 403, "User is locked. Reason: TOP_UP", ErrBilling},
		{"a plain 403", 403, "forbidden", ErrAuth},
		{"bad key", 401, "Incorrect API key provided", ErrAuth},
		{"provider down", 503, "upstream unavailable", ErrProviderDown},
	} {
		t.Run(tc.name, func(t *testing.T) {
			got, msg := classifyHTTP(tc.status, tc.msg)
			if got != tc.want {
				t.Fatalf("kind = %v, want %v (%q)", got, tc.want, msg)
			}
			// Retryable must follow the kind: waiting only ever helps a
			// transient one, and a worker that retries a spent account spins
			// forever.
			if want := tc.want == ErrRateLimit || tc.want == ErrProviderDown; got.Retryable() != want {
				t.Fatalf("Retryable() = %v, want %v", got.Retryable(), want)
			}
		})
	}
}

// A viewer is told whether waiting helps and nothing else; billing and auth
// must be indistinguishable to them, and neither may name money or a key.
func TestViewerMessage_TellsRetryAndNothingElse(t *testing.T) {
	if ErrBilling.ViewerMessage() != ErrAuth.ViewerMessage() {
		t.Fatal("a viewer must not be able to tell a spent account from a bad key")
	}
	for _, k := range []ErrorKind{ErrBilling, ErrAuth, ErrRateLimit, ErrProviderDown} {
		msg := k.ViewerMessage()
		for _, leak := range []string{"credit", "billing", "key", "quota", "openai", "anthropic"} {
			if containsFold(msg, leak) {
				t.Fatalf("%v leaks %q to a viewer: %q", k, leak, msg)
			}
		}
	}
	if ErrBilling.Code() != ErrAuth.Code() || ErrBilling.Code() != "ai_unavailable" {
		t.Fatalf("codes: billing=%q auth=%q", ErrBilling.Code(), ErrAuth.Code())
	}
	if ErrRateLimit.Code() != "ai_busy" {
		t.Fatalf("rate limit code = %q", ErrRateLimit.Code())
	}
	// The operator's line still says the true thing — that is the whole point
	// of keeping two.
	if !containsFold(ErrBilling.UserMessage(), "credits") {
		t.Fatalf("operator message = %q", ErrBilling.UserMessage())
	}
}

func containsFold(s, sub string) bool {
	return len(sub) > 0 && len(s) >= len(sub) && indexFold(s, sub) >= 0
}

func indexFold(s, sub string) int {
	ls, lsub := lower(s), lower(sub)
	for i := 0; i+len(lsub) <= len(ls); i++ {
		if ls[i:i+len(lsub)] == lsub {
			return i
		}
	}
	return -1
}

func lower(s string) string {
	b := []byte(s)
	for i, c := range b {
		if c >= 'A' && c <= 'Z' {
			b[i] = c + 32
		}
	}
	return string(b)
}

// A rate limit that only mentions a billing word (a link to the billing page,
// a note about the plan) must stay a retryable rate limit; loose words count
// only where the status already says the account was refused.
func TestClassify_RateLimitMentioningBillingStaysRetryable(t *testing.T) {
	for _, tc := range []struct {
		name   string
		status int
		code   string
		msg    string
		want   ErrorKind
	}{
		{"429 mentions billing page", 429, "", "Rate limit reached. See https://example.com/settings/billing for limits", ErrRateLimit},
		{"429 mentions credit tier", 429, "", "Too many requests for your credit tier, slow down", ErrRateLimit},
		{"429 mentions balance", 429, "", "requests per minute exceeded; load balancer busy", ErrRateLimit},
		{"400 mentions balance", 400, "", "messages: unbalanced brackets in tool input", ErrUnknown},
		{"anthropic 400 credit balance", 400, "invalid_request_error", "Your credit balance is too low to access the API.", ErrBilling},
		{"anthropic billing_error", 400, "billing_error", "account problem", ErrBilling},
		{"anthropic 400 workspace spend cap", 400, "invalid_request_error", "You have reached your specified workspace API usage limits. You will regain access on 2027-01-01 at 00:00 UTC.", ErrBilling},
		{"anthropic rate_limit_error naming credits", 429, "rate_limit_error", "rate limit for credit-based org", ErrRateLimit},
		{"openai insufficient_quota code", 429, "insufficient_quota", "error, status code: 429", ErrBilling},
		{"openai rate_limit_exceeded code", 429, "rate_limit_exceeded", "check billing for higher limits", ErrRateLimit},
		{"402", 402, "", "payment required", ErrBilling},
		{"403 billing word", 403, "", "account billing suspended", ErrBilling},
	} {
		t.Run(tc.name, func(t *testing.T) {
			got, _ := classifyProvider(tc.status, tc.code, tc.msg)
			if got != tc.want {
				t.Fatalf("kind = %v, want %v", got, tc.want)
			}
		})
	}
}

// Context errors are matched by identity, not by text: a wrapped deadline is
// a timeout, and a provider message that quotes the phrase is not.
func TestClassify_ContextErrorsByIdentity(t *testing.T) {
	for _, err := range []error{
		fmt.Errorf("call: %w", context.Canceled),
		fmt.Errorf("call: %w", context.DeadlineExceeded),
	} {
		if kind, detail := ClassifyError(err); kind != ErrUnknown || detail != "request timed out" {
			t.Fatalf("%v → %v %q", err, kind, detail)
		}
	}
	if _, detail := ClassifyError(errors.New("upstream said: context deadline exceeded")); detail != "" {
		t.Fatalf("plain text matched as a timeout: %q", detail)
	}
}

// ElevenLabs names the failure in a code beside the status, and its status
// alone misleads: a spent account is a 401, which would read as a bad key and
// never fail over to a stand-in.
func TestClassify_ElevenLabs(t *testing.T) {
	for _, tc := range []struct {
		name string
		err  *ElevenLabsError
		want ErrorKind
	}{
		{"spent account", &ElevenLabsError{Status: 401, Code: "quota_exceeded", Message: "This request exceeds your quota of 10000. You have 3 credits remaining, while 120 credits are required for this request."}, ErrBilling},
		{"spent account, no code", &ElevenLabsError{Status: 401, Message: "You have 0 credits remaining, while 40 credits are required"}, ErrBilling},
		{"payment required", &ElevenLabsError{Status: 402, Code: "payment_required", Message: "payment required"}, ErrBilling},
		{"bad key", &ElevenLabsError{Status: 401, Code: "invalid_api_key", Message: "Invalid API key"}, ErrAuth},
		{"concurrency", &ElevenLabsError{Status: 429, Code: "too_many_concurrent_requests", Message: "too many concurrent requests"}, ErrRateLimit},
		{"busy", &ElevenLabsError{Status: 429, Code: "system_busy", Message: "our servers are experiencing high traffic"}, ErrRateLimit},
		{"outage", &ElevenLabsError{Status: 503, Message: "service unavailable"}, ErrProviderDown},
		{"unknown voice", &ElevenLabsError{Status: 404, Code: "voice_not_found", Message: "A voice with voice_id 'nope' was not found."}, ErrUnknown},
	} {
		t.Run(tc.name, func(t *testing.T) {
			if kind, _ := ClassifyError(fmt.Errorf("elevenlabs tts: %w", tc.err)); kind != tc.want {
				t.Fatalf("got %v, want %v", kind, tc.want)
			}
		})
	}
}
