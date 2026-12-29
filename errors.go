package ai

import (
	"context"
	"errors"
	"net"
	"strings"
	"time"

	anthropic "github.com/anthropics/anthropic-sdk-go"
	openai "github.com/sashabaranov/go-openai"
)

type ErrorKind int

const (
	ErrUnknown ErrorKind = iota
	ErrBilling
	ErrAuth
	ErrRateLimit
	ErrModeration
	ErrProviderDown
	// ErrInvalidInput: the model can't take the request as given (too long,
	// too short, a field it doesn't know). Unlike the others it is the
	// caller's to fix, and the detail says how.
	ErrInvalidInput
	// ErrQuota: the application's own spending limit for this caller is
	// reached. Nothing went to a provider and no provider account is
	// involved; the limit lifts when it resets, and the detail says when.
	ErrQuota
)

// QuotaError is what an application returns, before a call is sent, when
// the caller's own spending limit is reached. Msg is written for the caller
// and safe to show them; RetryAfter is how long until the limit resets (0
// when unknown).
type QuotaError struct {
	Msg        string
	RetryAfter time.Duration
}

func (e *QuotaError) Error() string { return e.Msg }

// InputError is a request a model refuses as given. Providers return it
// before anything is sent (or billed); Field names the input, Msg says what
// to change.
type InputError struct {
	Model string
	Field string
	Msg   string
}

func (e *InputError) Error() string {
	if e.Field == "" {
		return e.Model + ": " + e.Msg
	}
	return e.Model + ": " + e.Field + " " + e.Msg
}

func ClassifyError(err error) (ErrorKind, string) {
	if err == nil {
		return ErrUnknown, ""
	}

	if _, ok := errors.AsType[*ModerationError](err); ok {
		return ErrModeration, "message flagged by content filter"
	}

	if inErr, ok := errors.AsType[*InputError](err); ok {
		return ErrInvalidInput, inErr.Error()
	}

	if qErr, ok := errors.AsType[*QuotaError](err); ok {
		return ErrQuota, qErr.Msg
	}

	if aErr, ok := errors.AsType[*anthropic.Error](err); ok {
		return classifyProvider(aErr.StatusCode, string(aErr.Type()), aErr.Error())
	}

	if oErr, ok := errors.AsType[*openai.APIError](err); ok {
		code, _ := oErr.Code.(string)
		if code == "" {
			code = oErr.Type
		}
		return classifyProvider(oErr.HTTPStatusCode, code, oErr.Error())
	}

	if fErr, ok := errors.AsType[*FalError](err); ok {
		// fal answers a request its input schema rejects with 400/422 and the
		// field-level reasons; that is the caller's to fix, not an outage.
		if (fErr.Status == 400 || fErr.Status == 422) && !outOfCredits(strings.ToLower(fErr.Message)) {
			return ErrInvalidInput, fErr.Endpoint + ": " + fErr.Message
		}
		return classifyHTTP(fErr.Status, fErr.Message)
	}

	if eErr, ok := errors.AsType[*ElevenLabsError](err); ok {
		return classifyElevenLabs(eErr)
	}

	if tErr, ok := errors.AsType[*TypesafeError](err); ok {
		return classifyHTTP(tErr.Status, tErr.Message)
	}

	if errors.Is(err, context.Canceled) || errors.Is(err, context.DeadlineExceeded) {
		return ErrUnknown, "request timed out"
	}
	if nErr, ok := errors.AsType[net.Error](err); ok && nErr.Timeout() {
		return ErrUnknown, "request timed out"
	}

	return ErrUnknown, ""
}

// outOfCredits spots a spent account in a provider's message. Providers say it
// under whatever status suits them — OpenAI as a 429 ("You have no credits
// remaining", "insufficient_quota"), Anthropic as a 400 ("Your credit balance
// is too low", or a spend cap: "You have reached your specified workspace API
// usage limits"), fal as a 403 ("User is locked. Reason: TOP_UP") — so the body
// decides, not the code. Getting this wrong is not cosmetic: a rate limit
// clears by waiting and a spent account never does, and everything downstream
// (retry, hold, what the viewer is told) turns on it. Only whole phrases count:
// a rate-limit message that merely mentions "billing" (a link to the billing
// page, say) must stay a retryable rate limit.
func outOfCredits(lower string) bool {
	for _, sign := range []string{
		"no credits remaining", "insufficient_quota", "exceeded your current quota",
		"credit balance is too low", "insufficient credit", "insufficient balance",
		"out of credits", "not enough credits", "exhausted balance",
		"top_up", "user is locked", "api usage limits",
	} {
		if strings.Contains(lower, sign) {
			return true
		}
	}
	return false
}

// mentionsBilling is the looser reading, trusted only where the status
// already says the account was refused (402, 403): there a word about
// credits or billing tells a spent account from a bad key.
func mentionsBilling(lower string) bool {
	for _, sign := range []string{"credit", "billing", "balance", "payment"} {
		if strings.Contains(lower, sign) {
			return true
		}
	}
	return false
}

// Structured error codes the providers send beside the message: Anthropic's
// error.type, OpenAI's error.code (or error.type when code is empty).
func billingCode(code string) bool {
	switch code {
	case "billing_error", "insufficient_quota":
		return true
	}
	return false
}

func rateLimitCode(code string) bool {
	switch code {
	case "rate_limit_error", "rate_limit_exceeded":
		return true
	}
	return false
}

// classifyElevenLabs reads ElevenLabs' own codes before the status: it
// answers a spent account as 401 quota_exceeded ("You have 3 credits
// remaining, while 120 credits are required"), which by status alone would
// read as a bad key, and a busy service as 429 system_busy.
func classifyElevenLabs(e *ElevenLabsError) (ErrorKind, string) {
	lower := strings.ToLower(e.Message)
	switch strings.ToLower(e.Code) {
	case "quota_exceeded":
		return ErrBilling, ErrBilling.UserMessage()
	case "too_many_concurrent_requests", "system_busy", "rate_limit_exceeded":
		return ErrRateLimit, ErrRateLimit.UserMessage()
	}
	if e.Status == 401 && strings.Contains(lower, "credits remaining") {
		return ErrBilling, ErrBilling.UserMessage()
	}
	return classifyProvider(e.Status, e.Code, e.Message)
}

func classifyHTTP(status int, msg string) (ErrorKind, string) {
	return classifyProvider(status, "", msg)
}

// classifyProvider reads a provider's HTTP failure: the structured code first
// (when the provider sends one), then the status, then whole phrases of the
// message.
func classifyProvider(status int, code, msg string) (ErrorKind, string) {
	lower := strings.ToLower(msg)
	const billing = "AI provider account needs credits — check billing"

	switch {
	case status == 401:
		return ErrAuth, "AI provider API key is invalid or expired"
	case billingCode(code), status == 402:
		return ErrBilling, billing
	case rateLimitCode(code):
		return ErrRateLimit, "AI provider rate limit reached, try again shortly"
	case (status == 403 || status == 400 || status == 429) && outOfCredits(lower):
		return ErrBilling, billing
	case status == 403 && mentionsBilling(lower):
		return ErrBilling, billing
	case status == 403:
		return ErrAuth, "AI provider denied access"
	case status == 429:
		return ErrRateLimit, "AI provider rate limit reached, try again shortly"
	case status >= 500:
		return ErrProviderDown, "AI provider is temporarily unavailable"
	default:
		return ErrUnknown, ""
	}
}

func (k ErrorKind) UserMessage() string {
	switch k {
	case ErrBilling:
		return "AI provider account needs credits — check billing"
	case ErrAuth:
		return "AI provider API key is invalid"
	case ErrRateLimit:
		return "AI provider rate limit reached, try again shortly"
	case ErrModeration:
		return "message flagged by content filter"
	case ErrProviderDown:
		return "AI provider is temporarily unavailable"
	case ErrInvalidInput:
		return "the model can't take this input as given; change it and try again"
	case ErrQuota:
		return "usage limit reached; it lifts when the limit resets"
	default:
		return "something went wrong, please try again"
	}
}

func (k ErrorKind) Retryable() bool {
	return k == ErrRateLimit || k == ErrProviderDown
}

// ViewerMessage is what a person who cannot fix it should read. The provider
// account and its key belong to whoever runs the service, not to the person
// reading, so the only thing worth telling them is whether waiting helps. Billing and
// auth deliberately collapse into one line: "spent" and "bad key" both mean
// the platform's setup is broken, and telling them apart is a free hint about
// somebody's secret. The true cause travels in the logs and in Code().
func (k ErrorKind) ViewerMessage() string {
	switch k {
	case ErrRateLimit, ErrProviderDown:
		return "the model is busy right now — try again in a moment"
	case ErrBilling, ErrAuth:
		return "the model is unavailable right now — this is not your connection, and waiting will not clear it"
	case ErrModeration:
		return "message flagged by content filter"
	case ErrInvalidInput:
		return "the model can't take this input as given; change it and try again"
	case ErrQuota:
		return "you've reached your usage limit for now; it lifts when the limit resets"
	default:
		return "something went wrong, please try again"
	}
}

// ViewerMessageFor is what a person who cannot fix err should read: the
// application's own words for a QuotaError (it wrote them for that person,
// with when the limit resets), the kind's ViewerMessage otherwise.
func ViewerMessageFor(err error) string {
	var qErr *QuotaError
	if errors.As(err, &qErr) && qErr.Msg != "" {
		return qErr.Msg
	}
	kind, _ := ClassifyError(err)
	return kind.ViewerMessage()
}

// Code is the stable, greppable name of what happened: the field to switch on
// in a client, a log query or a dashboard, since the prose deliberately does
// not distinguish. `ai_unavailable` means stop retrying — a person has to fix
// an account somewhere; `ai_busy` clears on its own.
func (k ErrorKind) Code() string {
	switch k {
	case ErrRateLimit, ErrProviderDown:
		return "ai_busy"
	case ErrBilling, ErrAuth:
		return "ai_unavailable"
	case ErrModeration:
		return "ai_flagged"
	case ErrInvalidInput:
		return "ai_invalid_input"
	case ErrQuota:
		return "ai_quota"
	default:
		return "ai_error"
	}
}
