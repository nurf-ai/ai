package ai

import (
	"errors"
	"fmt"
	"io"
	"net/http"
	"time"
)

// Default timeouts for the clients this package builds itself. Each is set
// above what the provider really takes, so a slow answer is never cut short,
// while a hung connection still ends. A caller's own client
// (With…HTTPClient) and the ctx deadline still take precedence.
const (
	// decisionsHTTPTimeout bounds one Decisions call (a classification that
	// answers in seconds).
	decisionsHTTPTimeout = 2 * time.Minute
	// imageGenHTTPTimeout bounds a synchronous image generation or edit
	// (gpt-image and the OpenRouter-routed models take up to a few minutes
	// at high quality).
	imageGenHTTPTimeout = 5 * time.Minute
	// mediaFetchHTTPTimeout bounds a download of a generated file from a
	// provider's CDN.
	mediaFetchHTTPTimeout = 3 * time.Minute
	// audioHeaderTimeout bounds the wait for an audio API to start answering
	// (speech-to-text of a long file answers only once it is transcribed).
	// The body itself is not time-bounded: a text-to-speech answer is handed
	// to the caller as a stream, so only ctx ends it.
	audioHeaderTimeout = 5 * time.Minute
)

// Body caps for provider responses: generous, and an error when exceeded,
// never a silent truncation.
const (
	maxJSONResponseBytes  int64 = 8 << 20
	maxImageResponseBytes int64 = 50 << 20
	maxAudioResponseBytes int64 = 50 << 20
	// a video API may return the clip inline as base64 (4/3 of the bytes)
	maxInlineVideoResponseBytes       = maxVideoFetchBytes * 2
	maxErrorResponseBytes       int64 = 1 << 20
)

// ErrResponseTooLarge is wrapped by the error returned when a provider's
// response body is larger than this package accepts.
var ErrResponseTooLarge = errors.New("ai: response body too large")

var (
	imageGenClient   = &http.Client{Timeout: imageGenHTTPTimeout}
	mediaFetchClient = &http.Client{Timeout: mediaFetchHTTPTimeout}
)

// readCapped reads all of r, failing with ErrResponseTooLarge when it holds
// more than limit bytes.
func readCapped(r io.Reader, limit int64) ([]byte, error) {
	data, err := io.ReadAll(io.LimitReader(r, limit+1))
	if err != nil {
		return nil, err
	}
	if int64(len(data)) > limit {
		return nil, fmt.Errorf("%w: over %d bytes", ErrResponseTooLarge, limit)
	}
	return data, nil
}

// newAudioHTTPClient is a client with dial, TLS and response-header
// timeouts but no overall one, for answers streamed back to the caller.
func newAudioHTTPClient() *http.Client {
	t := http.DefaultTransport.(*http.Transport).Clone()
	t.ResponseHeaderTimeout = audioHeaderTimeout
	return &http.Client{Transport: t}
}
