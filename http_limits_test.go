package ai

import (
	"context"
	"errors"
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"
)

// A body over the cap is an error, never a silently truncated payload; a body
// exactly at the cap is read whole.
func TestReadCapped(t *testing.T) {
	data, err := readCapped(strings.NewReader("abcd"), 4)
	if err != nil || string(data) != "abcd" {
		t.Fatalf("at cap: %q %v", data, err)
	}
	if _, err := readCapped(strings.NewReader("abcde"), 4); !errors.Is(err, ErrResponseTooLarge) {
		t.Fatalf("over cap: err = %v, want ErrResponseTooLarge", err)
	}
}

// Every client the package builds itself ends a hung connection.
func TestDefaultHTTPClientsHaveTimeouts(t *testing.T) {
	if c := NewTypesafeDecisionsProvider("k").http; c.Timeout <= 0 {
		t.Fatal("typesafe client has no timeout")
	}
	if c := NewGeminiDecisionsProvider("k").http; c.Timeout <= 0 {
		t.Fatal("gemini decisions client has no timeout")
	}
	if imageGenClient.Timeout <= 0 || mediaFetchClient.Timeout <= 0 {
		t.Fatal("image clients have no timeout")
	}
	// elevenlabs streams text-to-speech to the caller: no overall timeout
	// (it would cut a long stream), but the wait for an answer is bounded.
	c := newElevenLabsClient("k").http
	tr, ok := c.Transport.(*http.Transport)
	if !ok || tr.ResponseHeaderTimeout <= 0 || c.Timeout != 0 {
		t.Fatalf("elevenlabs client: timeout=%v transport=%T", c.Timeout, c.Transport)
	}
}

// A provider answer larger than the cap fails loudly.
func TestFalResponseOverCapIsAnError(t *testing.T) {
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "application/json")
		_, _ = w.Write([]byte(`{"x":"`))
		_, _ = w.Write([]byte(strings.Repeat("a", int(maxJSONResponseBytes))))
		_, _ = w.Write([]byte(`"}`))
	}))
	defer srv.Close()
	c := NewFalClient("k", WithFalQueueBase(srv.URL))
	var out map[string]any
	err := c.do(context.Background(), http.MethodGet, srv.URL+"/x", nil, "m/x", &out)
	if !errors.Is(err, ErrResponseTooLarge) {
		t.Fatalf("err = %v, want ErrResponseTooLarge", err)
	}
}
