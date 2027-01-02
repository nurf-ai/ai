package ai

import (
	"context"
	"errors"
	"net/http"
	"strings"
	"testing"
)

type captureRT struct{ req *http.Request }

func (c *captureRT) RoundTrip(r *http.Request) (*http.Response, error) {
	c.req = r
	return nil, errors.New("dial timeout")
}

func TestGeminiVideo_KeyInHeaderNotURL(t *testing.T) {
	const key = "test-secret-key-123"
	p := newGeminiVideoProvider(key, "")
	rt := &captureRT{}
	p.httpClient = &http.Client{Transport: rt}

	_, err := p.Generate(context.Background(), VideoRequest{Prompt: "a cat"})
	if err == nil {
		t.Fatal("want transport error")
	}
	if strings.Contains(err.Error(), key) {
		t.Fatalf("error quotes the key: %v", err)
	}
	if rt.req == nil {
		t.Fatal("no request sent")
	}
	if strings.Contains(rt.req.URL.String(), key) {
		t.Fatalf("key in URL: %s", rt.req.URL)
	}
	if got := rt.req.Header.Get("x-goog-api-key"); got != key {
		t.Fatalf("x-goog-api-key = %q", got)
	}
}
