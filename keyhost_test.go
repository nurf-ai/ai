package ai

import (
	"context"
	"encoding/json"
	"net/http"
	"net/http/httptest"
	"strings"
	"sync/atomic"
	"testing"
)

// keySink is a host that must never see a provider key.
func keySink(t *testing.T, header string) (*httptest.Server, *atomic.Int32) {
	t.Helper()
	var leaks atomic.Int32
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.Header.Get(header) != "" {
			leaks.Add(1)
		}
		_, _ = w.Write([]byte(`{"status":"COMPLETED"}`))
	}))
	t.Cleanup(srv.Close)
	return srv, &leaks
}

// A queue answer naming follow-up URLs on another host must not lead the
// key there: the client uses the queue's own URLs instead.
func TestFalSubmit_ForeignFollowUpURLsAreReplaced(t *testing.T) {
	sink, leaks := keySink(t, "Authorization")
	queue := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.Method == http.MethodPost {
			_ = json.NewEncoder(w).Encode(map[string]any{
				"request_id": "r", "status_url": sink.URL + "/s",
				"response_url": sink.URL + "/r", "cancel_url": sink.URL + "/c",
			})
			return
		}
		_, _ = w.Write([]byte(`{"status":"COMPLETED"}`))
	}))
	defer queue.Close()

	c := NewFalClient("secret", WithFalQueueBase(queue.URL))
	req, err := c.Submit(context.Background(), "m/x", map[string]any{})
	if err != nil {
		t.Fatal(err)
	}
	for _, u := range []string{req.StatusURL, req.ResponseURL, req.CancelURL} {
		if !strings.HasPrefix(u, queue.URL+"/m/x/requests/r") {
			t.Fatalf("follow-up url %q not on the queue", u)
		}
	}
	if _, err := c.Status(context.Background(), req); err != nil {
		t.Fatal(err)
	}
	if leaks.Load() != 0 {
		t.Fatal("key sent to a foreign host")
	}
}

// A caller-built FalRequest pointing elsewhere is refused before anything is
// sent.
func TestFalDo_RefusesForeignURL(t *testing.T) {
	sink, leaks := keySink(t, "Authorization")
	c := NewFalClient("secret")
	_, err := c.Status(context.Background(), &FalRequest{Endpoint: "m/x", StatusURL: sink.URL + "/s"})
	if err == nil || !strings.Contains(err.Error(), "refusing") {
		t.Fatalf("err = %v, want a refusal", err)
	}
	if leaks.Load() != 0 {
		t.Fatal("key sent to a foreign host")
	}
}

// A redirect from the queue to another host does not carry the key.
func TestFalDo_RedirectDropsKey(t *testing.T) {
	sink, leaks := keySink(t, "Authorization")
	queue := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		http.Redirect(w, r, sink.URL+"/elsewhere", http.StatusFound)
	}))
	defer queue.Close()
	// both on 127.0.0.1, different ports: Go's own redirect rule compares
	// hostnames only and would forward Authorization here
	c := NewFalClient("secret", WithFalQueueBase(queue.URL))
	_, _ = c.Status(context.Background(), &FalRequest{Endpoint: "m/x", StatusURL: queue.URL + "/s"})
	if leaks.Load() != 0 {
		t.Fatal("redirect carried the key to another host")
	}
}

// A video URI on another origin is fetched without the key; a redirect off
// the key origin drops it.
func TestFetchVideoBytes_KeyOnlyToOrigin(t *testing.T) {
	sink, leaks := keySink(t, "x-goog-api-key")
	keys := map[string]string{"x-goog-api-key": "secret"}

	if _, err := fetchVideoBytes(context.Background(), sink.URL+"/v.mp4", googleAPIOrigin, keys); err != nil {
		t.Fatal(err)
	}
	if leaks.Load() != 0 {
		t.Fatal("key sent to a URI off the provider origin")
	}

	var keyed atomic.Int32
	api := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.Header.Get("x-goog-api-key") == "secret" {
			keyed.Add(1)
		}
		http.Redirect(w, r, sink.URL+"/signed.mp4", http.StatusFound)
	}))
	defer api.Close()
	if _, err := fetchVideoBytes(context.Background(), api.URL+"/files/x", api.URL, keys); err != nil {
		t.Fatal(err)
	}
	if keyed.Load() != 1 {
		t.Fatal("the provider origin did not get the key")
	}
	if leaks.Load() != 0 {
		t.Fatal("redirect carried the key to another host")
	}
}

func TestSameOrigin(t *testing.T) {
	for _, tc := range []struct {
		url, origin string
		want        bool
	}{
		{"https://queue.fal.run/a/b", "https://queue.fal.run", true},
		{"https://QUEUE.fal.run/a", "https://queue.fal.run", true},
		{"http://queue.fal.run/a", "https://queue.fal.run", false},
		{"https://queue.fal.run.evil.example/a", "https://queue.fal.run", false},
		{"https://evil.example/queue.fal.run", "https://queue.fal.run", false},
		{"https://queue.fal.run:8443/a", "https://queue.fal.run", false},
		{"https://user@evil.example/a", "https://queue.fal.run", false},
		{"", "https://queue.fal.run", false},
	} {
		if got := sameOrigin(tc.url, tc.origin); got != tc.want {
			t.Errorf("sameOrigin(%q, %q) = %v", tc.url, tc.origin, got)
		}
	}
}
