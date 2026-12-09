package ai

import (
	"context"
	"fmt"
	"net/http"
)

// maxVideoFetchBytes bounds a downloaded clip (a 1080p 10 s clip is ~10-30 MB).
const maxVideoFetchBytes int64 = 96 << 20

// fetchVideoBytes downloads a generated clip with key headers so callers that
// only hold the public-looking URL are not stuck with a 403. The URL comes
// from a provider's response, so keyHeaders are sent only when it is on
// keyOrigin (the provider's own API origin), and are dropped on any redirect
// that leaves it. Bounded by maxVideoFetchBytes.
func fetchVideoBytes(ctx context.Context, url, keyOrigin string, keyHeaders map[string]string) ([]byte, error) {
	req, err := http.NewRequestWithContext(ctx, http.MethodGet, url, nil)
	if err != nil {
		return nil, err
	}
	client := mediaFetchClient
	if sameOrigin(url, keyOrigin) {
		names := make([]string, 0, len(keyHeaders))
		for k, v := range keyHeaders {
			req.Header.Set(k, v)
			names = append(names, k)
		}
		client = keyGuardedClient(mediaFetchClient, keyOrigin, names...)
	} else if len(keyHeaders) > 0 {
		logger.Debug("fetch video: url not on the provider origin, fetching without the key")
	}
	resp, err := client.Do(req)
	if err != nil {
		return nil, err
	}
	defer func() { _ = resp.Body.Close() }()
	if resp.StatusCode < 200 || resp.StatusCode >= 300 {
		return nil, fmt.Errorf("fetch video: status %d", resp.StatusCode)
	}
	data, err := readCapped(resp.Body, maxVideoFetchBytes)
	if err != nil {
		return nil, fmt.Errorf("fetch video: %w", err)
	}
	return data, nil
}
