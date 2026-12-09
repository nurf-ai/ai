package ai

import (
	"errors"
	"net/http"
	"net/url"
	"strings"
)

// googleAPIOrigin is the only origin a Google API key header goes to.
const googleAPIOrigin = "https://generativelanguage.googleapis.com"

// sameOrigin reports whether raw has the scheme and host (port included) of
// origin. A provider's API key goes only to its own origin: never to a URL a
// response named on another host, and never over a downgraded scheme.
func sameOrigin(raw, origin string) bool {
	u, err := url.Parse(raw)
	if err != nil {
		return false
	}
	o, err := url.Parse(origin)
	if err != nil || o.Host == "" {
		return false
	}
	return strings.EqualFold(u.Scheme, o.Scheme) && strings.EqualFold(u.Host, o.Host)
}

// keyGuardedClient returns a copy of c whose redirects drop Authorization and
// the named key headers on any hop that leaves origin, so a redirect can
// never carry the key to another host. c itself is not changed.
func keyGuardedClient(c *http.Client, origin string, keyHeaders ...string) *http.Client {
	guarded := *c
	prev := c.CheckRedirect
	guarded.CheckRedirect = func(req *http.Request, via []*http.Request) error {
		if !sameOrigin(req.URL.String(), origin) {
			req.Header.Del("Authorization")
			for _, h := range keyHeaders {
				req.Header.Del(h)
			}
		}
		if prev != nil {
			return prev(req, via)
		}
		if len(via) >= 10 {
			return errors.New("stopped after 10 redirects")
		}
		return nil
	}
	return &guarded
}
