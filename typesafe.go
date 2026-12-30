package ai

import (
	"bytes"
	"context"
	"crypto/rand"
	"encoding/hex"
	"encoding/json"
	"fmt"
	"net/http"
	"strings"

	"go.uber.org/zap"
)

const defaultTypesafeBase = "https://api.typesafe.ai"

// TypesafeDecisionsProvider implements DecisionsProvider using the Typesafe
// Decisions API (Jev model).
type TypesafeDecisionsProvider struct {
	apiKey string
	model  string
	base   string
	http   *http.Client
	meter  MeterHook
}

// TypesafeOption configures a TypesafeDecisionsProvider.
type TypesafeOption func(*TypesafeDecisionsProvider)

// WithTypesafeHTTPClient overrides the HTTP client.
func WithTypesafeHTTPClient(h *http.Client) TypesafeOption {
	return func(p *TypesafeDecisionsProvider) {
		if h != nil {
			p.http = h
		}
	}
}

// WithTypesafeBase overrides the API base URL.
func WithTypesafeBase(base string) TypesafeOption {
	return func(p *TypesafeDecisionsProvider) {
		if base != "" {
			p.base = strings.TrimRight(base, "/")
		}
	}
}

// WithTypesafeModel overrides the model (default "jev-1.14.0").
func WithTypesafeModel(model string) TypesafeOption {
	return func(p *TypesafeDecisionsProvider) {
		if model != "" {
			p.model = model
		}
	}
}

func NewTypesafeDecisionsProvider(apiKey string, opts ...TypesafeOption) *TypesafeDecisionsProvider {
	p := &TypesafeDecisionsProvider{
		apiKey: apiKey,
		model:  "jev-1.14.0",
		base:   defaultTypesafeBase,
		http:   &http.Client{Timeout: decisionsHTTPTimeout},
	}
	for _, o := range opts {
		o(p)
	}
	return p
}

func (p *TypesafeDecisionsProvider) SetMeter(hook MeterHook) { p.meter = hook }

type typesafeRequest struct {
	State     any                          `json:"state"`
	Model     string                       `json:"model"`
	Questions map[string]DecisionsQuestion `json:"questions"`
	Assets    map[string]typesafeAsset     `json:"assets,omitempty"`
}

// typesafeAsset is one image in a request's top-level assets map; its key is
// the reference written in the state where the image belongs.
type typesafeAsset struct {
	Type       string `json:"type"`
	Format     string `json:"format"`
	DataBase64 string `json:"data_base64"`
}

// TypesafeImagesHeader turns image input on for a request that carries assets.
const TypesafeImagesHeader = "TypeSafe-Danger-Zone-Images"

// typesafeImageFormats maps the image media types Typesafe reads to its
// format names: still PNG or JPEG only.
var typesafeImageFormats = map[string]string{"image/png": "png", "image/jpeg": "jpeg", "image/jpg": "jpg"}

// typesafeState moves the image blocks of a state into assets. A
// DecisionsContent or []DecisionsContent state with an image becomes the
// image's reference (a block) or a list of texts and references (a slice);
// any other state is sent as it is, with no assets. Typesafe does not fetch
// URIs, apply EXIF orientation or resize: an image block needs inline base64
// Data of a PNG or JPEG the caller already prepared (each side 280 to 1568 px).
func typesafeState(state any) (any, map[string]typesafeAsset, error) {
	var blocks []DecisionsContent
	single := false
	switch s := state.(type) {
	case DecisionsContent:
		blocks, single = []DecisionsContent{s}, true
	case *DecisionsContent:
		if s == nil {
			return state, nil, nil
		}
		blocks, single = []DecisionsContent{*s}, true
	case []DecisionsContent:
		blocks = s
	default:
		return state, nil, nil
	}
	hasImage := false
	for _, b := range blocks {
		if b.Type == "image" {
			hasImage = true
			break
		}
	}
	if !hasImage {
		return state, nil, nil
	}
	assets := make(map[string]typesafeAsset)
	out := make([]any, 0, len(blocks))
	for i, b := range blocks {
		switch b.Type {
		case "text":
			out = append(out, b.Text)
		case "image":
			format, ok := typesafeImageFormats[strings.ToLower(strings.TrimSpace(b.MIMEType))]
			if !ok {
				return nil, nil, fmt.Errorf("%w: typesafe reads PNG or JPEG images, got %q", ErrFileUnsupported, b.MIMEType)
			}
			if b.Data == "" {
				return nil, nil, fmt.Errorf("%w: typesafe takes an image as inline base64 Data, not a URI", ErrFileUnsupported)
			}
			ref, err := typesafeAssetRef()
			if err != nil {
				return nil, nil, err
			}
			assets[ref] = typesafeAsset{Type: "image", Format: format, DataBase64: b.Data}
			out = append(out, ref)
		default:
			return nil, nil, fmt.Errorf("%w: typesafe state block %d has type %q (text or image)", ErrFileUnsupported, i, b.Type)
		}
	}
	if single {
		return out[0], assets, nil
	}
	return out, assets, nil
}

// typesafeAssetRef is a fresh reference per image per request: Typesafe
// matches references as plain text, so it must not occur anywhere else.
func typesafeAssetRef() (string, error) {
	var b [16]byte
	if _, err := rand.Read(b[:]); err != nil {
		return "", fmt.Errorf("typesafe: image reference: %w", err)
	}
	return "image-" + hex.EncodeToString(b[:]), nil
}

func (p *TypesafeDecisionsProvider) Judge(ctx context.Context, req *DecisionsRequest) (*DecisionsResult, error) {
	if req == nil {
		return nil, fmt.Errorf("typesafe: request is nil")
	}
	state, assets, err := typesafeState(req.State)
	if err != nil {
		return nil, err
	}
	wireReq := typesafeRequest{
		State:     state,
		Model:     p.model,
		Questions: req.Questions,
		Assets:    assets,
	}
	body, err := json.Marshal(wireReq)
	if err != nil {
		return nil, fmt.Errorf("typesafe: encode request: %w", err)
	}

	httpReq, err := http.NewRequestWithContext(ctx, http.MethodPost, p.base+"/v1/systemone", bytes.NewReader(body))
	if err != nil {
		return nil, fmt.Errorf("typesafe: build request: %w", err)
	}
	httpReq.Header.Set("Authorization", "Bearer "+p.apiKey)
	httpReq.Header.Set("Content-Type", "application/json")
	httpReq.Header.Set("Accept", "application/json")
	if len(assets) > 0 {
		httpReq.Header.Set(TypesafeImagesHeader, "true")
	}

	resp, err := p.http.Do(httpReq)
	if err != nil {
		return nil, fmt.Errorf("typesafe: %w", err)
	}
	defer resp.Body.Close() //nolint:errcheck
	data, err := readCapped(resp.Body, maxJSONResponseBytes)
	if err != nil {
		return nil, fmt.Errorf("typesafe: read body: %w", err)
	}

	if resp.StatusCode < 200 || resp.StatusCode >= 300 {
		return nil, &TypesafeError{
			Status:  resp.StatusCode,
			Message: typesafeErrorMessage(data),
		}
	}

	var result DecisionsResult
	if err := json.Unmarshal(data, &result); err != nil {
		return nil, fmt.Errorf("typesafe: decode response: %w", err)
	}

	if result.Model == "" {
		result.Model = p.model
	}
	if p.meter != nil {
		ev := UsageEvent{
			DebugSpanID:      DebugSpanIDFromCtx(ctx),
			CallerID:         MeterCallerIDFromCtx(ctx),
			Provider:         "typesafe",
			Model:            result.Model,
			Operation:        MeterOperationFromCtx(ctx),
			InputTokens:      result.Usage.InputTokens,
			OutputTokens:     result.Usage.OutputTokens,
			TotalTokens:      result.Usage.InputTokens + result.Usage.OutputTokens,
			EstimatedCostUSD: EstimateCostFull(result.Model, result.Usage.InputTokens, result.Usage.OutputTokens, 0, 0),
			Metadata:         mergeMeterMetadata(ctx, nil),
		}
		attachBlocks(ctx, &ev)
		p.meter(ev)
	}

	logger.Debug("typesafe judge",
		zap.String("model", result.Model),
		zap.Int("input_tokens", result.Usage.InputTokens),
		zap.Int("output_tokens", result.Usage.OutputTokens),
		zap.Int("questions", len(result.Answers)),
	)

	return &result, nil
}

// TypesafeError is a non-2xx response from the Typesafe API.
type TypesafeError struct {
	Status  int
	Message string
}

func (e *TypesafeError) Error() string {
	return fmt.Sprintf("typesafe: status %d: %s", e.Status, e.Message)
}

func typesafeErrorMessage(data []byte) string {
	var env struct {
		Error   string `json:"error"`
		Message string `json:"message"`
		Detail  string `json:"detail"`
	}
	if json.Unmarshal(data, &env) == nil {
		for _, s := range []string{env.Error, env.Message, env.Detail} {
			if s != "" {
				return s
			}
		}
	}
	msg := strings.TrimSpace(string(data))
	if msg == "" {
		return "no error detail"
	}
	return truncate(msg, 300)
}
