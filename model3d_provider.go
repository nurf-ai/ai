package ai

import (
	"context"
	"time"
)

// Model3DRequest describes image-to-3D generation. Zero-valued knobs use
// provider defaults. Providers may ignore knobs their models do not support.
type Model3DRequest struct {
	Prompt            string // Optional; image-only models do not use text conditioning.
	ImageURL          string // Public URL or data URI; takes precedence over Image.
	Image             []byte
	ImageMediaType    string // MIME type of Image; detected when empty.
	Resolution        string // Geometry resolution, e.g. "512p", "1024p", "1536p".
	NumInferenceSteps int
	TextureSize       int // Texture width/height in pixels.
	TargetVertices    int // Vertex budget, not a face count.
	Seed              *int64
	Model             string // Per-call endpoint override.
}

// Model3DResult contains a generated mesh. Provider URLs may be temporary.
type Model3DResult struct {
	URL             string
	Data            []byte // Populated by providers returning inline mesh data.
	Format          string // e.g. "glb".
	ContentType     string
	FileName        string
	FileSize        int64
	FaceCount       int // Zero when the provider does not report it; never a requested budget.
	Model           string
	CostUSD         float64  // Reported cost when available, otherwise a catalog estimate.
	ReportedCostUSD *float64 // Nil when the provider does not report billing.
	Elapsed         time.Duration
}

// Model3DProvider generates a 3D mesh from a conditioning image.
type Model3DProvider interface {
	Name() string
	Model() string
	Generate(context.Context, Model3DRequest) (*Model3DResult, error)
}

// Model3DMeterable is implemented by providers that accept a usage hook.
type Model3DMeterable interface{ SetMeter(MeterHook) }

// SetModel3DMeter attaches a meter hook to a supporting provider.
func SetModel3DMeter(p Model3DProvider, hook MeterHook) {
	if p == nil || hook == nil {
		return
	}
	if m, ok := p.(Model3DMeterable); ok {
		m.SetMeter(hook)
	}
}

// SetModel3DModeration attaches text moderation to a supporting provider.
// Image moderation remains the responsibility of the upstream service.
func SetModel3DModeration(p Model3DProvider, m ModerationProvider) {
	if p == nil || m == nil {
		return
	}
	if p, ok := p.(interface{ SetModeration(ModerationProvider) }); ok {
		p.SetModeration(m)
	}
}
