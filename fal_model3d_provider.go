package ai

import (
	"context"
	"encoding/json"
	"fmt"
	"net/http"
	"strconv"
	"strings"
	"time"
)

// DefaultFalModel3DModel is the default image-to-3D endpoint.
const DefaultFalModel3DModel = "fal-ai/trellis"

// FalModel3DProvider implements queued image-to-3D generation on fal.
// Trellis and Trellis 2 use image_url; legacy Hunyuan endpoints use
// input_image_url. The image-only endpoints ignore Prompt after moderation.
type FalModel3DProvider struct {
	client     *FalClient
	model      string
	meter      MeterHook
	moderation ModerationProvider
}

var _ Model3DProvider = (*FalModel3DProvider)(nil)

// NewFalModel3DProvider creates a fal queue provider.
func NewFalModel3DProvider(apiKey, model string, opts ...FalOption) *FalModel3DProvider {
	return NewFalModel3DProviderWithClient(NewFalClient(apiKey, opts...), model)
}

// NewFalModel3DProviderWithClient uses an existing queue client.
func NewFalModel3DProviderWithClient(client *FalClient, model string) *FalModel3DProvider {
	if model == "" {
		model = DefaultFalModel3DModel
	}
	return &FalModel3DProvider{client: client, model: model}
}

func (p *FalModel3DProvider) Name() string                       { return "fal" }
func (p *FalModel3DProvider) Model() string                      { return p.model }
func (p *FalModel3DProvider) Client() *FalClient                 { return p.client }
func (p *FalModel3DProvider) SetMeter(hook MeterHook)            { p.meter = hook }
func (p *FalModel3DProvider) SetModeration(m ModerationProvider) { p.moderation = m }

// Generate submits an image and polls until the mesh is available. Cancellation
// uses FalClient's best-effort queue cancellation. Cost is estimated: these
// fal output schemas expose neither billing nor mesh face counts.
func (p *FalModel3DProvider) Generate(ctx context.Context, req Model3DRequest) (*Model3DResult, error) {
	endpoint := req.Model
	if endpoint == "" {
		endpoint = p.model
	}
	input, err := falModel3DInput(endpoint, req)
	if err != nil {
		return nil, err
	}
	if err := checkModeration(ctx, p.moderation, req.Prompt); err != nil {
		return nil, err
	}
	start := time.Now()
	raw, err := p.client.Run(ctx, endpoint, input)
	if err != nil {
		return nil, fmt.Errorf("fal model3d generate: %w", err)
	}
	var out struct {
		ModelMesh falFile `json:"model_mesh"`
		ModelGLB  falFile `json:"model_glb"`
	}
	if err := json.Unmarshal(raw, &out); err != nil {
		return nil, fmt.Errorf("fal model3d decode output: %w", err)
	}
	file := out.ModelGLB
	if file.URL == "" {
		file = out.ModelMesh
	}
	if file.URL == "" {
		return nil, fmt.Errorf("fal model3d generate: no mesh url in output")
	}
	res := &Model3DResult{
		URL: file.URL, Format: "glb", ContentType: file.ContentType,
		FileName: file.FileName, FileSize: file.FileSize, Model: endpoint,
		CostUSD: EstimateModel3DCost(endpoint, req.Resolution), Elapsed: time.Since(start),
	}
	if res.ContentType == "" {
		res.ContentType = "model/gltf-binary"
	}
	if p.meter != nil {
		p.meter(UsageEvent{
			DebugSpanID: DebugSpanIDFromCtx(ctx), CallerID: MeterCallerIDFromCtx(ctx),
			Provider: p.Name(), Model: endpoint, Operation: MeterOperationFromCtx(ctx),
			EstimatedCostUSD: res.CostUSD,
			Metadata: mergeMeterMetadata(ctx, map[string]any{
				"type": "model3d_gen", "format": res.Format, "resolution": req.Resolution,
				"cost_source": "estimate", "elapsed_ms": res.Elapsed.Milliseconds(),
			}),
		})
	}
	return res, nil
}

func falModel3DInput(endpoint string, req Model3DRequest) (map[string]any, error) {
	imageURL := req.ImageURL
	if imageURL == "" && len(req.Image) > 0 {
		mt := req.ImageMediaType
		if mt == "" {
			mt = http.DetectContentType(req.Image)
		}
		imageURL = DataURI(mt, req.Image)
	}
	if imageURL == "" {
		return nil, fmt.Errorf("fal model3d generate: image is required")
	}
	if req.NumInferenceSteps < 0 || req.TextureSize < 0 || req.TargetVertices < 0 {
		return nil, fmt.Errorf("fal model3d generate: quality settings must be nonnegative")
	}
	imageKey := "image_url"
	if strings.HasPrefix(endpoint, "fal-ai/hunyuan3d") {
		imageKey = "input_image_url"
	}
	input := map[string]any{imageKey: imageURL}
	if req.Seed != nil {
		input["seed"] = *req.Seed
	}
	switch endpoint {
	case "fal-ai/trellis", "fal-ai/trellis-2":
		if req.TextureSize > 0 {
			input["texture_size"] = req.TextureSize
		}
		if req.NumInferenceSteps > 0 {
			input["ss_sampling_steps"] = req.NumInferenceSteps
			if endpoint == "fal-ai/trellis" {
				input["slat_sampling_steps"] = req.NumInferenceSteps
			} else {
				input["shape_slat_sampling_steps"] = req.NumInferenceSteps
				input["tex_slat_sampling_steps"] = req.NumInferenceSteps
			}
		}
		if endpoint == "fal-ai/trellis-2" {
			if req.Resolution != "" {
				resolution := strings.TrimSuffix(req.Resolution, "p")
				if resolution != "512" && resolution != "1024" && resolution != "1536" {
					return nil, fmt.Errorf("fal model3d generate: unsupported resolution %q", req.Resolution)
				}
				n, _ := strconv.Atoi(resolution)
				input["resolution"] = n
			}
			if req.TargetVertices > 0 {
				input["decimation_target"] = req.TargetVertices
			}
		}
	}
	return input, nil
}
