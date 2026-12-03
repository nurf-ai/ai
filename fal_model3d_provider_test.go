package ai

import (
	"context"
	"encoding/json"
	"errors"
	"net/http"
	"net/http/httptest"
	"strings"
	"sync/atomic"
	"testing"
	"time"

	"github.com/google/uuid"
)

func TestFalModel3DGenerate(t *testing.T) {
	for _, tc := range []struct {
		model, output, imageKey string
		cost                    float64
	}{
		{"fal-ai/trellis", "model_mesh", "image_url", .02},
		{"fal-ai/trellis-2", "model_glb", "image_url", .35},
		{"fal-ai/hunyuan3d-v21", "model_glb", "input_image_url", .05},
	} {
		t.Run(tc.model, func(t *testing.T) {
			var input map[string]any
			var path string
			srv, polls := newFalTestServer(t, map[string]any{tc.output: map[string]any{"url": "https://example.com/mesh.glb", "file_size": 123}}, func(r *http.Request, body map[string]any) { input = body; path = r.URL.Path })
			defer srv.Close()
			p := NewFalModel3DProvider("test-key", "", WithFalQueueBase(srv.URL), WithFalPollInterval(time.Millisecond))
			var events []UsageEvent
			SetModel3DMeter(p, func(e UsageEvent) { events = append(events, e) })
			caller := uuid.New()
			ctx := WithMeterMetadata(WithMeterCallerID(WithDebugSpanID(WithMeterOperation(context.Background(), "mesh"), "span"), caller), map[string]any{"project": "sample"})
			seed := int64(0)
			res, err := p.Generate(ctx, Model3DRequest{Model: tc.model, Image: []byte("image"), ImageMediaType: "image/png", Prompt: "a vase", Resolution: "1536p", NumInferenceSteps: 16, TextureSize: 2048, TargetVertices: 20000, Seed: &seed})
			if err != nil {
				t.Fatal(err)
			}
			if path != "/"+tc.model || input[tc.imageKey] != "data:image/png;base64,aW1hZ2U=" || input["seed"] != float64(0) || input["prompt"] != nil {
				t.Fatalf("path %q input %+v", path, input)
			}
			if tc.model == "fal-ai/trellis-2" && (input["resolution"] != float64(1536) || input["decimation_target"] != float64(20000) || input["shape_slat_sampling_steps"] != float64(16)) {
				t.Fatalf("trellis 2 input: %+v", input)
			}
			if tc.model == "fal-ai/trellis" && (input["slat_sampling_steps"] != float64(16) || input["resolution"] != nil) {
				t.Fatalf("trellis input: %+v", input)
			}
			if atomic.LoadInt32(polls) < 2 || res.URL != "https://example.com/mesh.glb" || res.Format != "glb" || res.ContentType != "model/gltf-binary" || res.FileSize != 123 || res.Model != tc.model || res.CostUSD != tc.cost || res.ReportedCostUSD != nil || res.FaceCount != 0 {
				t.Fatalf("result %+v", res)
			}
			if len(events) != 1 {
				t.Fatalf("events: %+v", events)
			}
			e := events[0]
			if e.Provider != "fal" || e.Model != tc.model || e.CallerID != caller || e.Operation != "mesh" || e.DebugSpanID != "span" || e.EstimatedCostUSD != tc.cost || e.Metadata["type"] != "model3d_gen" || e.Metadata["project"] != "sample" || e.Metadata["cost_source"] != "estimate" {
				t.Fatalf("event %+v", e)
			}
		})
	}
}

type model3DModeration struct{ input string }

func (m *model3DModeration) Check(_ context.Context, input string) (*ModerationResult, error) {
	m.input = input
	return &ModerationResult{Flagged: true}, nil
}

func TestFalModel3DValidationAndModeration(t *testing.T) {
	p := NewFalModel3DProviderWithClient(NewFalClient("test-key"), "fal-ai/trellis-2")
	for _, req := range []Model3DRequest{{}, {ImageURL: "https://example.com/image.png", Resolution: "999p"}, {ImageURL: "x", NumInferenceSteps: -1}} {
		if _, err := p.Generate(context.Background(), req); err == nil {
			t.Fatalf("accepted invalid request %+v", req)
		}
	}
	m := &model3DModeration{}
	SetModel3DModeration(p, m)
	p.SetMeter(func(UsageEvent) { t.Error("meter called on rejected request") })
	_, err := p.Generate(context.Background(), Model3DRequest{ImageURL: "https://example.com/image.png", Prompt: "blocked prompt"})
	var moderationError *ModerationError
	if !errors.As(err, &moderationError) || m.input != "blocked prompt" {
		t.Fatalf("moderation: %v, input %q", err, m.input)
	}
	input, err := falModel3DInput("fal-ai/trellis", Model3DRequest{ImageURL: "https://example.com/image.png", Image: []byte("ignored")})
	if err != nil || len(input) != 1 || input["image_url"] != "https://example.com/image.png" {
		t.Fatalf("defaults: %+v, %v", input, err)
	}
}

func TestFalModel3DErrors(t *testing.T) {
	for _, tc := range []struct {
		name   string
		output any
		want   string
	}{
		{"missing mesh", map[string]any{}, "no mesh url"},
		{"bad json", json.RawMessage(`[]`), "decode output"},
		{"runner error", nil, "runner exploded"},
	} {
		t.Run(tc.name, func(t *testing.T) {
			srv, _ := newFalTestServer(t, tc.output, nil)
			defer srv.Close()
			p := NewFalModel3DProvider("test-key", "", WithFalQueueBase(srv.URL), WithFalPollInterval(time.Millisecond))
			p.SetMeter(func(UsageEvent) { t.Error("meter called for failed request") })
			_, err := p.Generate(context.Background(), Model3DRequest{ImageURL: "https://example.com/image.png"})
			if err == nil || !strings.Contains(err.Error(), tc.want) {
				t.Fatalf("error %v, want %q", err, tc.want)
			}
		})
	}
}

func TestFalModel3DCancellation(t *testing.T) {
	ctx, cancel := context.WithCancel(context.Background())
	defer cancel()
	var cancelled atomic.Bool
	var base string
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		switch {
		case r.Method == http.MethodPost:
			_ = json.NewEncoder(w).Encode(map[string]string{"request_id": "r", "status_url": base + "/status", "cancel_url": base + "/cancel", "response_url": base + "/result"})
		case r.URL.Path == "/status":
			cancel()
			_ = json.NewEncoder(w).Encode(map[string]string{"status": "IN_QUEUE"})
		case r.URL.Path == "/cancel":
			cancelled.Store(true)
			_, _ = w.Write([]byte(`{}`))
		}
	}))
	defer srv.Close()
	base = srv.URL
	p := NewFalModel3DProvider("test-key", "", WithFalQueueBase(base), WithFalPollInterval(time.Millisecond))
	_, err := p.Generate(ctx, Model3DRequest{ImageURL: "https://example.com/image.png"})
	if !errors.Is(err, context.Canceled) || !cancelled.Load() {
		t.Fatalf("error %v cancelled %v", err, cancelled.Load())
	}
}

func TestModel3DFactoryAndPricing(t *testing.T) {
	p, err := NewModel3DProvider("fal", "test-key", "")
	if err != nil || p.Name() != "fal" || p.Model() != DefaultFalModel3DModel {
		t.Fatalf("factory: %+v %v", p, err)
	}
	if _, err := NewModel3DProvider("unknown", "", ""); err == nil {
		t.Fatal("unknown provider accepted")
	}
	for _, tc := range []struct {
		model, resolution string
		want              float64
	}{
		{"fal-ai/trellis", "", .02}, {"fal-ai/hunyuan3d-v21", "", .05},
		{"fal-ai/trellis-2", "", .30}, {"fal-ai/trellis-2", "512p", .25},
		{"fal-ai/trellis-2", "1024", .30}, {"fal-ai/trellis-2", "1536p", .35},
		{"fal-ai/trellis-2", "invalid", 0}, {"unknown", "", 0},
	} {
		if got := EstimateModel3DCost(tc.model, tc.resolution); got != tc.want {
			t.Errorf("cost(%q,%q)=%v, want %v", tc.model, tc.resolution, got, tc.want)
		}
	}
}
