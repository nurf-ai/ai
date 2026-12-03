package ai

import (
	_ "embed"
	"encoding/json"
	"maps"
	"sort"
	"strings"

	"go.uber.org/zap"
)

var unknownModelHook func(model string)

func SetUnknownModelHook(hook func(model string)) { unknownModelHook = hook }

func PricingTable() map[string]modelPricing {
	out := make(map[string]modelPricing, len(pricingTable))
	maps.Copy(out, pricingTable)
	return out
}

// PricingDynamic marks a models.json entry priced at request time: the
// provider reports each call's cost (OpenRouter's usage.cost), so the entry
// carries no rates. Set as "pricing": "dynamic".
const PricingDynamic = "dynamic"

type modelPricing struct {
	// FlatPerModel3D prices one generated mesh; the base rate is the endpoint default.
	FlatPerModel3D             float64            `json:"flat_per_model3d,omitempty"`
	FlatPerModel3DByResolution map[string]float64 `json:"flat_per_model3d_by_resolution,omitempty"`
	// Pricing is "" for the static rates below, or PricingDynamic.
	Pricing                    string             `json:"pricing,omitempty"`
	InputPerMillion            float64            `json:"input_per_million"`
	OutputPerMillion           float64            `json:"output_per_million"`
	CacheCreationPerMillion    float64            `json:"cache_creation_per_million,omitempty"`
	CacheReadPerMillion        float64            `json:"cache_read_per_million,omitempty"`
	FlatPerImage               float64            `json:"flat_per_image,omitempty"`
	MaxInputTokens             int64              `json:"max_input_tokens,omitempty"`
	PerVideoSecond             float64            `json:"per_video_second,omitempty"`
	PerVideoSecondByResolution map[string]float64 `json:"per_video_second_by_resolution,omitempty"`
	// ImageInputPerMillion prices input image tokens (image edits) when
	// they bill differently from text input; 0 = InputPerMillion.
	ImageInputPerMillion  float64 `json:"image_input_per_million,omitempty"`
	ImageOutputPerMillion float64 `json:"image_output_per_million,omitempty"`
	VideoOutputPerMillion float64 `json:"video_output_per_million,omitempty"`
	// TTSPerMillionChars prices text-to-speech by input character; the
	// speech endpoint returns no usage, so characters are the only signal.
	TTSPerMillionChars float64 `json:"tts_per_million_chars,omitempty"`
	// AudioInputPerMillion / AudioOutputPerMillion price audio tokens in
	// realtime (voice) models separately from text tokens. Transcription
	// models billed by token price audio input only.
	AudioInputPerMillion  float64 `json:"audio_input_per_million,omitempty"`
	AudioOutputPerMillion float64 `json:"audio_output_per_million,omitempty"`
	// PerAudioSecond prices sound-effect generation by output duration.
	PerAudioSecond float64 `json:"per_audio_second,omitempty"`
	// FlatPerTrack prices one generated song or instrumental track,
	// whatever its length.
	FlatPerTrack float64 `json:"flat_per_track,omitempty"`
	// STTPerMinute prices speech-to-text by minute of input audio: models
	// billed by duration, and a token-billed one whose call reports no tokens.
	STTPerMinute float64 `json:"stt_per_minute,omitempty"`
}

// IsDynamicPricing reports whether model is priced by the cost its provider
// reports per call rather than by models.json rates.
func IsDynamicPricing(model string) bool {
	return pricingTable[model].Pricing == PricingDynamic
}

// IsTTSModel reports whether model is priced per character of speech input.
func IsTTSModel(model string) bool {
	p, ok := pricingTable[model]
	return ok && p.TTSPerMillionChars > 0
}

// IsVideoModel reports whether model is priced per second of video.
func IsVideoModel(model string) bool {
	p, ok := pricingTable[model]
	return ok && p.PerVideoSecond > 0
}

// VideoModels lists every priced video model id, sorted.
func VideoModels() []string {
	var out []string
	for m, p := range pricingTable {
		if p.PerVideoSecond > 0 {
			out = append(out, m)
		}
	}
	sort.Strings(out)
	return out
}

//go:embed models.json
var pricingJSON []byte

var pricingTable map[string]modelPricing
var modelCompany map[string]string

// ModelCompany returns the models.json group a model id belongs to ("fal",
// "gemini", "minimax", …), or "" for an unknown model.
func ModelCompany(model string) string { return modelCompany[model] }

func init() {
	var grouped map[string]map[string]modelPricing
	if err := json.Unmarshal(pricingJSON, &grouped); err != nil {
		panic("ai: parse models.json: " + err.Error())
	}
	pricingTable = make(map[string]modelPricing)
	modelCompany = make(map[string]string)
	modelMaxInputTokens = make(map[string]int64)
	for company, models := range grouped {
		for model, pricing := range models {
			if pricing.Pricing != "" && pricing.Pricing != PricingDynamic {
				panic("ai: models.json: " + model + ": unknown pricing " + pricing.Pricing)
			}
			pricingTable[model] = pricing
			modelCompany[model] = company
			if pricing.MaxInputTokens > 0 {
				modelMaxInputTokens[company+"/"+model] = pricing.MaxInputTokens
			}
		}
	}
}

func EstimateCostFull(model string, in, out, cw, cr int) float64 {
	p, ok := pricingTable[model]
	if !ok {
		logger.Warn("unknown model — cost recorded as 0",
			zap.String("model", model), zap.Int("in", in), zap.Int("out", out), zap.Int("cw", cw), zap.Int("cr", cr))
		if unknownModelHook != nil {
			unknownModelHook(model)
		}
		return 0
	}
	if p.Pricing == PricingDynamic {
		logger.Warn("dynamic-priced model reported no cost — cost recorded as 0",
			zap.String("model", model), zap.Int("in", in), zap.Int("out", out))
		return 0
	}
	if p.FlatPerImage > 0 {
		return p.FlatPerImage
	}
	return (float64(in)*p.InputPerMillion +
		float64(out)*p.OutputPerMillion +
		float64(cw)*p.CacheCreationPerMillion +
		float64(cr)*p.CacheReadPerMillion) / 1_000_000
}

// estimateCostCacheInPrompt prices a call whose provider counts cache reads
// and cache writes inside the prompt total (OpenAI, Gemini). EstimateCostFull
// takes in without them (Anthropic's shape), so handing it the prompt total
// plus the cached count would price the cached share twice. Here each prompt
// token is priced once: reads at the cache-read rate, writes at the
// cache-write rate, the rest at the input rate. A model with no cache-read
// (or cache-write) rate prices those tokens as ordinary input, never as
// free. Negative counts read as 0 and the ordinary part is clamped at 0, so
// counts that do not add up never give a negative cost.
func estimateCostCacheInPrompt(model string, prompt, out, cacheWrite, cacheRead int) float64 {
	p := pricingTable[model]
	prompt, out = max(prompt, 0), max(out, 0)
	cacheWrite, cacheRead = max(cacheWrite, 0), max(cacheRead, 0)
	if p.CacheReadPerMillion <= 0 {
		cacheRead = 0
	}
	if p.CacheCreationPerMillion <= 0 {
		cacheWrite = 0
	}
	ordinary := max(prompt-cacheRead-cacheWrite, 0)
	return EstimateCostFull(model, ordinary, out, cacheWrite, cacheRead)
}

// EstimateVideoCost prices seconds of generated video for a per-second model.
// resolution selects a per-resolution rate when the table has one; otherwise
// the base rate applies. Unknown models are recorded as 0 (and reported via
// the unknown-model hook), like EstimateCostFull.
func EstimateVideoCost(model string, seconds float64, resolution string) float64 {
	p, ok := pricingTable[model]
	if !ok {
		logger.Warn("unknown video model — cost recorded as 0", zap.String("model", model), zap.Float64("seconds", seconds))
		if unknownModelHook != nil {
			unknownModelHook(model)
		}
		return 0
	}
	rate := p.PerVideoSecond
	if r, ok := p.PerVideoSecondByResolution[resolution]; ok && r > 0 {
		rate = r
	}
	if rate <= 0 || seconds <= 0 {
		return 0
	}
	return rate * seconds
}

// EstimateVideoCostByTokens prices a video generation from actual token
// counts returned by the provider. Falls back to 0 when the model has no
// per-token video pricing.
func EstimateVideoCostByTokens(model string, inputTokens, videoOutputTokens int) float64 {
	p, ok := pricingTable[model]
	if !ok || p.VideoOutputPerMillion <= 0 {
		return 0
	}
	cost := float64(videoOutputTokens) * p.VideoOutputPerMillion / 1_000_000
	if p.InputPerMillion > 0 {
		cost += float64(inputTokens) * p.InputPerMillion / 1_000_000
	}
	return cost
}

// EstimateTTSCost prices a speech synthesis from its input character count.
// Unknown models are recorded as 0 (and reported via the unknown-model
// hook), like EstimateCostFull.
func EstimateTTSCost(model string, chars int) float64 {
	p, ok := pricingTable[model]
	if !ok {
		logger.Warn("unknown tts model — cost recorded as 0", zap.String("model", model), zap.Int("chars", chars))
		if unknownModelHook != nil {
			unknownModelHook(model)
		}
		return 0
	}
	if p.TTSPerMillionChars <= 0 || chars <= 0 {
		return 0
	}
	return float64(chars) * p.TTSPerMillionChars / 1_000_000
}

// EstimateRealtimeCost prices a realtime voice response from its text and
// audio token counts. Text tokens use the standard input/output rates; audio
// tokens use the audio-specific rates.
func EstimateRealtimeCost(model string, textIn, textOut, audioIn, audioOut int) float64 {
	p, ok := pricingTable[model]
	if !ok {
		logger.Warn("unknown realtime model — cost recorded as 0", zap.String("model", model))
		if unknownModelHook != nil {
			unknownModelHook(model)
		}
		return 0
	}
	return (float64(textIn)*p.InputPerMillion +
		float64(textOut)*p.OutputPerMillion +
		float64(audioIn)*p.AudioInputPerMillion +
		float64(audioOut)*p.AudioOutputPerMillion) / 1_000_000
}

// EstimateAudioCost prices a sound-effect generation from its output
// duration. Unknown models are recorded as 0.
func EstimateAudioCost(model string, seconds float64) float64 {
	p, ok := pricingTable[model]
	if !ok {
		logger.Warn("unknown audio model — cost recorded as 0", zap.String("model", model), zap.Float64("seconds", seconds))
		if unknownModelHook != nil {
			unknownModelHook(model)
		}
		return 0
	}
	if p.PerAudioSecond <= 0 || seconds <= 0 {
		return 0
	}
	return p.PerAudioSecond * seconds
}

// EstimateSTTCost prices a transcription from its input audio duration.
// Unknown models are recorded as 0 (and reported via the unknown-model hook).
func EstimateSTTCost(model string, seconds float64) float64 {
	p, ok := pricingTable[model]
	if !ok {
		logger.Warn("unknown stt model — cost recorded as 0", zap.String("model", model), zap.Float64("seconds", seconds))
		if unknownModelHook != nil {
			unknownModelHook(model)
		}
		return 0
	}
	if p.STTPerMinute <= 0 || seconds <= 0 {
		return 0
	}
	return p.STTPerMinute * seconds / 60
}

// estimateSTTCostByTokens prices a transcription from the tokens the API
// reported: audio and text input at their own rates, plus the text output.
// ok is false when the model has no audio token price (it bills by minute of
// audio), and the caller prices the seconds with EstimateSTTCost instead.
func estimateSTTCostByTokens(model string, audioIn, textIn, out int) (usd float64, ok bool) {
	p, found := pricingTable[model]
	if !found || p.AudioInputPerMillion <= 0 {
		return 0, false
	}
	return (float64(audioIn)*p.AudioInputPerMillion +
		float64(textIn)*p.InputPerMillion +
		float64(out)*p.OutputPerMillion) / 1_000_000, true
}

// IsAudioModel reports whether model is priced per second of audio output.
func IsAudioModel(model string) bool {
	p, ok := pricingTable[model]
	return ok && p.PerAudioSecond > 0
}

// EstimateMusicCost prices one song or instrumental track. Unknown models
// are recorded as 0 (and reported via the unknown-model hook).
func EstimateMusicCost(model string) float64 {
	p, ok := pricingTable[model]
	if !ok {
		logger.Warn("unknown music model — cost recorded as 0", zap.String("model", model))
		if unknownModelHook != nil {
			unknownModelHook(model)
		}
		return 0
	}
	return p.FlatPerTrack
}

// IsMusicModel reports whether model is priced per generated track.
func IsMusicModel(model string) bool {
	p, ok := pricingTable[model]
	return ok && p.FlatPerTrack > 0
}

// MusicModels lists every priced music model id, sorted.
func MusicModels() []string {
	var out []string
	for m, p := range pricingTable {
		if p.FlatPerTrack > 0 {
			out = append(out, m)
		}
	}
	sort.Strings(out)
	return out
}

// IsRealtimeModel reports whether model prices audio tokens both ways, as
// realtime voice models do; a transcription model prices audio input only.
func IsRealtimeModel(model string) bool {
	p, ok := pricingTable[model]
	return ok && p.AudioInputPerMillion > 0 && p.AudioOutputPerMillion > 0
}

// EstimateImageCostByTokens prices an image generation from output tokens.
// Falls back to FlatPerImage when the model has no per-token image pricing.
func EstimateImageCostByTokens(model string, outputTokens int) float64 {
	p, ok := pricingTable[model]
	if !ok {
		return 0
	}
	if p.ImageOutputPerMillion > 0 && outputTokens > 0 {
		return float64(outputTokens) * p.ImageOutputPerMillion / 1_000_000
	}
	return p.FlatPerImage
}

var deprecatedModels = map[string]bool{
	"claude-3-5-sonnet": true,
	"claude-3-opus":     true,
	"claude-opus-4":     true,
	"claude-opus-4-1":   true,
	"claude-sonnet-4":   true,
}

func ModelsForProvider(provider string) []string {
	prefix := provider + "/"
	var models []string
	for key := range modelMaxInputTokens {
		if !strings.HasPrefix(key, prefix) {
			continue
		}
		model := key[len(prefix):]
		if stripDateSuffix(model) != model {
			continue
		}
		if deprecatedModels[model] {
			continue
		}
		if p, ok := pricingTable[model]; ok && p.FlatPerImage > 0 {
			continue
		}
		models = append(models, model)
	}
	sort.Strings(models)
	return models
}

// EstimateModel3DCost prices one mesh at the requested geometry resolution.
// Empty resolution uses the endpoint default rate. Unknown models return zero
// and notify the unknown-model hook. Resolution accepts "1024" or "1024p".
func EstimateModel3DCost(model, resolution string) float64 {
	p, ok := pricingTable[model]
	if !ok {
		if unknownModelHook != nil {
			unknownModelHook(model)
		}
		return 0
	}
	if resolution == "" || len(p.FlatPerModel3DByResolution) == 0 {
		return p.FlatPerModel3D
	}
	return p.FlatPerModel3DByResolution[strings.TrimSuffix(resolution, "p")+"p"]
}
