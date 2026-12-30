<br>
<p align="center">
  <img src="logo.png" alt="ai" height="120">
</p>

<p align="center">
  <a href="https://github.com/nurf-ai/ai/actions/workflows/ci.yml"><img src="https://github.com/nurf-ai/ai/actions/workflows/ci.yml/badge.svg" alt="CI"></a>
  <a href="https://pkg.go.dev/github.com/nurf-ai/ai"><img src="https://pkg.go.dev/badge/github.com/nurf-ai/ai.svg" alt="Go Reference"></a>
</p>

<p align="center">Multimodal Go module for building across AI providers, with realistic cost tracking baked in, not just token counts.</p>

<p align="center"><sub>From the obvious to the overlooked: chat, streaming, reasoning, tool use, structured output, decisions, embeddings, speech-to-text, text-to-speech, sound effects, music generation, realtime voice, moderation, image gen & editing, video gen, image-to-3D.</sub></p>

## Install

```bash
go get github.com/nurf-ai/ai
```

## Usage

### Chat

```go
import "github.com/nurf-ai/ai"

llm := ai.NewLLMProvider(provider, apiKey, model)

resp, err := llm.Chat(ctx, []ai.Message{
    {Role: "user", Content: "Hello"},
}, nil)
```

### Streaming

Falls back to `Chat` transparently.

Iterator (Go 1.23+):

```go
llm := ai.NewLLMProvider(provider, apiKey, model)

chunks, result := ai.Stream(ctx, llm, messages, nil)

for chunk, err := range chunks {
    fmt.Print(chunk.Text)
}
resp, err := result.Response()
```

Channel (for select/fan-out):

```go
ch, wait := ai.StreamWithChan(ctx, llm, messages, nil)

for chunk := range ch {
    fmt.Print(chunk.Text)
}
resp, err := wait()
```

Read the channel until it closes, call `wait`, or cancel `ctx`: calling `wait` early drops the unread chunks (the response still holds the full text) and lets the stream finish; doing none of the three leaves the producing goroutine blocked.

### Vision + structured output

Hand a multimodal turn (text + base64 images) to any provider and get schema-constrained JSON back. Providers that cannot see images return `ai.ErrVisionUnsupported` instead of silently dropping them; `ai.WithMaxTokens` raises the output budget (default 4096).

```go
parts := []ai.Part{
    ai.ImagePart{MediaType: "image/jpeg", Data: b64},
    ai.TextPart{Text: "Describe every part of this object."},
}
ctx = ai.WithMaxTokens(ctx, 16000)
out, err := ai.StructuredOutputFromParts(ctx, llm, parts, sysPrompt, schemaJSON) // map[string]any
```

### File parts (PDF, audio, video)

`ai.Part` is one of `ai.TextPart`, `ai.ImagePart` or `ai.FilePart{MediaType, Data []byte, Name}`. Ask before sending: `ai.AcceptsFile(llm, mediaType)` (or `AcceptsFile` on a provider). A provider that cannot take a file returns `ai.ErrFileUnsupported`, never a silent drop; Gemini returns `ai.ErrFileTooLarge` when the files of a request pass its 20 MiB inline limit.

| Provider | `application/pdf` | `audio/wav` | `audio/mpeg` | other `audio/*` | `video/mp4` |
|----------|:--:|:--:|:--:|:--:|:--:|
| Anthropic (document block) | yes | no | no | no | no |
| OpenAI, OpenRouter, Hugging Face (`file` / `input_audio`) | yes | yes | yes | no | no |
| Gemini (inline blob) | yes | yes | yes | yes | yes |
| Ollama | no | no | no | no | no |

```go
if ai.AcceptsFile(llm, "application/pdf") {
    msgs := []ai.Message{{Role: ai.RoleUser, Parts: []ai.Part{
        ai.FilePart{MediaType: "application/pdf", Data: pdf, Name: "report.pdf"},
        ai.TextPart{Text: "Summarize this report."},
    }}}
    resp, err := llm.Chat(ctx, msgs, nil)
}
```

### Embeddings

```go
embedder := ai.NewEmbedder(provider, apiKey)
vectors, err := embedder.EmbedText(ctx, []string{"hello world"})
```

### Image Generation

```go
img, err := ai.NewImageProvider(ctx, provider, apiKey, model)
b64, err := img.Generate(ctx, "a cat in space", "", "")
```

### Image to 3D

```go
mesh, err := ai.NewModel3DProvider("fal", apiKey, "fal-ai/trellis-2")
if err != nil { return err }
ai.SetModel3DMeter(mesh, meterHook)
result, err := mesh.Generate(ctx, ai.Model3DRequest{
    ImageURL: "https://example.com/object.png", // or Image + ImageMediaType
    Resolution: "1024p",
    TargetVertices: 50000,
})
// result.URL points to a temporary GLB; download it for durable storage.
```

`Model3DRequest` also supports `NumInferenceSteps`, `TextureSize`, `Seed`, and
per-call `Model`. `Prompt` is moderated when configured; the Trellis endpoints
are image-only and do not use text conditioning. Unsupported knobs are omitted.
`FaceCount` is zero and `ReportedCostUSD` is nil when upstream does not provide
those values. Fal currently returns neither; `CostUSD` and the `model3d_gen`
meter event use catalog estimates, with `cost_source: "estimate"`.

The default model is [`fal-ai/trellis`](https://fal.ai/models/fal-ai/trellis);
[`fal-ai/trellis-2`](https://fal.ai/models/fal-ai/trellis-2) also takes
`Resolution` (`512p`, `1024p` or `1536p`). Endpoint errors are returned to
callers.

### Video Generation

```go
// fal (LTX-2.3)
video, err := ai.NewVideoProvider("fal", apiKey, "")
res, err := video.Generate(ctx, ai.VideoRequest{
    Prompt:   "a robot adopts a stray cat",
    Image:    lastFrameJPEG, // optional first-frame conditioning
    Duration: 6, Resolution: "1080p", AspectRatio: "16:9",
})

// gemini (Omni Flash)
video, err := ai.NewVideoProvider("gemini", apiKey, "")
res, err := video.Generate(ctx, ai.VideoRequest{
    Prompt: "a robot adopts a stray cat",
    Resolution: "720p", AspectRatio: "16:9",
})

// veo (Veo 3.1 Fast — async, same key as gemini)
video, err := ai.NewVideoProvider("veo", apiKey, "")
res, err := video.Generate(ctx, ai.VideoRequest{
    Prompt: "a robot adopts a stray cat",
    Duration: 8, Resolution: "1080p",
})

// minimax (H3 direct API — async)
video, err := ai.NewVideoProvider("minimax", apiKey, "")
res, err := video.Generate(ctx, ai.VideoRequest{
    Prompt: "a robot adopts a stray cat",
    Duration: 5, Resolution: "768P",
})

// router — picks a provider per request, see Routing below
fal, _ := ai.NewVideoProvider("fal", falKey, "")
gemini, _ := ai.NewVideoProvider("gemini", geminiKey, "")
veo, _ := ai.NewVideoProvider("veo", geminiKey, "")
minimax, _ := ai.NewVideoProvider("minimax", minimaxKey, "")
router, _ := ai.NewVideoRouter(
    ai.WithRoute(fal),
    ai.WithRoute(gemini),
    ai.WithRoute(veo),
    ai.WithRoute(minimax),
    ai.RouteByPrice(0.7),
    ai.RouteByAvailability(0.3),
)
res, err := router.Generate(ctx, ai.VideoRequest{
    Prompt: "a robot adopts a stray cat",
    Resolution: "720p",
})
// res.Model tells you which provider was chosen
```

To fan one request out across several video providers, see [Routing](#routing).

### Speech-to-Text

```go
stt := ai.NewSTTProvider(provider, apiKey, model)
text, err := stt.Transcribe(ctx, audioReader, "audio.mp3")
```

`ai.WithSTTLanguage(ctx, "en-US")` hints the spoken language: a BCP-47 tag or bare code, sent as `language` (openai, ISO-639-1) or `language_code` (elevenlabs) in its primary subtag, `en`. Without it the provider detects the language, which can pick a wrong one for a short or unclear clip.

`ai.SetSTTMeter(stt, hook)` reports each transcription from the usage OpenAI returns: tokens, priced per token, for `gpt-4o-transcribe` and `gpt-4o-mini-transcribe`; seconds of audio, priced per minute, for models billed by duration (`whisper-1`, `gpt-transcribe`). `Metadata["seconds"]` is the audio's length and `Metadata["seconds_from"]` its source: `duration` (reported by the API), `audio_tokens` (10 audio tokens a second) or `size` (guessed from the upload, also marked `estimated`).

### Text-to-Speech

Audio streams back progressively; close the reader when done. `Voice`, `Format` (mp3 default), `Speed` and `Instructions` are optional.

```go
tts := ai.NewTTSProvider(provider, apiKey, model)
audio, err := tts.Synthesize(ctx, ai.TTSRequest{Text: "hello", Voice: "nova"})
defer audio.Close()
io.Copy(w, audio)
```

### Sound Effects (TTSFX)

```go
sfx := ai.NewFalAudioProvider(apiKey, "") // default: sonilo/v1.1/text-to-sound-effects
res, err := sfx.Generate(ctx, ai.AudioRequest{
    Prompt:   "thunder crack followed by heavy rain",
    Duration: 5,       // 1–180s, default 8
    Format:   "aac",   // wav, mp3, aac (default), flac
})
// res.URL, res.Duration, res.CostUSD
```

### Music Generation (TTMusic)

```go
music := ai.NewFalAudioProvider(apiKey, "sonilo/v1.1/text-to-music")
res, err := music.Generate(ctx, ai.AudioRequest{
    Prompt:   "upbeat lo-fi hip hop beat with soft piano chords",
    Duration: 30, // 1–600s, default 90; always AAC output
})
```

### Songs (TTSong)

Full songs with vocals — lyrics you pass, or ones the model writes. Priced per track.

```go
songs := ai.NewFalMusicProvider(apiKey, "") // default: google/lyria-3.5
res, err := songs.Generate(ctx, ai.MusicRequest{
    Prompt: "80s synthpop, bright analog synths, female vocals, 118 bpm",
    Lyrics: "[Verse]\nNeon on the water\n[Chorus]\nSing it loud", // optional
    // Instrumental: true, // no vocals (exclusive with Lyrics)
    // Model: "fal-ai/minimax-music/v2.6", // per-call override
})
// res.URL, res.Lyrics (as sung, when the model returns them), res.CostUSD
```

### Realtime Voice

Bidirectional WebSocket session for conversational voice. Streams audio in and out, supports tool calling mid-conversation, and reports per-response usage with text+audio token breakdown.

```go
rt, _ := ai.NewRealtimeProvider("openai", apiKey, "gpt-realtime-2.1-mini")

err := rt.Connect(ctx, ai.RealtimeSessionConfig{
    Voice:        "alloy",
    Instructions: "You are a helpful assistant.",
    Tools:        []ai.Tool{{Name: "lookup", Description: "Look up a record", Parameters: schema}},
})
defer rt.Close()

// send text (or audio via rt.SendAudio)
rt.AddMessage("user", "What's the weather?")
rt.CreateResponse()

for ev := range rt.Recv() {
    switch ev.Type {
    case ai.RTAudioDelta:
        speaker.Write(ev.Audio) // PCM16 24kHz mono
    case ai.RTTextDelta:
        fmt.Print(ev.Text)
    case ai.RTToolCall:
        result := handleTool(ev.ToolCall.Name, ev.ToolCall.Arguments)
        rt.SendToolResult(ev.ToolCall.CallID, result)
        rt.CreateResponse()
    case ai.RTResponseDone:
        log.Printf("tokens: %d in, %d out", ev.Usage.InputTokens, ev.Usage.OutputTokens)
    }
}
```

Models: `gpt-realtime-2` (default), `gpt-realtime-2.1`, `gpt-realtime-2.1-mini`. Server-side VAD is on by default — configure via `RealtimeSessionConfig.TurnDetection`.

The `ctx` passed to `Connect` bounds the session: cancelling it closes the connection, so pass one that lives as long as the session. A provider connects once; a second `Connect` returns `ai.ErrRealtimeConnected`.

### Metering & Pricing

```go
ai.SetLLMMeter(llm, func(ev ai.UsageEvent) {
    log.Printf("%s: %d tokens, $%.6f", ev.Model, ev.TotalTokens, ev.EstimatedCostUSD)
})
```

Attribute calls via context — `ai.WithMeterCallerID`, `ai.WithMeterOperation`, `ai.WithMeterMetadata(ctx, map[string]any{...})` — every provider merges stamped metadata into `UsageEvent.Metadata` (provider-set keys win).

Built-in per-model cost estimation via `EstimateCostFull` (tokens / flat per image), `EstimateVideoCost` (per second of video), `EstimateTTSCost` (per character of speech input), `EstimateSTTCost` (per minute of audio transcribed), `EstimateAudioCost` (per second of generated audio), `EstimateModel3DCost` (per mesh, by resolution), `EstimateRealtimeCost` (text and audio tokens of a realtime response), and `EstimateVideoCostByTokens` / `EstimateImageCostByTokens` (actual token counts from provider response). Rates and context windows for all supported models are maintained in [`models.json`](models.json) — the single source of truth, embedded at compile time. An entry with `"pricing": "dynamic"` carries no rates: its provider reports each call's cost (OpenRouter's `usage.cost`) and that is what gets metered.

Cached prompt tokens are priced once, at their own rate. OpenAI and Gemini count cached reads (and OpenAI's cache writes) inside `InputTokens`, the prompt total they report; Anthropic reports `CacheReadInputTokens` and `CacheCreationInputTokens` on top of it. A model with no cache-read or cache-write rate in `models.json` prices those tokens as ordinary input.

### Decisions

Evaluate content with typed questions and get calibrated probabilities instead of raw LLM text. Supports boolean (noul), classification (choice), and ordinal (score) questions, batched in a single call.

```go
judge := ai.NewDecisionsProvider("typesafe", apiKey, "")

result, err := judge.Judge(ctx, &ai.DecisionsRequest{
    State: "Help! My payouts have been failing for 3 days!",
    Questions: map[string]ai.DecisionsQuestion{
        "is_urgent": ai.Noul("Does this message convey urgency?"),
        "anger":     ai.Score("How angry is the user?", []string{
            "Calm", "Mildly annoyed", "Frustrated", "Very angry",
        }),
    },
})
// result.Answers["is_urgent"].Noul  → 0.97  (boolean probability)
// result.Answers["anger"].Score     → 2.99  (ordinal 0–3)
```

Use `NewDecisionsProvider("gemini", apiKey, "")` for [Gemini Decisions](https://aistudio.google.com/docs/decisions-api), defaulting to `gemini-decision-1`. Both providers share the question builders and `SetDecisionsMeter`.

For Gemini, `State` accepts a string, a `DecisionsContent` block, or a `[]DecisionsContent` slice containing text, image, audio, video, or PDF blocks. Other Go values are serialized to JSON text. Media blocks use `Data` (base64) or `URI` (Files API or HTTPS), plus `MIMEType` and optional image/video `Resolution`. Instructions accept text or text blocks. The adapter translates `NoulWith` descriptions and nil choice descriptions to Gemini's wire format.

For Typesafe, a `DecisionsContent` image block (or a `[]DecisionsContent` slice of text and image blocks) is sent as an image: each image goes into the request's `assets` map under a fresh reference, the reference takes its place in `state`, and the request carries `TypeSafe-Danger-Zone-Images: true` ([Typesafe images](https://docs.typesafe.ai/images)). Images need inline base64 `Data` and `MIMEType` `image/png` or `image/jpeg`; anything else fails with `ErrFileUnsupported` before any call. Typesafe neither resizes nor applies EXIF orientation: send upright pixels, each side 280 to 1568 px. Other states are sent as JSON, as before.

The Typesafe provider defaults to `jev-1.14.0`; `WithTypesafeModel` overrides it. Meter events use the response model, or the requested model when the response omits it. Gemini Decision 1 has a 262,144-token context window. Rates are in [`models.json`](models.json); the providers publish theirs at [Typesafe models](https://docs.typesafe.ai/models) and [Gemini pricing](https://aistudio.google.com/docs/pricing#gemini-decision).

### Conversation caching

Anthropic chat and streaming honor `Message.CacheControl` on the last content block of user, assistant and tool-result messages, as well as system messages. Callers can retain a previous conversation boundary while advancing a second one across long tool batches. Keep the total at four markers, including system markers added by `WithCacheSysPrompt`. Cache writes cost more than ordinary input, so measure a full request sequence before assuming savings.

### Routing

`ai.VideoRouter` is a `VideoProvider` that holds several video providers and sends each request to the best one. It takes the same `VideoRequest` and returns the same `VideoResult` as a single provider, so it drops in wherever a `VideoProvider` is used. The providers that route today are the four video ones: `fal`, `gemini`, `veo` and `minimax`.

```go
fal, _ := ai.NewVideoProvider("fal", falKey, "")
gemini, _ := ai.NewVideoProvider("gemini", geminiKey, "")
veo, _ := ai.NewVideoProvider("veo", geminiKey, "")
minimax, _ := ai.NewVideoProvider("minimax", minimaxKey, "")

// Weights are relative. With neither option the router routes by price only.
router, err := ai.NewVideoRouter(
    ai.WithRoute(fal),
    ai.WithRoute(gemini),
    ai.WithRoute(veo),
    ai.WithRoute(minimax),
    ai.RouteByPrice(0.7),
    ai.RouteByAvailability(0.3),
)

res, err := router.Generate(ctx, ai.VideoRequest{
    Prompt:     "a robot adopts a stray cat",
    Duration:   6,
    Resolution: "720p",
})
// res.Model is the model that served the request
```

How a request is routed:

- Candidates are scored per request, normalized to 0-1 within each dimension, and ranked by weighted sum; the lowest total wins.
- **Price** uses `EstimateVideoCost` for each provider's model at the request's duration and resolution (10 s and 720p when unset). A model with no rate in `models.json` ranks last.
- **Availability** uses each provider's average latency over its last 10 successful calls. A provider with no calls yet counts as fastest.
- Providers whose model is not a video model are filtered out.
- If the chosen provider fails, the next best is tried, until one succeeds or all have failed.
- A request that sets `VideoRequest.Model` goes first to the provider that serves that model; if it fails, the others run on their own default models, since model ids are provider-specific.
- `ai.SetVideoMeter(router, hook)` attaches the hook to every routed provider.

The scoring behind it is exported for other routing needs. `ai.Route` picks one candidate from a list of names and `ai.RouteAll` returns them ranked, each scored on `ai.Dimension`s: `ai.PriceDim` and `ai.AvailabilityDim` (lower is better), and `ai.CapabilityDim`, a filter with no weight.

```go
best, err := ai.Route(ctx, []string{"fal", "veo"},
    ai.CapabilityDim(func(p string) bool { return p != "gemini" }),
    ai.PriceDim(1, func(p string) float64 { return costPerClip[p] }),
)
// best.Provider, best.Total, best.Scores
```

## Providers

| Factory | Providers | Features |
|---------|-----------|----------|
| `NewLLMProvider(provider, apiKey, model)` | anthropic, openai, gemini, ollama, huggingface, openrouter | Chat, streaming, structured output, tools |
| `NewDecisionsProvider(provider, apiKey, model)` | typesafe, gemini | Typed Decisions (noul, choice, score) |
| `NewImageProvider(ctx, provider, apiKey, model)` | openai, gemini, fal, openrouter | Image generation / editing |
| `NewFalImageProvider(apiKey, model)` | fal | Image generation (FLUX schnell/dev) |
| `NewOpenRouterImageProvider(apiKey, model)` | openrouter | Image generation (FLUX, multi-provider) |
| `NewSTTProvider(provider, apiKey, model)` | openai, elevenlabs | Speech-to-text |
| `NewTTSProvider(provider, apiKey, model)` | openai, elevenlabs | Text-to-speech |
| `NewFalAudioProvider(apiKey, model)` | fal | Sound effects & music generation (Sonilo) |
| `NewElevenLabsAudioProvider(apiKey, model)` | elevenlabs | Sound effects |
| `NewFalMusicProvider(apiKey, model)` | fal | Songs with vocals + lyrics (Lyria 3.5, MiniMax Music v2) |
| `NewModel3DProvider(provider, apiKey, model)` | fal | Image-to-3D GLB meshes |
| `NewVideoProvider(provider, apiKey, model)` | fal, gemini, veo, minimax | Video generation (text/image-to-video) |
| `NewRealtimeProvider(provider, apiKey, model)` | openai | Realtime voice (WebSocket, bidirectional audio + tool calls) |
| `NewEmbedder(provider, apiKey)` | openai | Text embeddings |

Each ✓ means the integration test passes and ✗ means it fails; a blank cell was not run:

OpenRouter model `qwen/qwen3.8-omni-flash` accepts audio alongside text and returns text or tool calls. Pass raw WAV bytes as `FilePart{MediaType: "audio/wav", Data: wav}` in the user message's `Parts`. The Audio Input check classifies synthetic tones via a tool. It does not test realtime speech output.

<!-- testmatrix:start -->

| Provider | Model | Chat | Stream | Reasoning | Structured Output | From Schema | Tools | Decisions | Embeddings | STT | TTS | TTSFX | TTMusic | RT Voice | RT Voice Tools | Moderation | Image Gen | Img Edit | Img Edit Ref | Txt2Vid | Img2Vid | Img2Mesh | Caching | Audio Input |
|----------|-------|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| Anthropic | `claude-haiku-4-5` | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | | | | | | | | | | | | | | | | ✓ | |
| OpenAI | `gpt-4o-mini` | ✓ | ✓ | | ✓ | ✓ | ✓ | | | | | | | | | | | | | | | | | |
| OpenAI | `gpt-5-mini` | | | ✓ | | | | | | | | | | | | | | | | | | | | |
| OpenAI | `text-embedding-3-small` | | | | | | | | ✓ | | | | | | | | | | | | | | | |
| OpenAI | `whisper-1` | | | | | | | | | ✓ | | | | | | | | | | | | | | |
| OpenAI | `gpt-4o-mini-tts` | | | | | | | | | | ✓ | | | | | | | | | | | | | |
| OpenAI | `gpt-realtime-2.1-mini` | | | | | | | | | | | | | ✓ | ✓ | | | | | | | | | |
| OpenAI | `omni-moderation-latest` | | | | | | | | | | | | | | | ✓ | | | | | | | | |
| OpenAI | `gpt-image-2.6-flare` | | | | | | | | | | | | | | | | ✓ | ✓ | | | | | | |
| Typesafe | `jev-latest` | | | | | | | ✓ | | | | | | | | | | | | | | | | |
| Gemini | `gemini-decision-1` | | | | | | | ✓ | | | | | | | | | | | | | | | | |
| Gemini | `gemini-3.6-flash` | ✓ | ✓ | | ✓ | ✓ | ✓ | | | | | | | | | | | | | | | | | |
| Gemini | `gemini-2.5-flash-image` | | | | | | | | | | | | | | | | ✓ | ✓ | ✓ | | | | | |
| Gemini | `gemini-omni-1.1-flash` | | | | | | | | | | | | | | | | | | | ✓ | ✓ | | | |
| Gemini | `veo-3.1-fast` | | | | | | | | | | | | | | | | | | | ✓ | | | | |
| Hugging Face | `Kimi-K2-Instruct` | ✓ | ✓ | | ✓ | ✓ | ✓ | | | | | | | | | | | | | | | | | |
| Hugging Face | `Kimi-K3` | ✓ | ✓ | | ✓ | ✓ | ✓ | | | | | | | | | | | | | | | | | |
| Ollama | `qwen3.5:0.8b` | ✓ | ✓ | | | | | | | | | | | | | | | | | | | | | |
| Ollama | `gpt-oss:20b` | ✓ | ✓ | | ✓ | | | | | | | | | | | | | | | | | | | |
| Ollama | `gemma4:e4b` | ✓ | ✓ | | | | | | | | | | | | | | | | | | | | | |
| OpenRouter | `qwen3.8-omni-flash` | ✓ | ✓ | | ✓ | ✓ | ✓ | | | | | | | | | | | | | | | | | ✓ |
| OpenRouter | `kimi-k3` | ✓ | ✓ | | ✓ | ✓ | ✓ | | | | | | | | | | | | | | | | | |
| OpenRouter | `flux.2-klein-4b` | | | | | | | | | | | | | | | | ✓ | | | | | | | |
| ElevenLabs | `scribe_v2` | | | | | | | | | ✓ | | | | | | | | | | | | | | |
| ElevenLabs | `eleven_flash_v2_5` | | | | | | | | | | ✓ | | | | | | | | | | | | | |
| ElevenLabs | `eleven_text_to_sound_v2` | | | | | | | | | | | ✓ | | | | | | | | | | | | |
| fal | `sonilo/v1.1` | | | | | | | | | | | ✓ | | | | | | | | | | | | |
| fal | `sonilo/v1.1/music` | | | | | | | | | | | | ✓ | | | | | | | | | | | |
| fal | `ltx-2.3/t2v/fast` | | | | | | | | | | | | | | | | | | | ✓ | | | | |
| fal | `ltx-2.3/i2v/fast` | | | | | | | | | | | | | | | | | | | | ✓ | | | |
| fal | `trellis` | | | | | | | | | | | | | | | | | | | | | ✓ | | |
| fal | `trellis-2` | | | | | | | | | | | | | | | | | | | | | ✓ | | |
| fal | `flux/schnell` | | | | | | | | | | | | | | | | ✓ | | | | | | | |
| fal | `minimax/h3-max/i2v` | | | | | | | | | | | | | | | | | | | | ✓ | | | |
| MiniMax | `MiniMax-H3` | | | | | | | | | | | | | | | | | | | ✓ | ✓ | | | |

<!-- testmatrix:end -->

## Contributing

### Setup

```bash
git clone https://github.com/nurf-ai/ai.git
cd ai
go test ./...
```

### Adding a provider

1. Create `<provider>.go` implementing `LLMProvider`
2. Add model entries to [`models.json`](models.json) (pricing + `max_input_tokens`)
3. Register in `provider.go` (`NewLLMProvider` switch)
4. Add a smoke test to `integration_test.go`
5. Run both test suites before submitting

### Adding a model

1. Add entry to [`models.json`](models.json) under the provider key — include `max_input_tokens`. For a provider that reports cost per call (OpenRouter), set `"pricing": "dynamic"` instead of rates
2. `go test ./...` — `TestPricingCoverage` will fail if `max_input_tokens` is missing

### Updating models

Edit [`models.json`](models.json) directly — it's embedded at build time via `go:embed`. No Go code changes needed.

### Testing

Unit tests (no API keys needed, runs in CI):

```bash
go test ./...
```

Integration tests (real API calls, run locally):

```bash
cp .env.test.tpl .env.test   # fill in your API keys
go test -tags=integration -count=1 -json ./... | go run ./cmd/testmatrix
```

`.env.test` is loaded automatically via `godotenv` in `TestMain`. Only set the keys you have — providers with missing keys are skipped (`∅`).

`testmatrix` prints live progress with per-test token counts and cost, failure details, and per-provider cost totals to stderr:

```
  ✓ Anthropic/claude-haiku-4-5/Chat (1.8s)                     800 tok_in, 80 tok_out, $0.0003
  ✓ OpenAI/gpt-4o-mini/Chat (1.2s)                             500 tok_in, 50 tok_out, $0.0001
  ✓ OpenAI/gpt-4o-mini/Moderation (0.3s)
  ∅ Ollama

4 passed, 0 failed, 1 skipped

── cost ──
  Anthropic      $0.0003  (800 tok_in, 80 tok_out, 200 tok_cached)
  OpenAI         $0.0001  (500 tok_in, 50 tok_out)
  TOTAL          $0.0004  (1300 tok_in, 130 tok_out, 200 tok_cached)
```

> [!NOTE]
> The capability/coverage matrix goes to stdout — paste it into the README between the `<!-- testmatrix:start/end -->` markers. PRs that add or change provider capabilities must include an updated matrix.

All provider tests use `t.Parallel()`, so subtests run concurrently within a single `go test` invocation. To split across CI jobs, use `-run`:

```bash
go test -tags=integration -v -run TestAnthropic ./...
go test -tags=integration -v -run TestOpenAI ./...
go test -tags=integration -v -run TestGemini ./...
go test -tags=integration -v -run TestHuggingFace ./...
go test -tags=integration -v -run TestOpenRouter ./...
go test -tags=integration -v -run TestElevenLabs ./...
go test -tags=integration -v -run TestOllama ./...
```

See `.env.test.tpl` for the full list of env vars.

### Guidelines

- CI runs `go vet`, `golangci-lint`, and `go test -race` — make sure they pass locally before submitting:

```bash
go vet ./...
gofmt -l .
golangci-lint run
go test -race ./...
```

- Releases are automated via [Release Please](https://github.com/googleapis/release-please) — use [conventional commits](https://www.conventionalcommits.org/) and a release PR is created automatically on push to main. The prefix determines the version bump:

  | Prefix | Bump | When to use |
  |--------|------|-------------|
  | `feat:` | minor | New capability in the library |
  | `fix:` | patch | Bug fix in library code |
  | `docs:`, `chore:`, `test:`, `ci:` | none | No release — README, tooling, tests, CI |
