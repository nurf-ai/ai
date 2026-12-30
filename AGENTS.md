# AGENTS.md — ai

Multi-provider, multi-modal Go AI library with realistic per-model cost tracking. Covers chat, streaming, structured output, Decisions, image/video/3D generation, speech-to-text, text-to-speech, realtime voice, embeddings, and moderation — with a video router that picks a provider per request by price and availability. Single `package ai`, module `github.com/nurf-ai/ai`.

## Files

| File | What |
|------|------|
| `ai_contract.go` | `LLMProvider` interface, `ModelFunc`, `Middleware`, `Chain` |
| `anthropic.go` | Anthropic provider |
| `openai.go` | OpenAI provider |
| `gemini.go` | Google Gemini provider |
| `ollama.go` | Ollama provider (local models) |
| `openai_compat.go` | Shared core of OpenAI-compatible chat providers (Hugging Face, OpenRouter) |
| `huggingface.go` | Hugging Face Inference API |
| `openrouter.go` | OpenRouter chat (any routed model), metered from the cost the API reports |
| `reported_cost.go` | Reads usage fields the OpenAI client drops off the response body for metering: a provider-reported `usage.cost`, OpenAI's `cache_write_tokens` |
| `gemini_image_provider.go` | Gemini image generation |
| `gemini_video_provider.go` | Gemini video generation (Omni Flash, Interactions API) |
| `openai_image_provider.go` | OpenAI image generation/editing |
| `openai_stt_provider.go` | OpenAI speech-to-text, metered from the usage the API reports: tokens, or seconds of audio (`SetSTTMeter`) |
| `openai_tts_provider.go` | OpenAI text-to-speech (`gpt-4o-mini-tts`, `tts-1`, `tts-1-hd`) |
| `realtime_provider.go` | `RealtimeProvider` interface, session config types, event types |
| `openai_realtime_provider.go` | OpenAI Realtime API WebSocket client (`gpt-realtime-2` default, `gpt-realtime-2.1`, `gpt-realtime-2.1-mini`) |
| `fal.go` | fal.ai queue client (`FalClient`: submit / status / result / cancel / run) |
| `fal_image_provider.go` | fal image generation (FLUX schnell/dev via queue API) |
| `fal_video_provider.go` | fal video generation (LTX-2.3 image/text-to-video) |
| `fal_model3d_provider.go` | fal image-to-3D generation (Trellis / Trellis 2 via queue API), moderation and `model3d_gen` metering |
| `model3d_provider.go` | `Model3DProvider`, `Model3DRequest` / `Model3DResult`, `SetModel3DMeter`, `SetModel3DModeration` |
| `openrouter_image_provider.go` | OpenRouter image generation (unified image API, multi-provider) |
| `minimax_video_provider.go` | MiniMax direct API video generation (H3/H3-Max, async submit+poll) |
| `veo_video_provider.go` | Google Veo 3.1 video generation (predictLongRunning API, async) |
| `video_provider.go` | `VideoProvider` interface, `VideoRequest` / `VideoResult`, `DataURI` |
| `video_router.go` | `VideoRouter`: a `VideoProvider` that ranks `fal` / `gemini` / `veo` / `minimax` per request (price, average latency, video-model filter), falls back down the ranking, serves a request's named model first |
| `video_fetch.go` | Bounded download of a generated clip; key headers only to the provider's own origin |
| `route.go` | Generic provider routing under `VideoRouter`: `Dimension`, `Route()`, `RouteAll()`, `PriceDim`, `AvailabilityDim`, `CapabilityDim` |
| `openai_moderation_provider.go` | OpenAI content moderation |
| `image_provider.go` | `ImageProvider` interface |
| `stt_provider.go` | `STTProvider` interface |
| `tts_provider.go` | `TTSProvider` interface, `TTSRequest`, `SetTTSMeter`, `TTSMimeType` |
| `audio_provider.go` | `AudioProvider` interface, `AudioRequest`, `AudioResult`, `SetAudioMeter` |
| `elevenlabs.go` | ElevenLabs HTTP client shared by its providers (auth, errors, output formats) |
| `elevenlabs_tts_provider.go` | ElevenLabs text-to-speech (`eleven_flash_v2_5`, `eleven_v3`, `eleven_v4`, …) |
| `elevenlabs_stt_provider.go` | ElevenLabs speech-to-text (Scribe), metered from the audio duration the API reports |
| `elevenlabs_audio_provider.go` | ElevenLabs sound effects (`eleven_text_to_sound_v2`), audio returned as a data: URI |
| `fal_audio_provider.go` | fal audio generation (Sonilo TTSFX + TTMusic, async queue) |
| `fal_music_provider.go` | fal song generation with vocals and lyrics (Lyria 3.5, MiniMax Music v2) |
| `music_provider.go` | `MusicProvider` interface, `MusicRequest` / `MusicResult` |
| `moderation_provider.go` | `ModerationProvider` interface |
| `decisions_provider.go` | `DecisionsProvider` interface, question builders (`Noul`, `Choice`, `Score`), factory |
| `gemini_decisions_provider.go` | Gemini Decisions provider (`gemini-decision-1`) |
| `typesafe.go` | Typesafe Decisions provider (Jev model); image blocks in `State` go to the request's `assets` map with the images header |
| `meter.go` | Usage metering hooks, prompt block attribution |
| `models.go` | Cost estimation (`EstimateCostFull`, `EstimateVideoCost`, `EstimateVideoCostByTokens`, `EstimateModel3DCost`, `EstimateImageCostByTokens`, `EstimateTTSCost`, `EstimateSTTCost`, `EstimateRealtimeCost`) + context window lookup, loads `models.json` via `go:embed` |
| `models.json` | Per-model pricing + context windows (single source of truth); `"pricing": "dynamic"` = priced by the cost the provider reports per call |
| `model_limits.go` | `MaxInputTokensLLM` helper, token counting |
| `provider.go` | Provider registry, `NewLLMProvider` factory |
| `types.go` | `Message`, `Tool`, `Response`, shared types |
| `parts.go` | `StructuredOutputFromParts`, `MultimodalStructuredProvider`, multimodal helpers |
| `files.go` | `FilePart` support: `AcceptsFile`, `FileAcceptor`, `ErrFileUnsupported`, `ErrFileTooLarge`, per-provider media-type checks, OpenAI `file` / `input_audio` wire rewrite |
| `stream.go` | `Stream`, `StreamWithChan`, `StreamChunk`, `StreamResult`, `StreamingProvider` |
| `stream_openai.go` | OpenAI SSE streaming loop (internal) |
| `stream_partial.go` | Usage of a stream cut short (stopped, cancelled, dropped): marked `partial`, estimated where the provider sent no counts |
| `errors.go` | Sentinel errors |
| `http_limits.go` | Default HTTP timeouts, response body caps, `ErrResponseTooLarge` |
| `keyhost.go` | Same-origin check and redirect-guarded HTTP client: an API key goes only to its provider's origin |
| `logger.go` | Package-level zap logger |

## Contributing

### Adding a provider

1. Create `<provider>.go` implementing `LLMProvider`
2. Add model entries to `models.json` (pricing + `max_input_tokens` where applicable; see Adding a model)
3. Register in `provider.go` (`NewLLMProvider` switch)
4. Write unit tests (`<provider>_test.go`) — mock-based, no API keys
5. Write integration tests in `integration_test.go` — real API calls exercising each capability
6. Run unit tests: `go test ./...`
7. Run integration tests and update the matrix: `go test -tags=integration -count=1 -json ./... | go run ./cmd/testmatrix`
8. Update the README matrix between `<!-- testmatrix:start/end -->` markers; for targeted runs, merge only affected cells as described under Testing
9. PRs must include both passing unit tests and an updated capability matrix

### Adding a model

1. Add an entry to `models.json` under the provider key. Include `max_input_tokens` for token-based models. Media models priced per image, mesh, video/audio second, track, speech character, or transcription minute do not need a token window; follow `TestPricingCoverage` for the exact exemptions. For a provider that reports cost per call (OpenRouter), set `"pricing": "dynamic"` instead of rates.
2. Run `go test ./...` — `TestPricingCoverage` checks token-window coverage; do not invent a token limit to satisfy it.

Verify endpoint IDs, request/response schemas, price units, and resolution-dependent
rates against the provider's official model page or catalog API before adding an entry.
Do not default to an endpoint you could not reach, and do not call one live-tested
without a passing integration test. Keep provider-reported billing distinct from
catalog estimates. Keep prices and "checked on" dates out of the README: link the
provider's page instead.

Provider model catalogs:
- Anthropic: https://docs.anthropic.com/en/docs/about-claude/models
- OpenAI: https://platform.openai.com/docs/models
- Gemini: https://ai.google.dev/gemini-api/docs/models
- Hugging Face: https://huggingface.co/models
- OpenRouter: https://openrouter.ai/models
- ElevenLabs: https://elevenlabs.io/docs/models
- Ollama: https://ollama.com/library
- fal: https://fal.ai/models

### Testing

Unit tests (no API keys needed, runs in CI):

```bash
go test ./...
```

Integration tests (real API calls, run locally):

```bash
cp .env.test.tpl .env.test   # fill in your keys
go test -tags=integration -count=1 -json ./... | go run ./cmd/testmatrix
```

`.env.test` is loaded automatically via `godotenv` in `TestMain`. Only set the keys you have — providers with missing keys are skipped (`∅`).

`testmatrix` prints live progress with per-test token counts + cost, failure details, and per-provider totals to stderr; coverage matrix to stdout. Paste the matrix into README between `<!-- testmatrix:start/end -->` markers. PRs that change provider capabilities must include an updated matrix.

Split by provider with `-run`:

```bash
go test -tags=integration -json -run TestAnthropic ./... | go run ./cmd/testmatrix
```

For a targeted run, use `-count=1` and merge only the exercised capability cells
from the generated matrix into the existing README table. Preserve prior results
for unrelated models and capabilities; blank cells in targeted output do not
invalidate earlier results. Record failures and skips honestly. When adding a
modality, update `cmd/testmatrix` columns/rows and ensure every README row has the
same column count, with results under the correct header. A complete suite run
can replace the whole matrix.

See `.env.test.tpl` for the full list of env vars.

### Branches

`<user>/<type>/<id>-<slug>`: `<user>` is `git config user.name`; `<type>` one of `feat`, `fix`, `hotfix`, `release`, `chore`, `docs`, `refactor`, `test`; `<id>-` an optional ticket id; all lowercase kebab-case, no underscores. `main` has no prefix.

### Commits & releases

Use [conventional commits](https://www.conventionalcommits.org/). Release Please creates a release PR on push to main — merging it tags and publishes. The prefix determines the version bump:

| Prefix | Bump | When to use |
|--------|------|-------------|
| `feat:` | minor | New capability in the library |
| `fix:` | patch | Bug fix in library code |
| `docs:`, `chore:`, `test:`, `ci:` | none | No release — README, tooling, tests, CI |

A breaking change takes `!` (`feat!: …`) or a `BREAKING CHANGE:` footer.
