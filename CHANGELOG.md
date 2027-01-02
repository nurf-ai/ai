# Changelog

## [0.26.1](https://github.com/nurf-ai/ai/compare/v0.26.0...v0.26.1) (2027-01-02)


### Bug Fixes

* **gemini:** send the video API key in a header, not the URL ([364455c](https://github.com/nurf-ai/ai/commit/364455c2054076f2320460f3943517a4ce78cf76))

## [0.26.0](https://github.com/nurf-ai/ai/compare/v0.25.2...v0.26.0) (2026-12-30)


### Features

* **typesafe:** send image blocks as assets with the images header ([2afb91d](https://github.com/nurf-ai/ai/commit/2afb91d40990b7f591d18fc9e30a986d9293a91d))

## [0.25.2](https://github.com/nurf-ai/ai/compare/v0.25.1...v0.25.2) (2026-12-29)


### Bug Fixes

* **stream:** treat a context window cut-off like max_tokens ([eeaa1b3](https://github.com/nurf-ai/ai/commit/eeaa1b3865cb2bc256b5339f4f13267c7b438419))

## [0.25.1](https://github.com/nurf-ai/ai/compare/v0.25.0...v0.25.1) (2026-12-29)


### Bug Fixes

* **errors:** classify a workspace spend cap as billing ([055b240](https://github.com/nurf-ai/ai/commit/055b240ff4f0c9f5d1a2de4affad6ea64f309911))

## [0.25.0](https://github.com/nurf-ai/ai/compare/v0.24.0...v0.25.0) (2026-12-23)


### Features

* **elevenlabs:** typed ElevenLabsError, classified by its code ([5702d3b](https://github.com/nurf-ai/ai/commit/5702d3b0e4a6d9a6dffca80a469e471160d6720e))

## [0.24.0](https://github.com/nurf-ai/ai/compare/v0.23.1...v0.24.0) (2026-12-21)


### Features

* **models:** price qwen3.8-2.4t-a95b, qwen4-35b-a3b and qwen3.8-27b on OpenRouter ([4faf1aa](https://github.com/nurf-ai/ai/commit/4faf1aa1499580c7d82c7ad5268a396e7977aa9e))

## [0.23.1](https://github.com/nurf-ai/ai/compare/v0.23.0...v0.23.1) (2026-12-19)


### Bug Fixes

* **openai:** default image model to gpt-image-2.6-flare, price the 2.6 models ([35d7525](https://github.com/nurf-ai/ai/commit/35d75250e9089453277a11326b696c19da5121d7))

## [0.23.0](https://github.com/nurf-ai/ai/compare/v0.22.2...v0.23.0) (2026-12-16)


### Features

* **openrouter:** support Qwen3.8 Omni Flash and test native audio tools ([7d4a9cd](https://github.com/nurf-ai/ai/commit/7d4a9cd58d35298ddab4ba9f0dd6ad701aeb3065))

## [0.22.2](https://github.com/nurf-ai/ai/compare/v0.22.1...v0.22.2) (2026-12-10)


### Bug Fixes

* **openrouter:** meter cached and cache-written prompt tokens ([39868e1](https://github.com/nurf-ai/ai/commit/39868e15b1b1440f0584cc3e9d2df2b397b64f67))

## [0.22.1](https://github.com/nurf-ai/ai/compare/v0.22.0...v0.22.1) (2026-12-09)


### Bug Fixes

* **anthropic:** error on recursive schema refs instead of overflowing the stack ([a227194](https://github.com/nurf-ai/ai/commit/a227194901454c19782aafcaff269d832e4b044c))
* **errors:** classify billing by provider codes and whole phrases, context errors by identity ([ae09270](https://github.com/nurf-ai/ai/commit/ae09270cb3b44d52233296f9ddf1e8842497be52))
* **fal:** send provider keys only to the provider's own origin ([db5d330](https://github.com/nurf-ai/ai/commit/db5d3309ee0aac8662cff7894ceb434c27477eee))
* **http:** bound provider clients with timeouts and cap response bodies ([39b1f1b](https://github.com/nurf-ai/ai/commit/39b1f1bb78e1562c559a9868e1d375a2e2b9e146))
* **provider:** reject unknown LLM provider names instead of using anthropic ([8f9890f](https://github.com/nurf-ai/ai/commit/8f9890fcf4805eda65ee0e9fa6561a4b3ed7ed77))
* **stream:** stop leaking stream producers and realtime sessions ([9f2254e](https://github.com/nurf-ai/ai/commit/9f2254efd437aa89adfe86ca0c9fede43ca9c071))

## [0.22.0](https://github.com/nurf-ai/ai/compare/v0.21.3...v0.22.0) (2026-12-03)


### Features

* add image-to-3D modality with fal queue generation ([4a0161a](https://github.com/nurf-ai/ai/commit/4a0161ae69dd607e47c4e025f89681ec0f158d86))

## [0.21.3](https://github.com/nurf-ai/ai/compare/v0.21.2...v0.21.3) (2026-11-23)


### Bug Fixes

* **anthropic:** adaptive thinking with an effort on Claude 4.6 and later ([50dc85d](https://github.com/nurf-ai/ai/commit/50dc85dcafa0e00da0d47d53b1439f757218ec5f))

## [0.21.2](https://github.com/nurf-ai/ai/compare/v0.21.1...v0.21.2) (2026-11-23)


### Bug Fixes

* **minimax:** surface task error reason on failed video tasks ([1a486e5](https://github.com/nurf-ai/ai/commit/1a486e5309590cc2a576f5583a17aca9b2ab2d80))
* **openai:** default image model to gpt-image-2 ([d09722f](https://github.com/nurf-ai/ai/commit/d09722f7e5ccc6919b776058f121ac82d4afdd39))
* **openai:** meter gpt-image calls from reported token usage ([35be1a8](https://github.com/nurf-ai/ai/commit/35be1a89a88d36be858d6ace447152f2df6b23bf))

## [0.21.1](https://github.com/nurf-ai/ai/compare/v0.21.0...v0.21.1) (2026-11-23)


### Bug Fixes

* **openai:** structured output via json_schema when a model has no 'none' reasoning ([b5c22d1](https://github.com/nurf-ai/ai/commit/b5c22d1659b8f2267fc9664bbd6c847735980b47))

## [0.21.0](https://github.com/nurf-ai/ai/compare/v0.20.1...v0.21.0) (2026-11-13)


### Features

* add FilePart for PDF, audio and video input ([22062b2](https://github.com/nurf-ai/ai/commit/22062b27b0564f87a4aa3915870f4823928286ae))

## [0.20.1](https://github.com/nurf-ai/ai/compare/v0.20.0...v0.20.1) (2026-11-13)


### Bug Fixes

* **fal:** cancel queued requests when status polling is interrupted ([fb0d626](https://github.com/nurf-ai/ai/commit/fb0d62671df51733d18894fe1cc8e79c64fcdc58))

## [0.20.0](https://github.com/nurf-ai/ai/compare/v0.19.6...v0.20.0) (2026-11-12)


### ⚠ BREAKING CHANGES

* rename system one to decisions and add gemini provider

### Features

* rename system one to decisions and add gemini provider ([f1a6033](https://github.com/nurf-ai/ai/commit/f1a60331bc51a2bb17ec4526b8e5d5059f25331f))

## [0.19.6](https://github.com/nurf-ai/ai/compare/v0.19.5...v0.19.6) (2026-11-11)


### Bug Fixes

* honor output limits in compatible chat providers ([89df9e1](https://github.com/nurf-ai/ai/commit/89df9e191432dd5672284ea8191bec048f4ddd2f))

## [0.19.5](https://github.com/nurf-ai/ai/compare/v0.19.4...v0.19.5) (2026-11-10)


### Bug Fixes

* **build:** require go 1.27.4 ([704da12](https://github.com/nurf-ai/ai/commit/704da12d8e9fdaf951be6b6c21128a3524bda995))

## [0.19.4](https://github.com/nurf-ai/ai/compare/v0.19.3...v0.19.4) (2026-11-10)


### Bug Fixes

* **pricing:** price cached prompt tokens once for OpenAI and Gemini ([b194af7](https://github.com/nurf-ai/ai/commit/b194af70363c83822e0aa871de1215b2d965cd9e))

## [0.19.3](https://github.com/nurf-ai/ai/compare/v0.19.2...v0.19.3) (2026-11-09)


### Bug Fixes

* meter decision costs and preserve conversation cache markers ([908a5cf](https://github.com/nurf-ai/ai/commit/908a5cfeac5e5cb7368bb65da06b98aa049a78f4))

## [0.19.2](https://github.com/nurf-ai/ai/compare/v0.19.1...v0.19.2) (2026-11-09)


### Bug Fixes

* **anthropic:** stabilize tool schemas for prompt caching ([1a1f257](https://github.com/nurf-ai/ai/commit/1a1f257355d6865aa1ab93243e20923c3468aabc))

## [0.19.1](https://github.com/nurf-ai/ai/compare/v0.19.0...v0.19.1) (2026-11-08)


### Bug Fixes

* price huggingface and openrouter fallback models ([a487999](https://github.com/nurf-ai/ai/commit/a4879995222c9c1f14f911eaa93ac3608dfe3b70))

## [0.19.0](https://github.com/nurf-ai/ai/compare/v0.18.0...v0.19.0) (2026-10-17)


### Features

* optional language hint for speech-to-text ([#45](https://github.com/nurf-ai/ai/issues/45)) ([309d105](https://github.com/nurf-ai/ai/commit/309d1059d026bff11c45cd67494073f0032c62ae))

## [0.18.0](https://github.com/nurf-ai/ai/compare/v0.17.6...v0.18.0) (2026-10-14)


### Features

* elevenlabs tts, stt (scribe) and sound-effect providers ([#44](https://github.com/nurf-ai/ai/issues/44)) ([06a8f1d](https://github.com/nurf-ai/ai/commit/06a8f1dd8b6ced3aebed2e431dd084403c410d31))
* openrouter chat provider metered from reported usage.cost ([65b2ce8](https://github.com/nurf-ai/ai/commit/65b2ce8ebb66babb6617de10f667effcc4ab4ef3))


### Bug Fixes

* meter CreateStructuredOutput on openai, ollama, huggingface, openrouter ([41c1b1a](https://github.com/nurf-ai/ai/commit/41c1b1ac1baf32837f8032b1a350eb0ccec5f1cc))

## [0.17.6](https://github.com/nurf-ai/ai/compare/v0.17.5...v0.17.6) (2026-10-13)


### Bug Fixes

* openai Chat and ChatStream honor WithMaxTokens ([bd0da42](https://github.com/nurf-ai/ai/commit/bd0da42096d53e8d78783ece424ddc2dbad1c79e))

## [0.17.5](https://github.com/nurf-ai/ai/compare/v0.17.4...v0.17.5) (2026-10-13)


### Bug Fixes

* meter openai transcriptions from the usage the API reports ([e3a18ad](https://github.com/nurf-ai/ai/commit/e3a18ad64945b62bd0f2bef2f04febd1b68070de))

## [0.17.4](https://github.com/nurf-ai/ai/compare/v0.17.3...v0.17.4) (2026-10-12)


### Bug Fixes

* openai structured output sends reasoning_effort none for GPT 6 models ([6f45a9d](https://github.com/nurf-ai/ai/commit/6f45a9df66e8f7c866dcccbe4460a44995f5002f))

## [0.17.3](https://github.com/nurf-ai/ai/compare/v0.17.2...v0.17.3) (2026-10-09)


### Bug Fixes

* update model pricing and group provider matrix rows ([aaa073e](https://github.com/nurf-ai/ai/commit/aaa073e99b3181f2056e7dc5d42efce0a793c580))

## [0.17.2](https://github.com/nurf-ai/ai/compare/v0.17.1...v0.17.2) (2026-10-05)


### Bug Fixes

* **gemini:** send tool calls back with their thought signatures ([5480bec](https://github.com/nurf-ai/ai/commit/5480bec768564ef033ef503f4baec0288888868b))

## [0.17.1](https://github.com/nurf-ai/ai/compare/v0.17.0...v0.17.1) (2026-10-05)


### Bug Fixes

* bump indirect deps (grpc, otel, x/crypto, x/net, x/text) ([54d5353](https://github.com/nurf-ai/ai/commit/54d53532d524e15fbe8af266ba8ef46119c0674d))

## [0.17.0](https://github.com/nurf-ai/ai/compare/v0.16.0...v0.17.0) (2026-10-05)


### Features

* meter embeddings and speech-to-text; realtime usage carries its caller ([46e401a](https://github.com/nurf-ai/ai/commit/46e401aaf9ce7746badffca614d8109d79879494))
* QuotaError for an application's own spending limit ([3cff760](https://github.com/nurf-ai/ai/commit/3cff760d99865cf61228b0751c60f59b78bbfda9))
* ViewerMessageFor shows an application's quota message as written ([2e10114](https://github.com/nurf-ai/ai/commit/2e10114e4579762bbcede340766956d0fb0a5ddf))


### Bug Fixes

* a stream cut short still reports its usage ([edb6275](https://github.com/nurf-ai/ai/commit/edb6275c13c5ff59a1d3a35d37c79a69ca3067b8))
* price gemini-3.1-flash-lite-image and gpt-realtime-2.1 ([9bd8e19](https://github.com/nurf-ai/ai/commit/9bd8e197dc40513002feb16c50de252b720d85c9))

## [0.16.0](https://github.com/nurf-ai/ai/compare/v0.15.0...v0.16.0) (2026-10-04)


### Features

* say why a reply stopped; set aside a tool call the output cap cut off ([49df02c](https://github.com/nurf-ai/ai/commit/49df02c654b0c62dbc9d2be657098e92fd6a116a))

## [0.15.0](https://github.com/nurf-ai/ai/compare/v0.14.0...v0.15.0) (2026-10-01)


### Features

* music cover art, provider error wrapping, meter fixes ([3dfdfa2](https://github.com/nurf-ai/ai/commit/3dfdfa2a1849a86b7a653ecfc6aaf3c3f34c7958))
* MusicProvider interface + fal implementation ([4bc749b](https://github.com/nurf-ai/ai/commit/4bc749b79c6169b736f90fdef90fd545ba3413a2))

## [0.14.0](https://github.com/nurf-ai/ai/compare/v0.13.0...v0.14.0) (2026-09-29)


### Features

* **models:** add claude-sonnet-5-5, claude-opus-5-5, claude-fable-5-1 ([9d4b8c9](https://github.com/nurf-ai/ai/commit/9d4b8c904b115a314a9621b2d84d5fe4f7500d52))


### Bug Fixes

* **anthropic:** send {} input for zero-arg tool calls ([fa4ea88](https://github.com/nurf-ai/ai/commit/fa4ea88a36a639443f726148b995158eaa2c638f))
* **anthropic:** structured output on models that reject forced tool_choice ([cac6133](https://github.com/nurf-ai/ai/commit/cac61334e65c87d69cd66ddec29d8ecfbf0dca1e))

## [0.13.0](https://github.com/nurf-ai/ai/compare/v0.12.0...v0.13.0) (2026-09-29)


### Features

* configurable decisions provider, fal+openrouter image providers ([52e2e91](https://github.com/nurf-ai/ai/commit/52e2e914ef2149efb5f9ccf34c18007a50e3f8c6))

## [0.12.0](https://github.com/nurf-ai/ai/compare/v0.11.2...v0.12.0) (2026-09-29)


### Features

* **image:** add fal and OpenRouter image generation providers ([b14cc1b](https://github.com/nurf-ai/ai/commit/b14cc1b4d088063daf016e63e76d624eb5ae5077))

## [0.11.2](https://github.com/nurf-ai/ai/compare/v0.11.1...v0.11.2) (2026-09-29)


### Bug Fixes

* **meter:** image/video/audio/TTS/Decisions usage carries the debug span ([41650db](https://github.com/nurf-ai/ai/commit/41650db4495c7bacbd8ba86324b2706b8cbac341))
* **decisions:** keep zero noul/score/confidence in answer JSON ([41650db](https://github.com/nurf-ai/ai/commit/41650db4495c7bacbd8ba86324b2706b8cbac341))

## [0.11.1](https://github.com/nurf-ai/ai/compare/v0.11.0...v0.11.1) (2026-09-27)


### Bug Fixes

* **anthropic:** omit the system block when the prompt is empty ([932fcbe](https://github.com/nurf-ai/ai/commit/932fcbe48164e1f07b364b1a7b4b437171b808dd))

## [0.11.0](https://github.com/nurf-ai/ai/compare/v0.10.0...v0.11.0) (2026-09-20)


### ⚠ BREAKING CHANGES

* JudgmentProvider renamed to DecisionsProvider, all related types and functions renamed accordingly. The JavaScript-facing names changed accordingly.

### Features

* rename JudgmentProvider → DecisionsProvider (Typesafe Decisions) ([f818e41](https://github.com/nurf-ai/ai/commit/f818e411e65e62ecd01bc055ec1f7b6521259c72))

## [0.10.0](https://github.com/nurf-ai/ai/compare/v0.9.3...v0.10.0) (2026-09-19)


### Features

* add DecisionsProvider interface with Typesafe (Jev) implementation ([92ba580](https://github.com/nurf-ai/ai/commit/92ba5800233472bfd4061bda34249df408962d6c))
* add DecisionsProvider with Typesafe (Jev) implementation ([bb76e3c](https://github.com/nurf-ai/ai/commit/bb76e3c77e9a98372208d6bacf423193985ab2ee))

## [0.9.3](https://github.com/nurf-ai/ai/compare/v0.9.2...v0.9.3) (2026-09-09)


### Bug Fixes

* handle GA realtime event names, surface caller transcript ([c4a147f](https://github.com/nurf-ai/ai/commit/c4a147f52e3b9c9291c2665bd5a010bf0d0a52ea))

## [0.9.2](https://github.com/nurf-ai/ai/compare/v0.9.1...v0.9.2) (2026-09-09)


### Bug Fixes

* realtime GA audio format wire shape ([c71dc6f](https://github.com/nurf-ai/ai/commit/c71dc6f85768270c28056d9a5d6b39b9807b49ee))
* realtime GA audio format wire shape ([c02dfa0](https://github.com/nurf-ai/ai/commit/c02dfa07a9d7e0fec502a618e97716c9596179f4))

## [0.9.1](https://github.com/nurf-ai/ai/compare/v0.9.0...v0.9.1) (2026-09-09)


### Bug Fixes

* remove Temperature from RealtimeSessionConfig ([974ac60](https://github.com/nurf-ai/ai/commit/974ac608157604853c81a3490af9384fbf5d7607))

## [0.9.0](https://github.com/nurf-ai/ai/compare/v0.8.0...v0.9.0) (2026-09-09)


### Features

* add AudioProvider interface + fal Sonilo TTSFX/TTMusic ([6015df9](https://github.com/nurf-ai/ai/commit/6015df9c150c5f2243c0859597192b03bb5e6f80))
* add AudioProvider interface + fal Sonilo TTSFX/TTMusic ([4014f37](https://github.com/nurf-ai/ai/commit/4014f3711ad6d2a172b5e7df7b9e192acac0afc6))

## [0.8.0](https://github.com/nurf-ai/ai/compare/v0.7.2...v0.8.0) (2026-09-08)


### Features

* add RealtimeProvider for OpenAI Realtime API ([a837650](https://github.com/nurf-ai/ai/commit/a8376508a2005304037101dc8201128be5488832))
* add RealtimeProvider for OpenAI Realtime API (WebSocket voice) ([2fcd50e](https://github.com/nurf-ai/ai/commit/2fcd50e44b9508bce3f6caa7c2ad7110f3128e5f))


### Bug Fixes

* correct gpt-realtime-2 pricing ($4/$24/$32/$64) ([40134b6](https://github.com/nurf-ai/ai/commit/40134b6769d5c506ea651c629f06ee2d400555a2))
* realtime GA API format, integration tests, matrix update ([1e20b27](https://github.com/nurf-ai/ai/commit/1e20b27d40b9bb99ed9f6083a9aa8167b765ba8b))
* restore known-good matrix rows, reorder veo after gemini-omni ([9ec1881](https://github.com/nurf-ai/ai/commit/9ec188194470f205664bc0d91da80a95d961b6f6))

## [0.7.2](https://github.com/nurf-ai/ai/compare/v0.7.1...v0.7.2) (2026-09-08)


### Bug Fixes

* **errors:** a spent account is not a rate limit, and viewers are told neither ([eddc5fd](https://github.com/nurf-ai/ai/commit/eddc5fdaf07165f3cc6a7cc4a4a56d9e0fc0e572))

## [0.7.1](https://github.com/nurf-ai/ai/compare/v0.7.0...v0.7.1) (2026-09-06)


### Bug Fixes

* change default TTS voice to Coral ([edb636f](https://github.com/nurf-ai/ai/commit/edb636f6141be8468afc24d032b565c384819bc0))

## [0.7.0](https://github.com/nurf-ai/ai/compare/v0.6.0...v0.7.0) (2026-09-06)


### Features

* text-to-speech provider (OpenAI gpt-4o-mini-tts) ([f207ffe](https://github.com/nurf-ai/ai/commit/f207ffe62188c6f4f83488f0e2de87da07a8e03c))

## [0.6.0](https://github.com/nurf-ai/ai/compare/v0.5.3...v0.6.0) (2026-09-05)


### Features

* **stream:** emit tool-call argument deltas in StreamChunk ([4f2acdf](https://github.com/nurf-ai/ai/commit/4f2acdf38a9a11081ffa748ce183da907f90a41c))

## [0.5.3](https://github.com/nurf-ai/ai/compare/v0.5.2...v0.5.3) (2026-09-03)


### Bug Fixes

* **openai:** retry function tools with reasoning_effort none when the model refuses reasoning + tools ([d47b89c](https://github.com/nurf-ai/ai/commit/d47b89c4d2af0e9156901fe3e4774ac88e47e0cf))

## [0.5.2](https://github.com/nurf-ai/ai/compare/v0.5.1...v0.5.2) (2026-09-03)


### Bug Fixes

* **openai:** skip empty system prompt in structured output calls ([f45d910](https://github.com/nurf-ai/ai/commit/f45d910edd00c25ddc81b5905c189500fc198369))

## [0.5.1](https://github.com/nurf-ai/ai/compare/v0.5.0...v0.5.1) (2026-09-03)


### Bug Fixes

* **minimax:** map requested resolution onto H3's tiers (480P/768P/2K) ([d030234](https://github.com/nurf-ai/ai/commit/d0302347f01854cff0cf02223e1433a5f1919273))
* **veo:** fit resolution/duration to Veo 3.1 limits (1080p only at 8 s) ([a4fd7fd](https://github.com/nurf-ai/ai/commit/a4fd7fdbd914166b5210d54f89b5c211e261ce05))
* **video:** return clip bytes for keyed urls, log router fallbacks, MiniMax resolution case ([9ce7693](https://github.com/nurf-ai/ai/commit/9ce7693c6c85bec2c07da6710e78bfd2f0dd76d7))

## [0.5.0](https://github.com/nurf-ai/ai/compare/v0.4.2...v0.5.0) (2026-09-03)


### Features

* **video:** route to the requested model's provider first, fall back on defaults ([61cf34f](https://github.com/nurf-ai/ai/commit/61cf34f5789b50c34a0524e8bd47a987ef686c8a))

## [0.4.2](https://github.com/nurf-ai/ai/compare/v0.4.1...v0.4.2) (2026-09-02)


### Bug Fixes

* move Veo under Gemini provider in testmatrix ([48571cd](https://github.com/nurf-ai/ai/commit/48571cd62198c23fd63e13a14665211674342f5f))

## [0.4.1](https://github.com/nurf-ai/ai/compare/v0.4.0...v0.4.1) (2026-09-02)


### Bug Fixes

* penalize unpriced models in video router price scoring ([fe96bb8](https://github.com/nurf-ai/ai/commit/fe96bb846120b1042b5c7e130cb272f9ad1285f7))

## [0.4.0](https://github.com/nurf-ai/ai/compare/v0.3.0...v0.4.0) (2026-09-02)


### Features

* add Gemini video provider (Omni Flash Interactions API) ([4fa1c98](https://github.com/nurf-ai/ai/commit/4fa1c98b44c6f182b2e549405857b5013b47551c))
* add Veo 3.1 and MiniMax H3 direct video providers ([74cb5cf](https://github.com/nurf-ai/ai/commit/74cb5cfaa0f3463c471d4d7a79349fb104bf8d0f))
* add VideoRouter with generic multi-dimension routing ([da1a3de](https://github.com/nurf-ai/ai/commit/da1a3de995170965b22da75b40cfa3cb7830b990))
* per-token pricing for video/image, update model catalog ([f533045](https://github.com/nurf-ai/ai/commit/f533045faa7158dd70f1c4f46fb14f390a04214c))


### Bug Fixes

* gemini video duration via prompt timestamps, default 10s, text_to_video task ([121e3ba](https://github.com/nurf-ai/ai/commit/121e3bacb223b53363dd899dc12489986c8641a6))
* veo provider durationSeconds type, response envelope, I2V url-only ([b81c71b](https://github.com/nurf-ai/ai/commit/b81c71bd8ca065d7ba9b237a747cba658eb3f21c))

## [0.3.0](https://github.com/nurf-ai/ai/compare/v0.2.0...v0.3.0) (2026-09-02)


### Features

* context-stamped meter metadata, fal LTX-0.9 + auto t2v endpoint ([7519516](https://github.com/nurf-ai/ai/commit/75195164392e180f37e264b66cdf034c3341674b))

## [0.2.0](https://github.com/nurf-ai/ai/compare/v0.1.0...v0.2.0) (2026-08-31)


### Features

* add fal.ai video provider, VideoProvider interface, multimodal parts ([333a954](https://github.com/nurf-ai/ai/commit/333a954d18008536da52ea4bb434d360edcd1466))


### Bug Fixes

* openai gpt-image-1 edit, add image edit/caching tests ([9d67d00](https://github.com/nurf-ai/ai/commit/9d67d00529afa0c154367fb7d4af606b12535cd9))
