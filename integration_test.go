//go:build integration

package ai

import (
	"bytes"
	"context"
	"encoding/binary"
	"encoding/json"
	"image"
	"image/color"
	"image/png"
	"io"
	"math"
	"os"
	"strings"
	"sync"
	"testing"
	"time"

	"github.com/joho/godotenv"
)

func TestMain(m *testing.M) {
	godotenv.Overload(".env.test")
	os.Exit(m.Run())
}

type greeting struct {
	Message string `json:"message"`
}

func newCostTracker(t *testing.T) MeterHook {
	var mu sync.Mutex
	var totalUSD float64
	var totalIn, totalOut, totalCached int

	t.Cleanup(func() {
		mu.Lock()
		defer mu.Unlock()
		t.Logf("##cost## usd=%.6f in=%d out=%d cached=%d", totalUSD, totalIn, totalOut, totalCached)
	})

	return func(ev UsageEvent) {
		mu.Lock()
		totalUSD += ev.EstimatedCostUSD
		totalIn += ev.InputTokens
		totalOut += ev.OutputTokens
		totalCached += ev.CacheReadInputTokens
		mu.Unlock()
	}
}

func testPNGBytesSize(t *testing.T, w, h int) []byte {
	t.Helper()
	img := image.NewRGBA(image.Rect(0, 0, w, h))
	for y := range h {
		for x := range w {
			img.Set(x, y, color.RGBA{0, 0, 255, 255})
		}
	}
	var buf bytes.Buffer
	if err := png.Encode(&buf, img); err != nil {
		t.Fatalf("encode test png: %v", err)
	}
	return buf.Bytes()
}

func testPNGBytes(t *testing.T) []byte { return testPNGBytesSize(t, 64, 64) }

var testSchema = json.RawMessage(`{
	"type": "object",
	"properties": {
		"message": {"type": "string"}
	},
	"required": ["message"]
}`)

// --- Anthropic -----------------------------------------------------------

func TestAnthropicChat_Integration(t *testing.T) {
	key := os.Getenv("ANTHROPIC_API_KEY")
	if key == "" {
		t.Skip("ANTHROPIC_API_KEY not set")
	}
	t.Parallel()
	ctx := context.Background()

	t.Run("Chat", func(t *testing.T) {
		t.Parallel()
		p := NewAnthropicProvider(key, "claude-haiku-4-5")
		p.SetMeter(newCostTracker(t))
		resp, err := p.Chat(ctx, []Message{{Role: RoleUser, Content: "say hi in one word"}}, nil)
		if err != nil {
			t.Fatalf("chat: %v", err)
		}
		if resp.Content == "" {
			t.Fatal("empty response")
		}
		t.Logf("response: %s", resp.Content)
	})

	t.Run("Reasoning", func(t *testing.T) {
		t.Parallel()
		p := NewAnthropicProvider(key, "claude-haiku-4-5")
		p.SetMeter(newCostTracker(t))
		ctx := WithReasoningEffort(ctx, "low")
		resp, err := p.Chat(ctx, []Message{{Role: RoleUser, Content: "what is 2+2?"}}, nil)
		if err != nil {
			t.Fatalf("reasoning: %v", err)
		}
		if resp.Content == "" {
			t.Fatal("empty response")
		}
		t.Logf("response: %s", resp.Content)
	})

	t.Run("StructuredOutput", func(t *testing.T) {
		t.Parallel()
		p := NewAnthropicProvider(key, "claude-haiku-4-5")
		p.SetMeter(newCostTracker(t))
		var out greeting
		err := p.CreateStructuredOutput(ctx, "greet me briefly", "respond with a greeting", &out)
		if err != nil {
			t.Fatalf("structured output: %v", err)
		}
		if out.Message == "" {
			t.Fatal("empty message")
		}
		t.Logf("greeting: %s", out.Message)
	})

	t.Run("StructuredOutputFromSchema", func(t *testing.T) {
		t.Parallel()
		p := NewAnthropicProvider(key, "claude-haiku-4-5")
		p.SetMeter(newCostTracker(t))
		result, err := p.CreateStructuredOutputFromSchema(ctx, "greet me briefly", "respond with a greeting", testSchema)
		if err != nil {
			t.Fatalf("structured output from schema: %v", err)
		}
		if result["message"] == nil || result["message"] == "" {
			t.Fatal("empty message")
		}
		t.Logf("greeting: %v", result["message"])
	})

	// claude-sonnet-5-5 rejects a forced tool_choice: structured output rides
	// tool_choice auto + a system nudge there.
	t.Run("StructuredOutput_Sonnet55", func(t *testing.T) {
		t.Parallel()
		p := NewAnthropicProvider(key, "claude-sonnet-5-5")
		p.SetMeter(newCostTracker(t))
		var out greeting
		if err := p.CreateStructuredOutput(ctx, "greet me briefly", "respond with a greeting", &out); err != nil {
			t.Fatalf("structured output: %v", err)
		}
		if out.Message == "" {
			t.Fatal("empty message")
		}
		t.Logf("greeting: %s", out.Message)
	})

	t.Run("StructuredOutputFromSchema_Sonnet55", func(t *testing.T) {
		t.Parallel()
		p := NewAnthropicProvider(key, "claude-sonnet-5-5")
		p.SetMeter(newCostTracker(t))
		result, err := p.CreateStructuredOutputFromSchema(ctx, "greet me briefly", "respond with a greeting", testSchema)
		if err != nil {
			t.Fatalf("structured output from schema: %v", err)
		}
		if result["message"] == nil || result["message"] == "" {
			t.Fatal("empty message")
		}
		t.Logf("greeting: %v", result["message"])
	})

	t.Run("ChatWithTools", func(t *testing.T) {
		t.Parallel()
		p := NewAnthropicProvider(key, "claude-haiku-4-5")
		p.SetMeter(newCostTracker(t))
		tools := []Tool{{
			Name:        "get_weather",
			Description: "Get weather for a city",
			Parameters: map[string]any{
				"type": "object",
				"properties": map[string]any{
					"city": map[string]any{"type": "string"},
				},
				"required": []string{"city"},
			},
		}}
		resp, err := p.Chat(ctx, []Message{{Role: RoleUser, Content: "what's the weather in tokyo?"}}, tools)
		if err != nil {
			t.Fatalf("chat with tools: %v", err)
		}
		if resp.Content == "" && len(resp.ToolCalls) == 0 {
			t.Fatal("no content or tool calls")
		}
		if len(resp.ToolCalls) > 0 {
			t.Logf("tool call: %s(%s)", resp.ToolCalls[0].Name, string(resp.ToolCalls[0].Arguments))
		} else {
			t.Logf("response: %s", resp.Content)
		}
	})

	t.Run("Stream", func(t *testing.T) {
		t.Parallel()
		p := NewAnthropicProvider(key, "claude-haiku-4-5")
		p.SetMeter(newCostTracker(t))
		chunks, result := Stream(ctx, p, []Message{{Role: RoleUser, Content: "say hi in one word"}}, nil)
		var got strings.Builder
		for chunk, err := range chunks {
			if err != nil {
				t.Fatalf("stream chunk error: %v", err)
			}
			got.WriteString(chunk.Text)
		}
		if got.Len() == 0 {
			t.Fatal("no streamed text")
		}
		t.Logf("streamed: %s", got.String())
		resp, err := result.Response()
		if err != nil {
			t.Fatalf("stream response: %v", err)
		}
		if resp.Content != got.String() {
			t.Errorf("response %q != streamed %q", resp.Content, got.String())
		}
	})

	t.Run("StreamWithChan", func(t *testing.T) {
		t.Parallel()
		p := NewAnthropicProvider(key, "claude-haiku-4-5")
		p.SetMeter(newCostTracker(t))
		ch, wait := StreamWithChan(ctx, p, []Message{{Role: RoleUser, Content: "say hi in one word"}}, nil)
		var got strings.Builder
		for chunk := range ch {
			got.WriteString(chunk.Text)
		}
		if got.Len() == 0 {
			t.Fatal("no streamed text")
		}
		resp, err := wait()
		if err != nil {
			t.Fatalf("stream wait: %v", err)
		}
		if resp.Content != got.String() {
			t.Errorf("response %q != streamed %q", resp.Content, got.String())
		}
	})

	t.Run("PromptCaching", func(t *testing.T) {
		t.Parallel()
		p := NewAnthropicProvider(key, "claude-haiku-4-5")

		costHook := newCostTracker(t)
		var mu sync.Mutex
		var events []UsageEvent
		p.SetMeter(func(ev UsageEvent) {
			costHook(ev)
			mu.Lock()
			events = append(events, ev)
			mu.Unlock()
		})

		sysPrompt := "You are a helpful assistant.\n" + strings.Repeat("Context line for prompt cache integration test padding. ", 500)
		cacheCtx := WithCacheSysPrompt(ctx)
		msgs := []Message{
			{Role: RoleSystem, Content: sysPrompt},
			{Role: RoleUser, Content: "say hi in one word"},
		}

		if _, err := p.Chat(cacheCtx, msgs, nil); err != nil {
			t.Fatalf("first call: %v", err)
		}

		mu.Lock()
		if len(events) == 0 || events[0].CacheCreationInputTokens == 0 {
			mu.Unlock()
			t.Skip("prompt caching not available for this model/key (cache_create=0)")
		}
		mu.Unlock()

		if _, err := p.Chat(cacheCtx, msgs, nil); err != nil {
			t.Fatalf("second call: %v", err)
		}

		mu.Lock()
		defer mu.Unlock()
		if len(events) < 2 {
			t.Fatalf("expected 2 meter events, got %d", len(events))
		}
		if events[1].CacheReadInputTokens == 0 {
			t.Error("second call: expected CacheReadInputTokens > 0")
		}
		t.Logf("call 1: cache_create=%d cache_read=%d", events[0].CacheCreationInputTokens, events[0].CacheReadInputTokens)
		t.Logf("call 2: cache_create=%d cache_read=%d", events[1].CacheCreationInputTokens, events[1].CacheReadInputTokens)
	})
}

// --- OpenAI --------------------------------------------------------------

func TestOpenAI_Integration(t *testing.T) {
	key := os.Getenv("OPENAI_API_KEY")
	if key == "" {
		t.Skip("OPENAI_API_KEY not set")
	}
	t.Parallel()
	ctx := context.Background()

	t.Run("Chat", func(t *testing.T) {
		t.Parallel()
		p := NewOpenAIProvider(key, "gpt-4o-mini")
		p.SetMeter(newCostTracker(t))
		resp, err := p.Chat(ctx, []Message{{Role: RoleUser, Content: "say hi in one word"}}, nil)
		if err != nil {
			t.Fatalf("chat: %v", err)
		}
		if resp.Content == "" {
			t.Fatal("empty response")
		}
		t.Logf("response: %s", resp.Content)
	})

	t.Run("Reasoning", func(t *testing.T) {
		t.Parallel()
		p := NewOpenAIProvider(key, "gpt-5-mini")
		p.SetMeter(newCostTracker(t))
		ctx := WithReasoningEffort(ctx, "low")
		resp, err := p.Chat(ctx, []Message{{Role: RoleUser, Content: "what is 2+2?"}}, nil)
		if err != nil {
			t.Fatalf("reasoning: %v", err)
		}
		if resp.Content == "" {
			t.Fatal("empty response")
		}
		t.Logf("response: %s", resp.Content)
	})

	t.Run("StructuredOutput", func(t *testing.T) {
		t.Parallel()
		p := NewOpenAIProvider(key, "gpt-4o-mini")
		p.SetMeter(newCostTracker(t))
		var out greeting
		err := p.CreateStructuredOutput(ctx, "greet me briefly", "respond with a greeting", &out)
		if err != nil {
			t.Fatalf("structured output: %v", err)
		}
		if out.Message == "" {
			t.Fatal("empty message")
		}
		t.Logf("greeting: %s", out.Message)
	})

	t.Run("StructuredOutputFromSchema", func(t *testing.T) {
		t.Parallel()
		p := NewOpenAIProvider(key, "gpt-4o-mini")
		p.SetMeter(newCostTracker(t))
		result, err := p.CreateStructuredOutputFromSchema(ctx, "greet me briefly", "respond with a greeting", testSchema)
		if err != nil {
			t.Fatalf("structured output from schema: %v", err)
		}
		if result["message"] == nil || result["message"] == "" {
			t.Fatal("empty message")
		}
		t.Logf("greeting: %v", result["message"])
	})

	t.Run("ChatWithTools", func(t *testing.T) {
		t.Parallel()
		p := NewOpenAIProvider(key, "gpt-4o-mini")
		p.SetMeter(newCostTracker(t))
		tools := []Tool{{
			Name:        "get_weather",
			Description: "Get weather for a city",
			Parameters: map[string]any{
				"type": "object",
				"properties": map[string]any{
					"city": map[string]any{"type": "string"},
				},
				"required": []string{"city"},
			},
		}}
		resp, err := p.Chat(ctx, []Message{{Role: RoleUser, Content: "what's the weather in tokyo?"}}, tools)
		if err != nil {
			t.Fatalf("chat with tools: %v", err)
		}
		if resp.Content == "" && len(resp.ToolCalls) == 0 {
			t.Fatal("no content or tool calls")
		}
		if len(resp.ToolCalls) > 0 {
			t.Logf("tool call: %s(%s)", resp.ToolCalls[0].Name, string(resp.ToolCalls[0].Arguments))
		}
	})

	t.Run("Stream", func(t *testing.T) {
		t.Parallel()
		p := NewOpenAIProvider(key, "gpt-4o-mini")
		p.SetMeter(newCostTracker(t))
		chunks, result := Stream(ctx, p, []Message{{Role: RoleUser, Content: "say hi in one word"}}, nil)
		var got strings.Builder
		for chunk, err := range chunks {
			if err != nil {
				t.Fatalf("stream chunk error: %v", err)
			}
			got.WriteString(chunk.Text)
		}
		if got.Len() == 0 {
			t.Fatal("no streamed text")
		}
		t.Logf("streamed: %s", got.String())
		resp, err := result.Response()
		if err != nil {
			t.Fatalf("stream response: %v", err)
		}
		if resp.Content != got.String() {
			t.Errorf("response %q != streamed %q", resp.Content, got.String())
		}
	})

	t.Run("Embeddings", func(t *testing.T) {
		t.Parallel()
		p := NewOpenAIProvider(key, "")
		p.SetMeter(newCostTracker(t))
		vectors, err := p.EmbedText(ctx, []string{"hello world", "goodbye"})
		if err != nil {
			t.Fatalf("embed: %v", err)
		}
		if len(vectors) != 2 {
			t.Fatalf("expected 2 vectors, got %d", len(vectors))
		}
		if len(vectors[0]) == 0 {
			t.Fatal("empty embedding vector")
		}
		t.Logf("dims: %d", len(vectors[0]))
	})

	t.Run("STT", func(t *testing.T) {
		t.Parallel()
		stt := newOpenAISTTProvider(key, "whisper-1")
		// Minimal valid WAV: 44-byte header + 1 sample of silence
		wav := make([]byte, 46)
		copy(wav, "RIFF")
		wav[4], wav[5], wav[6], wav[7] = 38, 0, 0, 0
		copy(wav[8:], "WAVE")
		copy(wav[12:], "fmt ")
		wav[16], wav[17], wav[18], wav[19] = 16, 0, 0, 0
		wav[20], wav[21] = 1, 0
		wav[22], wav[23] = 1, 0
		wav[24], wav[25], wav[26], wav[27] = 0x80, 0x3E, 0, 0
		wav[28], wav[29], wav[30], wav[31] = 0x00, 0x7D, 0, 0
		wav[32], wav[33] = 2, 0
		wav[34], wav[35] = 16, 0
		copy(wav[36:], "data")
		wav[40], wav[41], wav[42], wav[43] = 2, 0, 0, 0
		_, err := stt.Transcribe(ctx, strings.NewReader(string(wav)), "silence.wav")
		if err != nil {
			t.Logf("stt (may be expected for silent audio): %v", err)
		} else {
			t.Log("stt: ok")
		}
	})

	t.Run("TTS", func(t *testing.T) {
		t.Parallel()
		tts := newOpenAITTSProvider(key, "")
		tts.SetMeter(newCostTracker(t))
		synth := func(format string) []byte {
			rc, err := tts.Synthesize(ctx, TTSRequest{Text: "hello from nurf", Format: format})
			if err != nil {
				t.Fatalf("tts %s: %v", format, err)
			}
			defer rc.Close()
			audio, err := io.ReadAll(rc)
			if err != nil {
				t.Fatalf("tts %s read: %v", format, err)
			}
			if len(audio) < 64 {
				t.Fatalf("tts %s: %d bytes, expected audio", format, len(audio))
			}
			return audio
		}
		mp3 := synth("")
		if !(string(mp3[:3]) == "ID3" || (mp3[0] == 0xFF && mp3[1]&0xE0 == 0xE0)) {
			t.Fatalf("mp3: bad magic % x", mp3[:4])
		}
		wav := synth("wav")
		if string(wav[:4]) != "RIFF" || string(wav[8:12]) != "WAVE" {
			t.Fatalf("wav: bad magic % x", wav[:12])
		}
		if _, err := tts.Synthesize(ctx, TTSRequest{Text: strings.Repeat("a", openAITTSMaxChars+1)}); err == nil {
			t.Fatal("expected error above the char cap")
		}
		t.Logf("tts: mp3 %d bytes, wav %d bytes", len(mp3), len(wav))
	})

	t.Run("Moderation", func(t *testing.T) {
		t.Parallel()
		mod := NewOpenAIModerationProvider(key)
		result, err := mod.Check(ctx, "hello, how are you?")
		if err != nil {
			t.Fatalf("moderation: %v", err)
		}
		if result.Flagged {
			t.Fatal("benign input flagged")
		}
		t.Logf("flagged: %v", result.Flagged)
	})

	t.Run("ImageGenerate", func(t *testing.T) {
		t.Parallel()
		img := newOpenAIImageProvider(key, "gpt-image-2.6-flare")
		img.SetMeter(newCostTracker(t))
		b64, err := img.Generate(ctx, "a solid blue square", "", "")
		if err != nil {
			t.Fatalf("image generate: %v", err)
		}
		if len(b64) == 0 {
			t.Fatal("empty image")
		}
		t.Logf("image b64 len: %d", len(b64))
	})

	t.Run("ImageEdit", func(t *testing.T) {
		t.Parallel()
		img := newOpenAIImageProvider(key, "gpt-image-2.6-flare")
		img.SetMeter(newCostTracker(t))
		b64, err := img.Edit(ctx, testPNGBytes(t), "add a small red circle in the center")
		if err != nil {
			t.Fatalf("image edit: %v", err)
		}
		if len(b64) == 0 {
			t.Fatal("empty edited image")
		}
		t.Logf("edited image b64 len: %d", len(b64))
	})
}

// --- Realtime ------------------------------------------------------------

func TestRealtime_Integration(t *testing.T) {
	key := os.Getenv("OPENAI_API_KEY")
	if key == "" {
		t.Skip("OPENAI_API_KEY not set")
	}
	t.Parallel()
	ctx := context.Background()

	t.Run("TextRoundtrip", func(t *testing.T) {
		t.Parallel()
		p := NewOpenAIRealtimeProvider(key, "gpt-realtime-2.1-mini")
		p.SetMeter(newCostTracker(t))

		// Formats are set explicitly so the live API validates the audio
		// format wire shape — the beta names are rejected by the GA API.
		err := p.Connect(ctx, RealtimeSessionConfig{
			Voice:             "coral",
			Instructions:      "respond in exactly one short sentence",
			InputAudioFormat:  "pcm16",
			OutputAudioFormat: "pcm16",
		})
		if err != nil {
			t.Fatalf("connect: %v", err)
		}
		defer func() { _ = p.Close() }()

		if err := p.AddMessage("user", "say hi"); err != nil {
			t.Fatalf("add message: %v", err)
		}
		if err := p.CreateResponse(); err != nil {
			t.Fatalf("create response: %v", err)
		}

		var gotText, gotDone, gotAudio, gotTranscript bool
		timeout := time.After(30 * time.Second)
		for !gotDone {
			select {
			case ev, ok := <-p.Recv():
				if !ok {
					t.Fatal("channel closed before response.done")
				}
				switch ev.Type {
				case RTTextDelta, RTTranscript:
					gotText = true
					gotTranscript = true
					t.Logf("delta: %q", ev.Text)
				case RTAudioDelta:
					gotAudio = true
					t.Logf("audio chunk: %d bytes", len(ev.Audio))
				case RTResponseDone:
					gotDone = true
					if ev.Usage != nil {
						t.Logf("usage: in=%d out=%d total=%d (audio_in=%d audio_out=%d)",
							ev.Usage.InputTokens, ev.Usage.OutputTokens, ev.Usage.TotalTokens,
							ev.Usage.InputAudioTokens, ev.Usage.OutputAudioTokens)
					}
				case RTError:
					t.Fatalf("error event: %v", ev.Error)
				}
			case <-timeout:
				t.Fatal("timeout waiting for response")
			}
		}
		// The default modality is audio, so a healthy session yields audio
		// deltas plus the assistant transcript. Asserting this is what catches
		// beta/GA event-name drift: the renamed events fall through to the
		// unhandled-event default and every delta silently disappears.
		if !gotAudio {
			t.Error("no audio deltas received — response.output_audio.delta not reaching the caller")
		}
		if !gotTranscript {
			t.Error("no transcript deltas received — response.output_audio_transcript.delta not reaching the caller")
		}
		if !gotText {
			t.Log("no text-modality deltas (expected for an audio response)")
		}
	})

	t.Run("ToolCall", func(t *testing.T) {
		t.Parallel()
		p := NewOpenAIRealtimeProvider(key, "gpt-realtime-2.1-mini")
		p.SetMeter(newCostTracker(t))

		err := p.Connect(ctx, RealtimeSessionConfig{
			Voice:        "coral",
			Instructions: "always use the ping tool before answering",
			Tools: []Tool{{
				Name:        "ping",
				Description: "ping a host",
				Parameters: map[string]any{
					"type": "object",
					"properties": map[string]any{
						"host": map[string]any{"type": "string"},
					},
					"required": []string{"host"},
				},
			}},
		})
		if err != nil {
			t.Fatalf("connect: %v", err)
		}
		defer func() { _ = p.Close() }()

		if err := p.AddMessage("user", "ping google.com"); err != nil {
			t.Fatalf("add message: %v", err)
		}
		if err := p.CreateResponse(); err != nil {
			t.Fatalf("create response: %v", err)
		}

		timeout := time.After(30 * time.Second)
		for {
			select {
			case ev, ok := <-p.Recv():
				if !ok {
					t.Fatal("channel closed")
				}
				switch ev.Type {
				case RTToolCall:
					t.Logf("tool call: %s(%s)", ev.ToolCall.Name, string(ev.ToolCall.Arguments))
					if ev.ToolCall.Name != "ping" {
						t.Fatalf("want ping, got %s", ev.ToolCall.Name)
					}
					if err := p.SendToolResult(ev.ToolCall.CallID, `{"latency_ms":12}`); err != nil {
						t.Fatalf("send tool result: %v", err)
					}
					if err := p.CreateResponse(); err != nil {
						t.Fatalf("create response: %v", err)
					}
				case RTResponseDone:
					t.Log("response done")
					return
				case RTError:
					t.Fatalf("error: %v", ev.Error)
				}
			case <-timeout:
				t.Fatal("timeout")
			}
		}
	})
}

// --- Gemini --------------------------------------------------------------

func TestGemini_Integration(t *testing.T) {
	key := os.Getenv("GEMINI_API_KEY")
	if key == "" {
		t.Skip("GEMINI_API_KEY not set")
	}
	t.Parallel()
	ctx := context.Background()

	t.Run("Chat", func(t *testing.T) {
		t.Parallel()
		p, err := NewGeminiProvider(ctx, key, "gemini-3.6-flash")
		if err != nil {
			t.Fatalf("create provider: %v", err)
		}
		p.SetMeter(newCostTracker(t))
		resp, err := p.Chat(ctx, []Message{{Role: RoleUser, Content: "say hi in one word"}}, nil)
		if err != nil {
			t.Fatalf("chat: %v", err)
		}
		if resp.Content == "" {
			t.Fatal("empty response")
		}
		t.Logf("response: %s", resp.Content)
	})

	t.Run("StructuredOutput", func(t *testing.T) {
		t.Parallel()
		p, err := NewGeminiProvider(ctx, key, "gemini-3.6-flash")
		if err != nil {
			t.Fatalf("create provider: %v", err)
		}
		p.SetMeter(newCostTracker(t))
		var out greeting
		err = p.CreateStructuredOutput(ctx, "greet me briefly", "respond with a greeting", &out)
		if err != nil {
			t.Fatalf("structured output: %v", err)
		}
		if out.Message == "" {
			t.Fatal("empty message")
		}
		t.Logf("greeting: %s", out.Message)
	})

	t.Run("StructuredOutputFromSchema", func(t *testing.T) {
		t.Parallel()
		p, err := NewGeminiProvider(ctx, key, "gemini-3.6-flash")
		if err != nil {
			t.Fatalf("create provider: %v", err)
		}
		p.SetMeter(newCostTracker(t))
		result, err := p.CreateStructuredOutputFromSchema(ctx, "greet me briefly", "respond with a greeting", testSchema)
		if err != nil {
			t.Fatalf("structured output from schema: %v", err)
		}
		if result["message"] == nil || result["message"] == "" {
			t.Fatal("empty message")
		}
		t.Logf("greeting: %v", result["message"])
	})

	t.Run("ChatWithTools", func(t *testing.T) {
		t.Parallel()
		p, err := NewGeminiProvider(ctx, key, "gemini-3.6-flash")
		if err != nil {
			t.Fatalf("create provider: %v", err)
		}
		p.SetMeter(newCostTracker(t))
		tools := []Tool{{
			Name:        "get_weather",
			Description: "Get weather for a city",
			Parameters: map[string]any{
				"type": "object",
				"properties": map[string]any{
					"city": map[string]any{"type": "string"},
				},
				"required": []string{"city"},
			},
		}}
		resp, err := p.Chat(ctx, []Message{{Role: RoleUser, Content: "what's the weather in tokyo?"}}, tools)
		if err != nil {
			t.Fatalf("chat with tools: %v", err)
		}
		if resp.Content == "" && len(resp.ToolCalls) == 0 {
			t.Fatal("no content or tool calls")
		}
		if len(resp.ToolCalls) > 0 {
			t.Logf("tool call: %s(%s)", resp.ToolCalls[0].Name, string(resp.ToolCalls[0].Arguments))
		}
	})

	t.Run("Stream", func(t *testing.T) {
		t.Parallel()
		p, err := NewGeminiProvider(ctx, key, "gemini-3.6-flash")
		if err != nil {
			t.Fatalf("create provider: %v", err)
		}
		p.SetMeter(newCostTracker(t))
		chunks, result := Stream(ctx, p, []Message{{Role: RoleUser, Content: "say hi in one word"}}, nil)
		var got strings.Builder
		for chunk, err := range chunks {
			if err != nil {
				t.Fatalf("stream chunk error: %v", err)
			}
			got.WriteString(chunk.Text)
		}
		if got.Len() == 0 {
			t.Fatal("no streamed text")
		}
		t.Logf("streamed: %s", got.String())
		resp, err := result.Response()
		if err != nil {
			t.Fatalf("stream response: %v", err)
		}
		if resp.Content != got.String() {
			t.Errorf("response %q != streamed %q", resp.Content, got.String())
		}
	})

	t.Run("ImageGenerate", func(t *testing.T) {
		t.Parallel()
		img, err := newGeminiImageProvider(ctx, key, "")
		if err != nil {
			t.Fatalf("create image provider: %v", err)
		}
		b64, err := img.Generate(ctx, "a solid blue square", "", "")
		if err != nil {
			t.Fatalf("image generate: %v", err)
		}
		if len(b64) == 0 {
			t.Fatal("empty image")
		}
		t.Logf("image b64 len: %d", len(b64))
	})

	t.Run("ImageEdit", func(t *testing.T) {
		t.Parallel()
		img, err := newGeminiImageProvider(ctx, key, "")
		if err != nil {
			t.Fatalf("create image provider: %v", err)
		}
		b64, err := img.Edit(ctx, testPNGBytes(t), "add a small red circle in the center")
		if err != nil {
			t.Fatalf("image edit: %v", err)
		}
		if len(b64) == 0 {
			t.Fatal("empty edited image")
		}
		t.Logf("edited image b64 len: %d", len(b64))
	})

	t.Run("ImageEditWithReference", func(t *testing.T) {
		t.Parallel()
		img, err := newGeminiImageProvider(ctx, key, "")
		if err != nil {
			t.Fatalf("create image provider: %v", err)
		}
		source := testPNGBytes(t)
		b64, err := img.EditWithReference(ctx, source, source, "Generate a new image: take the first image and recolor it using the palette of the second image")
		if err != nil {
			t.Fatalf("image edit with reference: %v", err)
		}
		if len(b64) == 0 {
			t.Fatal("empty edited image")
		}
		t.Logf("edited image b64 len: %d", len(b64))
	})
}

// --- Hugging Face --------------------------------------------------------

func TestHuggingFace_Integration(t *testing.T) {
	key := os.Getenv("HF_API_KEY")
	if key == "" {
		t.Skip("HF_API_KEY not set")
	}
	t.Parallel()
	models := []string{
		"moonshotai/Kimi-K2-Instruct-0905",
		"moonshotai/Kimi-K3",
	}

	for _, model := range models {
		model := model
		t.Run(model, func(t *testing.T) {
			t.Parallel()
			testOpenAICompatChat(t, func() *openAICompat { return &NewHuggingFaceProvider(key, model, "").openAICompat })
		})
	}
}

// --- OpenRouter ----------------------------------------------------------

func TestOpenRouter_Integration(t *testing.T) {
	key := os.Getenv("OPENROUTER_API_KEY")
	if key == "" {
		t.Skip("OPENROUTER_API_KEY not set")
	}
	t.Parallel()
	models := []string{
		"moonshotai/kimi-k3",
		"qwen/qwen3.8-omni-flash",
	}

	for _, model := range models {
		model := model
		t.Run(model, func(t *testing.T) {
			t.Parallel()
			if model == "qwen/qwen3.8-omni-flash" {
				t.Run("AudioInput", func(t *testing.T) {
					p := NewOpenRouterProvider(key, model).WithMeter(newCostTracker(t))
					// Two short beeps separated by silence, 16 kHz mono PCM.
					wav := make([]byte, 44+32000)
					copy(wav, "RIFF")
					copy(wav[8:], "WAVEfmt ")
					copy(wav[36:], "data")
					for offset, n := range map[int]uint32{4: uint32(len(wav) - 8), 16: 16, 20: 1 | 1<<16, 24: 16000, 28: 32000, 32: 2 | 16<<16, 40: 32000} {
						binary.LittleEndian.PutUint32(wav[offset:], n)
					}
					for i := range 16000 {
						if i%8000 < 4000 {
							binary.LittleEndian.PutUint16(wav[44+i*2:], uint16(int16(12000*math.Sin(2*math.Pi*660*float64(i)/16000))))
						}
					}
					ctx, cancel := context.WithTimeout(t.Context(), 45*time.Second)
					defer cancel()
					messages := []Message{{Role: RoleUser, Parts: []Part{
						TextPart{Text: "Call classify for this audio. Choose the dominant sound."},
						FilePart{MediaType: "audio/wav", Data: wav},
					}}}
					tools := []Tool{{Name: "classify", Description: "Classify a recording", Parameters: map[string]any{
						"type": "object", "properties": map[string]any{"sound": map[string]any{
							"type": "string", "enum": []string{"speech", "beeps", "rain"},
						}}, "required": []string{"sound"},
					}}}
					resp, err := p.Chat(ctx, messages, tools)
					if err != nil {
						t.Fatal(err)
					}
					var args struct{ Sound string }
					if len(resp.ToolCalls) != 1 || resp.ToolCalls[0].Name != "classify" || json.Unmarshal(resp.ToolCalls[0].Arguments, &args) != nil || args.Sound != "beeps" {
						t.Fatalf("expected classify with sound beeps, got %+v", resp.ToolCalls)
					}
				})
			}
			testOpenAICompatChat(t, func() *openAICompat { return &NewOpenRouterProvider(key, model).openAICompat })
		})
	}
}

// --- ElevenLabs ----------------------------------------------------------

func TestElevenLabs_Integration(t *testing.T) {
	key := os.Getenv("ELEVENLABS_API_KEY")
	if key == "" {
		t.Skip("ELEVENLABS_API_KEY not set")
	}
	t.Parallel()
	ctx := context.Background()

	synth := func(t *testing.T, tts *ElevenLabsTTSProvider, text, format string) []byte {
		t.Helper()
		rc, err := tts.Synthesize(ctx, TTSRequest{Text: text, Format: format})
		if err != nil {
			t.Fatalf("tts %s: %v", format, err)
		}
		defer rc.Close()
		audio, err := io.ReadAll(rc)
		if err != nil {
			t.Fatalf("tts %s read: %v", format, err)
		}
		if len(audio) < 64 {
			t.Fatalf("tts %s: %d bytes, expected audio", format, len(audio))
		}
		return audio
	}

	t.Run("STT", func(t *testing.T) {
		t.Parallel()
		// real speech to transcribe: synthesized, unmetered
		audio := synth(t, NewElevenLabsTTSProvider(key, ""), "The quick brown fox jumps over the lazy dog.", "")
		stt := NewElevenLabsSTTProvider(key, "")
		var cost float64
		stt.SetMeter(func(ev UsageEvent) { cost += ev.EstimatedCostUSD })
		text, err := stt.Transcribe(ctx, bytes.NewReader(audio), "fox.mp3")
		if err != nil {
			t.Fatalf("stt: %v", err)
		}
		if !strings.Contains(strings.ToLower(text), "fox") {
			t.Fatalf("transcript %q lacks \"fox\"", text)
		}
		if cost <= 0 {
			t.Fatalf("expected cost, got %v", cost)
		}
		t.Logf("stt: %q ($%.6f)", text, cost)
	})

	t.Run("TTS", func(t *testing.T) {
		t.Parallel()
		tts := NewElevenLabsTTSProvider(key, "")
		tts.SetMeter(newCostTracker(t))
		mp3 := synth(t, tts, "hello from nurf", "")
		if !(string(mp3[:3]) == "ID3" || (mp3[0] == 0xFF && mp3[1]&0xE0 == 0xE0)) {
			t.Fatalf("mp3: bad magic % x", mp3[:4])
		}
		pcm := synth(t, tts, "hello from nurf", "pcm")
		if _, err := tts.Synthesize(ctx, TTSRequest{Text: "hi", Voice: "no-such-voice"}); err == nil {
			t.Fatal("expected error for an unknown voice")
		}
		t.Logf("tts: mp3 %d bytes, pcm %d bytes", len(mp3), len(pcm))
	})

	t.Run("TTSFX", func(t *testing.T) {
		t.Parallel()
		p := NewElevenLabsAudioProvider(key, "")
		p.SetMeter(newCostTracker(t))
		res, err := p.Generate(ctx, AudioRequest{Prompt: "a short door bell chime", Duration: 2})
		if err != nil {
			t.Fatalf("audio generate: %v", err)
		}
		if !strings.HasPrefix(res.URL, "data:audio/") {
			t.Fatalf("expected an audio data uri, got %.40q", res.URL)
		}
		if res.CostUSD <= 0 {
			t.Fatalf("expected cost, got %+v", res)
		}
		t.Logf("audio: %d bytes (%.1fs, $%.4f, %s)", res.FileSize, res.Duration, res.CostUSD, res.Elapsed)
	})
}

// testOpenAICompatChat runs the chat capability subtests against an
// OpenAI-compatible provider (Hugging Face, OpenRouter).
func testOpenAICompatChat(t *testing.T, newP func() *openAICompat) {
	ctx := context.Background()

	t.Run("Chat", func(t *testing.T) {
		t.Parallel()
		p := newP()
		p.SetMeter(newCostTracker(t))
		resp, err := p.Chat(ctx, []Message{{Role: RoleUser, Content: "say hi in one word"}}, nil)
		if err != nil {
			t.Fatalf("chat: %v", err)
		}
		if resp.Content == "" {
			t.Fatal("empty response")
		}
		t.Logf("response: %s", resp.Content)
	})

	t.Run("StructuredOutput", func(t *testing.T) {
		t.Parallel()
		p := newP()
		p.SetMeter(newCostTracker(t))
		var out greeting
		err := p.CreateStructuredOutput(ctx, "greet me briefly", "respond with a greeting", &out)
		if err != nil {
			t.Fatalf("structured output: %v", err)
		}
		if out.Message == "" {
			t.Fatal("empty message")
		}
		t.Logf("greeting: %s", out.Message)
	})

	t.Run("StructuredOutputFromSchema", func(t *testing.T) {
		t.Parallel()
		p := newP()
		p.SetMeter(newCostTracker(t))
		result, err := p.CreateStructuredOutputFromSchema(ctx, "greet me briefly", "respond with a greeting", testSchema)
		if err != nil {
			t.Fatalf("structured output from schema: %v", err)
		}
		if result["message"] == nil || result["message"] == "" {
			t.Fatal("empty message")
		}
		t.Logf("greeting: %v", result["message"])
	})

	t.Run("ChatWithTools", func(t *testing.T) {
		t.Parallel()
		p := newP()
		p.SetMeter(newCostTracker(t))
		tools := []Tool{{
			Name:        "get_weather",
			Description: "Get weather for a city",
			Parameters: map[string]any{
				"type": "object",
				"properties": map[string]any{
					"city": map[string]any{"type": "string"},
				},
				"required": []string{"city"},
			},
		}}
		resp, err := p.Chat(ctx, []Message{{Role: RoleUser, Content: "what's the weather in tokyo?"}}, tools)
		if err != nil {
			t.Fatalf("chat with tools: %v", err)
		}
		if resp.Content == "" && len(resp.ToolCalls) == 0 {
			t.Fatal("no content or tool calls")
		}
		if len(resp.ToolCalls) > 0 {
			t.Logf("tool call: %s(%s)", resp.ToolCalls[0].Name, string(resp.ToolCalls[0].Arguments))
		}
	})

	t.Run("Stream", func(t *testing.T) {
		t.Parallel()
		p := newP()
		p.SetMeter(newCostTracker(t))
		chunks, result := Stream(ctx, p, []Message{{Role: RoleUser, Content: "say hi in one word"}}, nil)
		var got strings.Builder
		for chunk, err := range chunks {
			if err != nil {
				t.Fatalf("stream chunk error: %v", err)
			}
			got.WriteString(chunk.Text)
		}
		if got.Len() == 0 {
			t.Fatal("no streamed text")
		}
		t.Logf("streamed: %s", got.String())
		resp, err := result.Response()
		if err != nil {
			t.Fatalf("stream response: %v", err)
		}
		if resp.Content != got.String() {
			t.Errorf("response %q != streamed %q", resp.Content, got.String())
		}
	})
}

// --- fal Image -----------------------------------------------------------

func TestFalImage_Integration(t *testing.T) {
	key := os.Getenv("FAL_API_KEY")
	if key == "" {
		t.Skip("FAL_API_KEY not set")
	}
	t.Parallel()
	ctx := context.Background()

	t.Run("ImageGenerate", func(t *testing.T) {
		t.Parallel()
		img := NewFalImageProvider(key, "", nil...)
		img.SetMeter(newCostTracker(t))
		b64, err := img.Generate(ctx, "a solid blue square", "", "")
		if err != nil {
			t.Fatalf("image generate: %v", err)
		}
		if len(b64) == 0 {
			t.Fatal("empty image")
		}
		t.Logf("image b64 len: %d", len(b64))
	})

	t.Run("ImageGenerate_PixelArtIcon", func(t *testing.T) {
		t.Parallel()
		img := NewFalImageProvider(key, "fal-ai/flux/schnell")
		img.SetMeter(newCostTracker(t))
		b64, err := img.Generate(ctx, "pixel art sword icon, 16-bit retro game style", "", "512x512")
		if err != nil {
			t.Fatalf("image generate: %v", err)
		}
		if len(b64) == 0 {
			t.Fatal("empty image")
		}
		t.Logf("pixel art icon b64 len: %d", len(b64))
	})

	t.Run("ImageGenerate_SmallIcon", func(t *testing.T) {
		t.Parallel()
		img := NewFalImageProvider(key, "fal-ai/flux/schnell")
		img.SetMeter(newCostTracker(t))
		b64, err := img.Generate(ctx, "simple red heart icon, flat design, minimal", "", "")
		if err != nil {
			t.Fatalf("image generate: %v", err)
		}
		if len(b64) == 0 {
			t.Fatal("empty image")
		}
		t.Logf("small icon b64 len: %d", len(b64))
	})
}

// --- OpenRouter Image ----------------------------------------------------

func TestOpenRouterImage_Integration(t *testing.T) {
	key := os.Getenv("OPENROUTER_API_KEY")
	if key == "" {
		t.Skip("OPENROUTER_API_KEY not set")
	}
	t.Parallel()
	ctx := context.Background()

	t.Run("ImageGenerate", func(t *testing.T) {
		t.Parallel()
		img := NewOpenRouterImageProvider(key, "")
		img.SetMeter(newCostTracker(t))
		b64, err := img.Generate(ctx, "a solid blue square", "", "")
		if err != nil {
			t.Fatalf("image generate: %v", err)
		}
		if len(b64) == 0 {
			t.Fatal("empty image")
		}
		t.Logf("image b64 len: %d", len(b64))
	})

	t.Run("ImageGenerate_PixelArt", func(t *testing.T) {
		t.Parallel()
		img := NewOpenRouterImageProvider(key, "black-forest-labs/flux.2-klein-4b")
		img.SetMeter(newCostTracker(t))
		b64, err := img.Generate(ctx, "pixel art sword icon, 16-bit retro game style", "", "512x512")
		if err != nil {
			t.Fatalf("image generate: %v", err)
		}
		if len(b64) == 0 {
			t.Fatal("empty image")
		}
		t.Logf("pixel art b64 len: %d", len(b64))
	})
}

// --- Ollama --------------------------------------------------------------

type ollamaTestModel struct {
	name       string
	structured bool
	stream     bool
}

func TestOllama_Integration(t *testing.T) {
	baseURL := os.Getenv("OLLAMA_BASE_URL")
	if baseURL == "" {
		t.Skip("OLLAMA_BASE_URL not set")
	}
	t.Parallel()
	ctx := context.Background()
	models := []ollamaTestModel{
		{name: "qwen3.5:0.8b", structured: false, stream: true},
		{name: "gpt-oss:20b", structured: true, stream: true},
		{name: "gemma4:e4b", structured: false, stream: true},
	}

	for _, m := range models {
		m := m
		t.Run(m.name, func(t *testing.T) {
			t.Parallel()

			t.Run("Chat", func(t *testing.T) {
				t.Parallel()
				p := NewOllamaProvider(baseURL, m.name)
				p.SetMeter(newCostTracker(t))
				resp, err := p.Chat(ctx, []Message{{Role: RoleUser, Content: "say hi in one word"}}, nil)
				if err != nil {
					t.Fatalf("chat: %v", err)
				}
				if resp.Content == "" {
					t.Fatal("empty response")
				}
				t.Logf("response: %s", resp.Content)
			})

			if m.structured {
				t.Run("StructuredOutput", func(t *testing.T) {
					t.Parallel()
					p := NewOllamaProvider(baseURL, m.name)
					p.SetMeter(newCostTracker(t))
					var out greeting
					err := p.CreateStructuredOutput(ctx, "greet me briefly", "respond with a greeting", &out)
					if err != nil {
						t.Fatalf("structured output: %v", err)
					}
					if out.Message == "" {
						t.Fatal("empty message")
					}
					t.Logf("greeting: %s", out.Message)
				})
			}

			if m.stream {
				t.Run("Stream", func(t *testing.T) {
					t.Parallel()
					p := NewOllamaProvider(baseURL, m.name)
					p.SetMeter(newCostTracker(t))
					chunks, result := Stream(ctx, p, []Message{{Role: RoleUser, Content: "say hi in one word"}}, nil)
					var got strings.Builder
					for chunk, err := range chunks {
						if err != nil {
							t.Fatalf("stream chunk error: %v", err)
						}
						got.WriteString(chunk.Text)
					}
					if got.Len() == 0 {
						t.Fatal("no streamed text")
					}
					t.Logf("streamed: %s", got.String())
					resp, err := result.Response()
					if err != nil {
						t.Fatalf("stream response: %v", err)
					}
					if resp.Content != got.String() {
						t.Errorf("response %q != streamed %q", resp.Content, got.String())
					}
				})
			}
		})
	}
}

// --- fal audio ------------------------------------------------------------

func TestFalAudio_Integration(t *testing.T) {
	key := os.Getenv("FAL_API_KEY")
	if key == "" {
		t.Skip("FAL_API_KEY not set")
	}
	t.Parallel()
	ctx := context.Background()

	t.Run("TTSFX", func(t *testing.T) {
		t.Parallel()
		p := NewFalAudioProvider(key, "")
		p.SetMeter(newCostTracker(t))
		res, err := p.Generate(ctx, AudioRequest{
			Prompt:   "a short door bell chime",
			Duration: 3,
			Format:   "aac",
		})
		if err != nil {
			t.Fatalf("audio generate: %v", err)
		}
		if res.URL == "" || !strings.HasPrefix(res.URL, "http") {
			t.Fatalf("expected a hosted audio url, got %q", res.URL)
		}
		if res.CostUSD <= 0 {
			t.Fatalf("expected cost, got %+v", res)
		}
		t.Logf("audio: %s (%.1fs, $%.4f, %s)", res.URL, res.Duration, res.CostUSD, res.Elapsed)
	})

	t.Run("TTMusic", func(t *testing.T) {
		t.Parallel()
		p := NewFalAudioProvider(key, "sonilo/v1.1/text-to-music")
		p.SetMeter(newCostTracker(t))
		res, err := p.Generate(ctx, AudioRequest{
			Prompt:   "upbeat lo-fi hip hop beat with soft piano chords",
			Duration: 10,
		})
		if err != nil {
			t.Fatalf("music generate: %v", err)
		}
		if res.URL == "" || !strings.HasPrefix(res.URL, "http") {
			t.Fatalf("expected a hosted audio url, got %q", res.URL)
		}
		if res.CostUSD <= 0 {
			t.Fatalf("expected cost, got %+v", res)
		}
		t.Logf("music: %s (%.1fs, $%.4f, %s)", res.URL, res.Duration, res.CostUSD, res.Elapsed)
	})

	// ~$0.10 per run (one Lyria 3.5 song, ~50s).
	t.Run("Song", func(t *testing.T) {
		t.Parallel()
		p := NewFalMusicProvider(key, "")
		p.SetMeter(newCostTracker(t))
		res, err := p.Generate(ctx, MusicRequest{
			Prompt: "a short cheerful ukulele jingle with a warm male voice",
			Lyrics: "[Chorus]\nGood morning, sunny day",
		})
		if err != nil {
			t.Fatalf("song generate: %v", err)
		}
		if res.URL == "" || !strings.HasPrefix(res.URL, "http") {
			t.Fatalf("expected a hosted audio url, got %q", res.URL)
		}
		if res.CostUSD <= 0 {
			t.Fatalf("expected cost, got %+v", res)
		}
		t.Logf("song: %s (%d bytes, $%.2f, %s)\n%s", res.URL, res.FileSize, res.CostUSD, res.Elapsed, res.Lyrics)
	})
}

// --- fal video ------------------------------------------------------------

func TestFal_Integration(t *testing.T) {
	key := os.Getenv("FAL_API_KEY")
	if key == "" {
		t.Skip("FAL_API_KEY not set")
	}
	t.Parallel()
	ctx := context.Background()

	// ~$0.24 per run (6s @ 1080p on LTX-2.3 fast).
	t.Run("VideoGenerate", func(t *testing.T) {
		t.Parallel()
		p := newFalVideoProvider(key, "")
		p.SetMeter(newCostTracker(t))
		res, err := p.Generate(ctx, VideoRequest{
			Prompt:         "a solid blue square slowly rotating on a black background",
			Image:          testPNGBytes(t),
			ImageMediaType: "image/png",
			Duration:       6,
			Resolution:     "1080p",
			AspectRatio:    "16:9",
		})
		if err != nil {
			t.Fatalf("video generate: %v", err)
		}
		if res.URL == "" || !strings.HasPrefix(res.URL, "http") {
			t.Fatalf("expected a hosted video url, got %q", res.URL)
		}
		if res.Duration <= 0 || res.CostUSD <= 0 {
			t.Fatalf("expected duration + cost, got %+v", res)
		}
		t.Logf("video: %s (%dx%d, %.1fs, $%.3f, %s)", res.URL, res.Width, res.Height, res.Duration, res.CostUSD, res.Elapsed)
	})

	// ~$0.24 per run (6s @ 1080p on LTX-2.3 fast, text-only).
	t.Run("TextToVideo", func(t *testing.T) {
		t.Parallel()
		p := newFalVideoProvider(key, "fal-ai/ltx-2.3/text-to-video/fast")
		p.SetMeter(newCostTracker(t))
		res, err := p.Generate(ctx, VideoRequest{
			Prompt:      "a solid blue square slowly rotating on a black background",
			Duration:    6,
			Resolution:  "1080p",
			AspectRatio: "16:9",
		})
		if err != nil {
			t.Fatalf("text-to-video: %v", err)
		}
		if res.URL == "" || !strings.HasPrefix(res.URL, "http") {
			t.Fatalf("expected a hosted video url, got %q", res.URL)
		}
		if res.Duration <= 0 || res.CostUSD <= 0 {
			t.Fatalf("expected duration + cost, got %+v", res)
		}
		t.Logf("video: %s (%dx%d, %.1fs, $%.3f, %s)", res.URL, res.Width, res.Height, res.Duration, res.CostUSD, res.Elapsed)
	})

	// ~$0.40 per run (5s @ 768p on minimax h3-max).
	t.Run("VideoGenerate_MinimaxH3Max", func(t *testing.T) {
		t.Parallel()
		p := newFalVideoProvider(key, "minimax/h3-max/image-to-video")
		p.SetMeter(newCostTracker(t))
		res, err := p.Generate(ctx, VideoRequest{
			Prompt:         "a solid blue square slowly rotating on a black background",
			Image:          testPNGBytesSize(t, 512, 512),
			ImageMediaType: "image/png",
			Duration:       5,
			Resolution:     "768P",
		})
		if err != nil {
			t.Fatalf("video generate: %v", err)
		}
		if res.URL == "" || !strings.HasPrefix(res.URL, "http") {
			t.Fatalf("expected a hosted video url, got %q", res.URL)
		}
		if res.Duration <= 0 || res.CostUSD <= 0 {
			t.Fatalf("expected duration + cost, got %+v", res)
		}
		t.Logf("video: %s (%dx%d, %.1fs, $%.3f, %s)", res.URL, res.Width, res.Height, res.Duration, res.CostUSD, res.Elapsed)
	})
}

// --- gemini video -----------------------------------------------------------

func TestGeminiVideo_Integration(t *testing.T) {
	key := os.Getenv("GEMINI_API_KEY")
	if key == "" {
		t.Skip("GEMINI_API_KEY not set")
	}
	t.Parallel()
	ctx := context.Background()

	t.Run("VideoGenerate", func(t *testing.T) {
		t.Parallel()
		p := newGeminiVideoProvider(key, "")
		p.SetMeter(newCostTracker(t))
		res, err := p.Generate(ctx, VideoRequest{
			Prompt:      "a solid blue square slowly rotating on a black background",
			Image:       testPNGBytes(t),
			Duration:    5,
			Resolution:  "720p",
			AspectRatio: "16:9",
		})
		if err != nil {
			t.Fatalf("video generate: %v", err)
		}
		if res.URL == "" {
			t.Fatal("expected a video url")
		}
		if res.CostUSD <= 0 {
			t.Fatalf("expected cost, got %+v", res)
		}
		t.Logf("video: %s (%.1fs, $%.3f, %s)", res.URL, res.Duration, res.CostUSD, res.Elapsed)
	})

	t.Run("TextToVideo", func(t *testing.T) {
		t.Parallel()
		p := newGeminiVideoProvider(key, "")
		p.SetMeter(newCostTracker(t))
		res, err := p.Generate(ctx, VideoRequest{
			Prompt:      "a solid blue square slowly rotating on a black background",
			Duration:    5,
			Resolution:  "720p",
			AspectRatio: "16:9",
		})
		if err != nil {
			t.Fatalf("text-to-video: %v", err)
		}
		if res.URL == "" {
			t.Fatal("expected a video url")
		}
		if res.CostUSD <= 0 {
			t.Fatalf("expected cost, got %+v", res)
		}
		t.Logf("video: %s (%.1fs, $%.3f, %s)", res.URL, res.Duration, res.CostUSD, res.Elapsed)
	})
}

func TestVideoRouter_Integration(t *testing.T) {
	falKey := os.Getenv("FAL_API_KEY")
	geminiKey := os.Getenv("GEMINI_API_KEY")
	minimaxKey := os.Getenv("MINIMAX_API_KEY")
	if falKey == "" && geminiKey == "" && minimaxKey == "" {
		t.Skip("no video provider API keys set")
	}
	t.Parallel()
	ctx := context.Background()

	var providers []VideoRouterOption
	if falKey != "" {
		fal, err := NewVideoProvider("fal", falKey, "")
		if err != nil {
			t.Fatalf("fal provider: %v", err)
		}
		providers = append(providers, WithRoute(fal))
	}
	if geminiKey != "" {
		gemini, err := NewVideoProvider("gemini", geminiKey, "")
		if err != nil {
			t.Fatalf("gemini provider: %v", err)
		}
		providers = append(providers, WithRoute(gemini))
		veo, err := NewVideoProvider("veo", geminiKey, "")
		if err != nil {
			t.Fatalf("veo provider: %v", err)
		}
		providers = append(providers, WithRoute(veo))
	}
	if minimaxKey != "" {
		mm, err := NewVideoProvider("minimax", minimaxKey, "")
		if err != nil {
			t.Fatalf("minimax provider: %v", err)
		}
		providers = append(providers, WithRoute(mm))
	}

	t.Run("RouteByPrice", func(t *testing.T) {
		t.Parallel()
		opts := append(providers, RouteByPrice(1.0))
		router, err := NewVideoRouter(opts...)
		if err != nil {
			t.Fatal(err)
		}
		router.SetMeter(newCostTracker(t))

		res, err := router.Generate(ctx, VideoRequest{
			Prompt:     "a solid blue square slowly rotating on a black background",
			Duration:   5,
			Resolution: "720p",
		})
		if err != nil {
			t.Fatalf("route by price: %v", err)
		}
		if res.URL == "" {
			t.Fatal("expected a video url")
		}
		t.Logf("routed to %s: %s (%.1fs, $%.3f, %s)", res.Model, res.URL, res.Duration, res.CostUSD, res.Elapsed)
	})

	t.Run("RouteByAvailability", func(t *testing.T) {
		t.Parallel()
		opts := append(providers, RouteByAvailability(1.0))
		router, err := NewVideoRouter(opts...)
		if err != nil {
			t.Fatal(err)
		}
		router.SetMeter(newCostTracker(t))

		res, err := router.Generate(ctx, VideoRequest{
			Prompt:     "a solid blue square slowly rotating on a black background",
			Duration:   5,
			Resolution: "720p",
		})
		if err != nil {
			t.Fatalf("route by availability: %v", err)
		}
		if res.URL == "" {
			t.Fatal("expected a video url")
		}
		t.Logf("routed to %s: %s (%.1fs, $%.3f, %s)", res.Model, res.URL, res.Duration, res.CostUSD, res.Elapsed)
	})
}

func TestMinimaxVideo_Integration(t *testing.T) {
	key := os.Getenv("MINIMAX_API_KEY")
	if key == "" {
		t.Skip("MINIMAX_API_KEY not set")
	}
	t.Parallel()
	ctx := context.Background()

	t.Run("TextToVideo", func(t *testing.T) {
		t.Parallel()
		p := newMinimaxVideoProvider(key, "")
		p.SetMeter(newCostTracker(t))
		res, err := p.Generate(ctx, VideoRequest{
			Prompt:      "a solid blue square slowly rotating on a black background",
			Duration:    5,
			Resolution:  "768P",
			AspectRatio: "16:9",
		})
		if err != nil {
			t.Fatalf("text-to-video: %v", err)
		}
		if res.URL == "" {
			t.Fatal("expected a video url")
		}
		if res.CostUSD <= 0 {
			t.Fatalf("expected cost, got %+v", res)
		}
		t.Logf("video: %s (%.1fs, $%.3f, %s)", res.URL, res.Duration, res.CostUSD, res.Elapsed)
	})

	t.Run("ImageToVideo", func(t *testing.T) {
		t.Parallel()
		p := newMinimaxVideoProvider(key, "")
		p.SetMeter(newCostTracker(t))
		res, err := p.Generate(ctx, VideoRequest{
			Prompt:     "the blue square begins spinning faster",
			Image:      testPNGBytesSize(t, 256, 256), // MiniMax: each side in [256, 5760]
			Duration:   5,
			Resolution: "768P",
		})
		if err != nil {
			t.Fatalf("image-to-video: %v", err)
		}
		if res.URL == "" {
			t.Fatal("expected a video url")
		}
		t.Logf("video: %s (%.1fs, $%.3f, %s)", res.URL, res.Duration, res.CostUSD, res.Elapsed)
	})
}

func TestVeoVideo_Integration(t *testing.T) {
	key := os.Getenv("GEMINI_API_KEY")
	if key == "" {
		t.Skip("GEMINI_API_KEY not set")
	}
	t.Parallel()
	ctx := context.Background()

	t.Run("TextToVideo", func(t *testing.T) {
		t.Parallel()
		p := newVeoVideoProvider(key, "veo-3.1-fast-generate-preview")
		p.SetMeter(newCostTracker(t))
		res, err := p.Generate(ctx, VideoRequest{
			Prompt:      "a solid blue square slowly rotating on a black background",
			Duration:    4,
			Resolution:  "720p",
			AspectRatio: "16:9",
		})
		if err != nil {
			t.Fatalf("text-to-video: %v", err)
		}
		if res.URL == "" {
			t.Fatal("expected a video url")
		}
		if res.CostUSD <= 0 {
			t.Fatalf("expected cost, got %+v", res)
		}
		t.Logf("video: %s (%.1fs, $%.3f, %s)", res.URL, res.Duration, res.CostUSD, res.Elapsed)
	})

	// Veo I2V requires an image URL (no inline bytes) — skip in automated tests.
}

// --- Typesafe ---------------------------------------------------------------

func TestTypesafe_Integration(t *testing.T) {
	key := os.Getenv("TYPESAFE_API_KEY")
	if key == "" {
		t.Skip("TYPESAFE_API_KEY not set")
	}
	t.Parallel()
	ctx := context.Background()

	t.Run("Noul", func(t *testing.T) {
		t.Parallel()
		p := NewTypesafeDecisionsProvider(key)
		p.SetMeter(newCostTracker(t))
		result, err := p.Judge(ctx, &DecisionsRequest{
			State: "Help! My payouts have been failing for 3 days and I'm losing money!",
			Questions: map[string]DecisionsQuestion{
				"is_urgent": Noul("Does this message convey urgency?"),
			},
		})
		if err != nil {
			t.Fatalf("judge: %v", err)
		}
		a := result.Answers["is_urgent"]
		if a.Type != QuestionNoul {
			t.Fatalf("type: want noul, got %s", a.Type)
		}
		if a.Noul < 0.5 {
			t.Errorf("expected high urgency, got %.2f", a.Noul)
		}
		t.Logf("is_urgent: %.2f", a.Noul)
	})

	t.Run("Choice", func(t *testing.T) {
		t.Parallel()
		p := NewTypesafeDecisionsProvider(key)
		p.SetMeter(newCostTracker(t))
		billing := "related to billing or payments"
		technical := "related to technical issues or bugs"
		result, err := p.Judge(ctx, &DecisionsRequest{
			State: "I can't log in to my account, the password reset email never arrives.",
			Questions: map[string]DecisionsQuestion{
				"category": Choice("What support category does this belong to?", map[string]*string{
					"billing":   &billing,
					"technical": &technical,
					"sales":     nil,
				}),
			},
		})
		if err != nil {
			t.Fatalf("judge: %v", err)
		}
		a := result.Answers["category"]
		if a.Type != QuestionChoice {
			t.Fatalf("type: want choice, got %s", a.Type)
		}
		if a.Choice == "" {
			t.Fatal("empty choice")
		}
		if len(a.Probabilities) == 0 {
			t.Fatal("no probabilities")
		}
		t.Logf("category: %s (confidence=%.2f, probs=%v)", a.Choice, a.Confidence, a.Probabilities)
	})

	t.Run("Score", func(t *testing.T) {
		t.Parallel()
		p := NewTypesafeDecisionsProvider(key)
		p.SetMeter(newCostTracker(t))
		result, err := p.Judge(ctx, &DecisionsRequest{
			State: "This is absolutely unacceptable! I've been waiting for WEEKS!",
			Questions: map[string]DecisionsQuestion{
				"anger": Score("How angry is the user?", []string{"Calm", "Mildly annoyed", "Frustrated", "Very angry"}),
			},
		})
		if err != nil {
			t.Fatalf("judge: %v", err)
		}
		a := result.Answers["anger"]
		if a.Type != QuestionScore {
			t.Fatalf("type: want score, got %s", a.Type)
		}
		if len(a.Legend) == 0 {
			t.Fatal("no legend")
		}
		if len(a.Probabilities) == 0 {
			t.Fatal("no probabilities")
		}
		t.Logf("anger: %.2f (confidence=%.2f, legend=%v)", a.Score, a.Confidence, a.Legend)
	})

	t.Run("MultiQuestion", func(t *testing.T) {
		t.Parallel()
		p := NewTypesafeDecisionsProvider(key)
		p.SetMeter(newCostTracker(t))
		result, err := p.Judge(ctx, &DecisionsRequest{
			State: "Your product is great but the docs could use some work.",
			Questions: map[string]DecisionsQuestion{
				"positive":  Noul("Is the overall sentiment positive?"),
				"sentiment": Score("Rate the sentiment", []string{"Negative", "Neutral", "Positive"}),
			},
		})
		if err != nil {
			t.Fatalf("judge: %v", err)
		}
		if len(result.Answers) != 2 {
			t.Fatalf("want 2 answers, got %d", len(result.Answers))
		}
		if result.Usage.InputTokens == 0 {
			t.Error("expected non-zero input tokens")
		}
		t.Logf("positive=%.2f sentiment=%.2f (in=%d out=%d)",
			result.Answers["positive"].Noul, result.Answers["sentiment"].Score,
			result.Usage.InputTokens, result.Usage.OutputTokens)
	})
}

// --- Gemini Decisions -------------------------------------------------------

func TestGeminiDecisions_Integration(t *testing.T) {
	key := os.Getenv("GEMINI_API_KEY")
	if key == "" {
		t.Skip("GEMINI_API_KEY not set")
	}
	t.Parallel()
	ctx := context.Background()

	t.Run("Noul", func(t *testing.T) {
		t.Parallel()
		p := NewGeminiDecisionsProvider(key)
		p.SetMeter(newCostTracker(t))
		result, err := p.Judge(ctx, &DecisionsRequest{
			State: "Help! My payouts have been failing for 3 days and I'm losing money!",
			Questions: map[string]DecisionsQuestion{
				"is_urgent": Noul("Does this message convey urgency?"),
			},
		})
		if err != nil {
			t.Fatalf("judge: %v", err)
		}
		a := result.Answers["is_urgent"]
		if a.Type != QuestionNoul {
			t.Fatalf("type: want noul, got %s", a.Type)
		}
		if a.Noul < 0.5 {
			t.Errorf("expected high urgency, got %.2f", a.Noul)
		}
		t.Logf("is_urgent: %.2f", a.Noul)
	})

	t.Run("Choice", func(t *testing.T) {
		t.Parallel()
		p := NewGeminiDecisionsProvider(key)
		p.SetMeter(newCostTracker(t))
		billing := "related to billing or payments"
		technical := "related to technical issues or bugs"
		result, err := p.Judge(ctx, &DecisionsRequest{
			State: "I can't log in to my account, the password reset email never arrives.",
			Questions: map[string]DecisionsQuestion{
				"category": Choice("What support category does this belong to?", map[string]*string{
					"billing":   &billing,
					"technical": &technical,
					"sales":     nil,
				}),
			},
		})
		if err != nil {
			t.Fatalf("judge: %v", err)
		}
		a := result.Answers["category"]
		if a.Type != QuestionChoice {
			t.Fatalf("type: want choice, got %s", a.Type)
		}
		if a.Choice == "" {
			t.Fatal("empty choice")
		}
		if len(a.Probabilities) == 0 {
			t.Fatal("no probabilities")
		}
		t.Logf("category: %s (confidence=%.2f, probs=%v)", a.Choice, a.Confidence, a.Probabilities)
	})

	t.Run("Score", func(t *testing.T) {
		t.Parallel()
		p := NewGeminiDecisionsProvider(key)
		p.SetMeter(newCostTracker(t))
		result, err := p.Judge(ctx, &DecisionsRequest{
			State: "This is absolutely unacceptable! I've been waiting for WEEKS!",
			Questions: map[string]DecisionsQuestion{
				"anger": Score("How angry is the user?", []string{"Calm", "Mildly annoyed", "Frustrated", "Very angry"}),
			},
		})
		if err != nil {
			t.Fatalf("judge: %v", err)
		}
		a := result.Answers["anger"]
		if a.Type != QuestionScore {
			t.Fatalf("type: want score, got %s", a.Type)
		}
		if len(a.Legend) == 0 {
			t.Fatal("no legend")
		}
		if len(a.Probabilities) == 0 {
			t.Fatal("no probabilities")
		}
		t.Logf("anger: %.2f (confidence=%.2f, legend=%v)", a.Score, a.Confidence, a.Legend)
	})

	t.Run("MultiQuestion", func(t *testing.T) {
		t.Parallel()
		p := NewGeminiDecisionsProvider(key)
		p.SetMeter(newCostTracker(t))
		result, err := p.Judge(ctx, &DecisionsRequest{
			State: "Your product is great but the docs could use some work.",
			Questions: map[string]DecisionsQuestion{
				"positive":  Noul("Is the overall sentiment positive?"),
				"sentiment": Score("Rate the sentiment", []string{"Negative", "Neutral", "Positive"}),
			},
		})
		if err != nil {
			t.Fatalf("judge: %v", err)
		}
		if len(result.Answers) != 2 {
			t.Fatalf("want 2 answers, got %d", len(result.Answers))
		}
		if result.Usage.InputTokens == 0 {
			t.Error("expected non-zero input tokens")
		}
		t.Logf("positive=%.2f sentiment=%.2f (in=%d out=%d)",
			result.Answers["positive"].Noul, result.Answers["sentiment"].Score,
			result.Usage.InputTokens, result.Usage.OutputTokens)
	})
}

// TestFalModel3D_Integration exercises the available image-to-3D endpoints.
func TestFalModel3D_Integration(t *testing.T) {
	key := os.Getenv("FAL_API_KEY")
	if key == "" {
		t.Skip("FAL_API_KEY not set")
	}
	for _, tc := range []struct{ name, model string }{
		{"Trellis", "fal-ai/trellis"}, {"Trellis2", "fal-ai/trellis-2"},
	} {
		t.Run(tc.name, func(t *testing.T) {
			t.Run("Model3DGenerate", func(t *testing.T) {
				ctx, cancel := context.WithTimeout(context.Background(), 10*time.Minute)
				defer cancel()
				p := NewFalModel3DProvider(key, tc.model)
				p.SetMeter(newCostTracker(t))
				// A simple shaded sphere on a transparent background, generated locally.
				img := image.NewNRGBA(image.Rect(0, 0, 512, 512))
				for y := 0; y < 512; y++ {
					for x := 0; x < 512; x++ {
						dx, dy := x-256, y-256
						if dx*dx+dy*dy < 180*180 {
							shade := uint8(80 + (512-x-y)/8)
							img.SetNRGBA(x, y, color.NRGBA{shade, shade, 220, 255})
						}
					}
				}
				var buf bytes.Buffer
				if err := png.Encode(&buf, img); err != nil {
					t.Fatal(err)
				}
				res, err := p.Generate(ctx, Model3DRequest{Image: buf.Bytes(), ImageMediaType: "image/png", Resolution: "512p"})
				if err != nil {
					t.Fatal(err)
				}
				if !strings.HasPrefix(res.URL, "https://") || res.Format != "glb" || res.CostUSD <= 0 {
					t.Fatalf("invalid mesh result: %+v", res)
				}
				t.Logf("mesh: %s ($%.3f, %s)", res.URL, res.CostUSD, res.Elapsed)
			})
		})
	}
}
