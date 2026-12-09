package ai

import (
	"context"
	"fmt"
	"strings"
	"testing"

	"go.uber.org/zap"
	"go.uber.org/zap/zaptest/observer"
)

func TestNewLLMProvider_AllNames(t *testing.T) {
	want := map[string]string{
		"anthropic":   "*ai.AnthropicProvider",
		"openai":      "*ai.OpenAIProvider",
		"gemini":      "*ai.GeminiProvider",
		"ollama":      "*ai.OllamaProvider",
		"huggingface": "*ai.HuggingFaceProvider",
		"openrouter":  "*ai.OpenRouterProvider",
	}
	if len(want) != len(llmProviderNames) {
		t.Fatalf("llmProviderNames = %v, test covers %d", llmProviderNames, len(want))
	}
	for _, name := range llmProviderNames {
		p := NewLLMProvider(name, "fake-key", "fake-model")
		if p == nil {
			t.Errorf("NewLLMProvider(%q) returned nil", name)
			continue
		}
		if got := fmt.Sprintf("%T", p); got != want[name] {
			t.Errorf("NewLLMProvider(%q) = %s, want %s", name, got, want[name])
		}
	}
}

// An unknown name must not fall back to another vendor (which would receive
// the key): it returns nil and logs an error naming it and the valid names.
func TestNewLLMProvider_UnknownName(t *testing.T) {
	core, logs := observer.New(zap.ErrorLevel)
	prev := logger
	SetLogger(zap.New(core))
	t.Cleanup(func() { logger = prev })

	for _, name := range []string{"mistral", "", "Anthropic"} {
		if p := NewLLMProvider(name, "fake-key", "fake-model"); p != nil {
			t.Errorf("NewLLMProvider(%q) = %T, want nil", name, p)
		}
	}
	entries := logs.All()
	if len(entries) != 3 {
		t.Fatalf("want 3 error logs, got %d", len(entries))
	}
	msg := entries[0].ContextMap()["error"].(string)
	for _, s := range append([]string{`"mistral"`}, llmProviderNames...) {
		if !strings.Contains(msg, s) {
			t.Errorf("error %q does not mention %s", msg, s)
		}
	}
}

func TestNewLLMProvider_WithOptions(t *testing.T) {
	var hooked bool
	hook := func(_ UsageEvent) { hooked = true }
	p := NewLLMProvider("openai", "fake-key", "gpt-4o", WithMeterOption(hook))
	if p == nil {
		t.Fatal("nil provider")
	}
	if m, ok := p.(interface{ SetMeter(MeterHook) }); ok {
		_ = m
	}
	_ = hooked
}

func TestNewImageProvider_OpenAI(t *testing.T) {
	p, err := NewImageProvider(context.Background(), "openai", "fake-key", "")
	if err != nil {
		t.Fatalf("unexpected error: %v", err)
	}
	if p == nil {
		t.Fatal("nil provider")
	}
}

func TestNewImageProvider_UnsupportedProvider(t *testing.T) {
	_, err := NewImageProvider(context.Background(), "nope", "k", "m")
	if err == nil {
		t.Fatal("expected error for unsupported provider")
	}
}

func TestNewSTTProvider_OpenAI(t *testing.T) {
	p := NewSTTProvider("openai", "fake-key", "")
	if p == nil {
		t.Fatal("nil provider")
	}
}

func TestNewSTTProvider_Unsupported(t *testing.T) {
	p := NewSTTProvider("nope", "k", "m")
	if p != nil {
		t.Errorf("expected nil for unsupported provider, got %v", p)
	}
}

func TestNewTTSProvider_OpenAI(t *testing.T) {
	p := NewTTSProvider("openai", "fake-key", "")
	if p == nil {
		t.Fatal("expected non-nil TTS provider")
	}
	if _, ok := p.(*OpenAITTSProvider); !ok {
		t.Errorf("expected *OpenAITTSProvider, got %T", p)
	}
	if got := p.(*OpenAITTSProvider).model; got != "gpt-4o-mini-tts" {
		t.Errorf("default model = %q, want gpt-4o-mini-tts", got)
	}
}

func TestNewTTSProvider_Unsupported(t *testing.T) {
	p := NewTTSProvider("nope", "k", "m")
	if p != nil {
		t.Errorf("expected nil for unsupported provider, got %v", p)
	}
}

func TestTTSMimeType(t *testing.T) {
	cases := map[string]string{"": "audio/mpeg", "mp3": "audio/mpeg", "wav": "audio/wav", "opus": "audio/ogg", "bogus": "application/octet-stream"}
	for format, want := range cases {
		if got := TTSMimeType(format); got != want {
			t.Errorf("TTSMimeType(%q) = %q, want %q", format, got, want)
		}
	}
}

func TestNewEmbedder_OpenAI(t *testing.T) {
	e := NewEmbedder("openai", "fake-key")
	if e == nil {
		t.Fatal("nil embedder")
	}
}

func TestNewEmbedder_Unsupported(t *testing.T) {
	e := NewEmbedder("nope", "k")
	if e != nil {
		t.Errorf("expected nil for unsupported provider, got %v", e)
	}
}

func TestNewSpeechProviders_ElevenLabs(t *testing.T) {
	if _, ok := NewSTTProvider("elevenlabs", "k", "").(*ElevenLabsSTTProvider); !ok {
		t.Error("NewSTTProvider(elevenlabs) is not ElevenLabsSTTProvider")
	}
	if _, ok := NewTTSProvider("elevenlabs", "k", "").(*ElevenLabsTTSProvider); !ok {
		t.Error("NewTTSProvider(elevenlabs) is not ElevenLabsTTSProvider")
	}
}
