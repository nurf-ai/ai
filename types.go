// Package ai is the consumer-facing LLM contract — provider-agnostic types
// (Tool/Message/Response/ToolCall/Part) plus the LLMProvider interface
// in ai_contract.go. Concrete implementations (Anthropic/OpenAI/Ollama/
// HuggingFace) live in sibling files; they satisfy LLMProvider structurally.
package ai

import (
	"encoding/base64"
	"encoding/json"
	"fmt"
	"strings"
)

// Role constants used in Message.Role.
const (
	RoleSystem    = "system"
	RoleUser      = "user"
	RoleAssistant = "assistant"
	RoleTool      = "tool"
)

// Tool defines a provider-agnostic tool the model can call.
type Tool struct {
	Name        string         `json:"name"`
	Description string         `json:"description"`
	Parameters  map[string]any `json:"parameters"` // JSON Schema object
}

// ToolCall represents the model requesting a tool invocation.
type ToolCall struct {
	ID        string          `json:"id"`
	Name      string          `json:"name"`
	Arguments json.RawMessage `json:"arguments"`
	// ThoughtSignature is opaque reasoning state the provider sent with the
	// call (Gemini 3's thought signature). Keep it when the call goes back in
	// the history: Gemini refuses a function call that comes back without it.
	ThoughtSignature []byte `json:"thought_signature,omitempty"`
}

// Part is a single element of a multimodal message. Sealed — only TextPart,
// ImagePart and FilePart satisfy this interface.
type Part interface {
	partKind() string
}

// TextPart carries inline text.
type TextPart struct {
	Text string
}

func (TextPart) partKind() string { return "text" }

// ImagePart carries base64-encoded image data.
type ImagePart struct {
	MediaType string // e.g. "image/png"
	Data      string // base64-encoded
}

func (ImagePart) partKind() string { return "image" }

// FilePart carries a document, audio clip or video as raw bytes. Which media
// types a model takes natively differs per provider: ask AcceptsFile before
// sending. A provider that cannot take the part returns ErrFileUnsupported.
type FilePart struct {
	MediaType string // e.g. "application/pdf", "audio/wav", "video/mp4"
	Data      []byte // raw bytes (base64 on the JSON wire)
	Name      string // optional file name, e.g. "report.pdf"
}

func (FilePart) partKind() string { return "file" }

// partWire is the JSON shape for []Part on the wire (backwards-compat with
// the old ContentPart struct).
type partWire struct {
	Type      string `json:"type"`
	Text      string `json:"text,omitempty"`
	MediaType string `json:"media_type,omitempty"`
	Data      string `json:"data,omitempty"`
	Name      string `json:"name,omitempty"`
}

// CacheControl tells a provider to mark this message (or its last
// content block) as a cache breakpoint. Only Anthropic acts on it
// today — other providers ignore it silently.
type CacheControl struct {
	Type string `json:"type"` // "ephemeral"
}

// Message is a provider-agnostic chat message.
type Message struct {
	Role         string        `json:"role"`
	Content      string        `json:"content,omitempty"`
	Parts        []Part        `json:"-"`
	ToolCalls    []ToolCall    `json:"tool_calls,omitempty"`
	ToolCallID   string        `json:"tool_call_id,omitempty"`
	CacheControl *CacheControl `json:"cache_control,omitempty"`
}

// messageWire mirrors Message for JSON but uses partWire for Parts.
type messageWire struct {
	Role         string        `json:"role"`
	Content      string        `json:"content,omitempty"`
	Parts        []partWire    `json:"parts,omitempty"`
	ToolCalls    []ToolCall    `json:"tool_calls,omitempty"`
	ToolCallID   string        `json:"tool_call_id,omitempty"`
	CacheControl *CacheControl `json:"cache_control,omitempty"`
}

func (m Message) MarshalJSON() ([]byte, error) {
	w := messageWire{
		Role:         m.Role,
		Content:      m.Content,
		ToolCalls:    m.ToolCalls,
		ToolCallID:   m.ToolCallID,
		CacheControl: m.CacheControl,
	}
	for _, p := range m.Parts {
		switch v := p.(type) {
		case TextPart:
			w.Parts = append(w.Parts, partWire{Type: "text", Text: v.Text})
		case ImagePart:
			w.Parts = append(w.Parts, partWire{Type: "image", MediaType: v.MediaType, Data: v.Data})
		case FilePart:
			w.Parts = append(w.Parts, partWire{Type: "file", MediaType: v.MediaType, Data: base64.StdEncoding.EncodeToString(v.Data), Name: v.Name})
		}
	}
	return json.Marshal(w)
}

func (m *Message) UnmarshalJSON(data []byte) error {
	var w messageWire
	if err := json.Unmarshal(data, &w); err != nil {
		return err
	}
	m.Role = w.Role
	m.Content = w.Content
	m.ToolCalls = w.ToolCalls
	m.ToolCallID = w.ToolCallID
	m.CacheControl = w.CacheControl
	m.Parts = nil
	for _, pw := range w.Parts {
		switch pw.Type {
		case "image":
			m.Parts = append(m.Parts, ImagePart{MediaType: pw.MediaType, Data: pw.Data})
		case "file":
			data, err := base64.StdEncoding.DecodeString(pw.Data)
			if err != nil {
				return fmt.Errorf("ai: file part data is not base64: %w", err)
			}
			m.Parts = append(m.Parts, FilePart{MediaType: pw.MediaType, Data: data, Name: pw.Name})
		default:
			m.Parts = append(m.Parts, TextPart{Text: pw.Text})
		}
	}
	return nil
}

// StopMaxTokens is Response.StopReason, from every provider, when the reply
// hit the output cap (WithMaxTokens) and was cut off.
const StopMaxTokens = "max_tokens"

// StopContextWindow is Response.StopReason when the conversation filled the
// model's context window mid-reply and the provider cut the reply off there
// (Anthropic's model_context_window_exceeded). Like StopMaxTokens, the reply
// is incomplete: Truncated reports it and the call it stopped in is Cut.
const StopContextWindow = "model_context_window_exceeded"

// cutOffStop reports whether a stop reason means the reply was cut off
// before it was complete (the output cap or the context window).
func cutOffStop(stop string) bool { return stop == StopMaxTokens || stop == StopContextWindow }

// Response is the provider-agnostic result of a Chat call.
type Response struct {
	Content   string     `json:"content,omitempty"`
	ToolCalls []ToolCall `json:"tool_calls,omitempty"`
	// StopReason is why the model stopped, as the provider names it
	// ("end_turn", "stop", "tool_calls", …), except a reply the output cap
	// cut off, which is StopMaxTokens everywhere, and one the context window
	// cut off, StopContextWindow. Empty when the provider gives none.
	StopReason string `json:"stop_reason,omitempty"`
	// Cut is the tool call a cut-off (Truncated) stopped mid-write: its Arguments
	// are incomplete. It is not in ToolCalls and must never run; it tells the
	// caller what the model was writing when it ran out of room.
	Cut *ToolCall `json:"cut,omitempty"`
}

// Truncated reports whether the reply was cut off before it was complete:
// by the output cap (StopMaxTokens) or the context window
// (StopContextWindow). Check StopReason to tell the two apart.
func (r *Response) Truncated() bool { return r != nil && cutOffStop(r.StopReason) }

// cutLastToolCall moves the last tool call to Cut when the reply was cut off
// and that call was still being written (the provider stopped inside it).
func (r *Response) cutLastToolCall() {
	if !r.Truncated() || len(r.ToolCalls) == 0 {
		return
	}
	last := r.ToolCalls[len(r.ToolCalls)-1]
	r.Cut = &last
	r.ToolCalls = r.ToolCalls[:len(r.ToolCalls)-1]
	if len(r.ToolCalls) == 0 {
		r.ToolCalls = nil
	}
}

// openAIStopReason maps an OpenAI-compatible finish_reason ("length" when the
// cap cut the reply off) onto StopReason.
func openAIStopReason(finish string) string {
	if finish == "length" {
		return StopMaxTokens
	}
	return finish
}

// extractJSONObject tries to pull a JSON object from text that may be
// wrapped in markdown fences or preceded by prose.
func extractJSONObject(s string) ([]byte, bool) {
	s = strings.TrimSpace(s)
	if json.Valid([]byte(s)) && strings.HasPrefix(s, "{") {
		return []byte(s), true
	}
	// Strip markdown fences.
	if strings.HasPrefix(s, "```") {
		lines := strings.SplitN(s, "\n", 2)
		if len(lines) == 2 {
			s = lines[1]
		}
		if idx := strings.LastIndex(s, "```"); idx >= 0 {
			s = s[:idx]
		}
		s = strings.TrimSpace(s)
		if json.Valid([]byte(s)) && strings.HasPrefix(s, "{") {
			return []byte(s), true
		}
	}
	// Last resort: first '{' to last '}'.
	start := strings.Index(s, "{")
	end := strings.LastIndex(s, "}")
	if start >= 0 && end > start {
		candidate := s[start : end+1]
		if json.Valid([]byte(candidate)) {
			return []byte(candidate), true
		}
	}
	return nil, false
}

// stripThinkTags removes <think>…</think> blocks emitted by thinking models.
func stripThinkTags(s string) string {
	for {
		start := strings.Index(s, "<think>")
		if start < 0 {
			break
		}
		end := strings.Index(s, "</think>")
		if end < 0 {
			s = s[:start]
			break
		}
		s = s[:start] + s[end+len("</think>"):]
	}
	return strings.TrimSpace(s)
}

func truncate(s string, n int) string {
	if len(s) <= n {
		return s
	}
	return s[:n] + "..."
}
