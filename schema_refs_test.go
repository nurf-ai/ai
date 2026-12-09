package ai

import (
	"context"
	"encoding/json"
	"strings"
	"testing"
)

func mustSchema(t *testing.T, s string) map[string]any {
	t.Helper()
	var m map[string]any
	if err := json.Unmarshal([]byte(s), &m); err != nil {
		t.Fatal(err)
	}
	return m
}

func TestResolveSchemaRefs_SelfCycle(t *testing.T) {
	raw := mustSchema(t, `{"$ref":"#/$defs/Node","$defs":{"Node":{"type":"object","properties":{"child":{"$ref":"#/$defs/Node"}}}}}`)
	_, err := resolveSchemaRefs(raw)
	if err == nil || !strings.Contains(err.Error(), "Node -> Node") {
		t.Fatalf("want cycle error naming Node -> Node, got %v", err)
	}
}

func TestResolveSchemaRefs_MutualCycle(t *testing.T) {
	raw := mustSchema(t, `{"type":"object","properties":{"a":{"$ref":"#/$defs/A"}},"$defs":{
		"A":{"type":"object","properties":{"b":{"$ref":"#/$defs/B"}}},
		"B":{"type":"object","properties":{"items":{"type":"array","items":{"$ref":"#/$defs/A"}}}}}}`)
	_, err := resolveSchemaRefs(raw)
	if err == nil || !strings.Contains(err.Error(), "A -> B -> A") {
		t.Fatalf("want cycle error naming A -> B -> A, got %v", err)
	}
}

func TestResolveSchemaRefs_DiamondResolves(t *testing.T) {
	raw := mustSchema(t, `{"type":"object","properties":{
		"home":{"$ref":"#/$defs/Addr"},
		"work":{"$ref":"#/$defs/Addr"},
		"past":{"type":"array","items":{"$ref":"#/$defs/Addr"}}},
		"$defs":{"Addr":{"type":"object","properties":{"city":{"type":"string"}}}}}`)
	got, err := resolveSchemaRefs(raw)
	if err != nil {
		t.Fatal(err)
	}
	b, _ := json.Marshal(got)
	if strings.Contains(string(b), "$ref") || strings.Contains(string(b), "$defs") {
		t.Fatalf("refs left in %s", b)
	}
	props := got["properties"].(map[string]any)
	for _, k := range []string{"home", "work"} {
		city := props[k].(map[string]any)["properties"].(map[string]any)["city"]
		if city.(map[string]any)["type"] != "string" {
			t.Fatalf("%s not inlined: %s", k, b)
		}
	}
}

func TestResolveSchemaRefs_NonObjectRoot(t *testing.T) {
	raw := mustSchema(t, `{"$ref":"#/$defs/X","$defs":{"X":true}}`)
	if _, err := resolveSchemaRefs(raw); err == nil {
		t.Fatal("want error for non-object root")
	}
}

type recursiveTree struct {
	Name     string          `json:"name"`
	Children []recursiveTree `json:"children"`
}

type addrPair struct {
	Home struct {
		City string `json:"city"`
	} `json:"home"`
}

// A recursive Go type used as structured output must fail with an error, not
// overflow the stack.
func TestSchemaFromStruct_RecursiveTypeErrors(t *testing.T) {
	if _, err := schemaFromStruct(&recursiveTree{}); err == nil || !strings.Contains(err.Error(), "cycle") {
		t.Fatalf("want cycle error, got %v", err)
	}
	if _, err := structToGeminiSchema(&recursiveTree{}); err == nil {
		t.Fatal("want error from structToGeminiSchema")
	}
	if _, err := schemaFromStruct(&addrPair{}); err != nil {
		t.Fatalf("non-recursive type: %v", err)
	}
}

// Both Anthropic structured paths report a recursive type as an error before
// any request is sent.
func TestAnthropicStructured_RecursiveTypeErrors(t *testing.T) {
	srv, req := structuredServer(t, `[]`)
	p := structuredProvider(srv, "claude-haiku-4-5")
	var out recursiveTree
	if err := p.CreateStructuredOutput(context.Background(), "u", "s", &out); err == nil || !strings.Contains(err.Error(), "cycle") {
		t.Fatalf("CreateStructuredOutput: want cycle error, got %v", err)
	}
	if err := p.CreateStructuredOutputBreakpointed(context.Background(), "s", "mid", "u", &out); err == nil || !strings.Contains(err.Error(), "cycle") {
		t.Fatalf("CreateStructuredOutputBreakpointed: want cycle error, got %v", err)
	}
	if *req != nil {
		t.Fatalf("no request should be sent, got %v", *req)
	}
}
