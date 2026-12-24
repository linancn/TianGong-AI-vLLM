package main

import (
	"bytes"
	"fmt"
	"github.com/gpustack/gpustack-higress-plugins/extensions/gpustack-lb/wire"
	"strings"
	"testing"
	"time"
)

func TestProtocol(t *testing.T) {
	for path, want := range map[string]string{
		"/v1/chat/completions": "chat", "/model/proxy/19/v1/responses?stream=true": "responses",
		"/v1/messages": "messages", "/v1/messages/count_tokens": "", "/v1/embeddings": "",
	} {
		if protocol(path) != want {
			t.Error(path)
		}
	}
}

func TestHistory(t *testing.T) {
	text := strings.Repeat("文", 800)
	key := []byte("test only")
	for _, test := range []struct{ api, field, tool string }{
		{"chat", "messages", `{"role":"assistant","content":null,"tool_calls":[{"id":"1"}]},{"role":"tool","content":"result"}`},
		{"responses", "input", `{"type":"function_call","call_id":"1"},{"type":"function_call_output","output":"result"}`},
		{"messages", "messages", `{"role":"assistant","content":"reply"},{"role":"user","content":"next"}`},
	} {
		t.Run(test.api, func(t *testing.T) {
			first := fmt.Sprintf(`{"%s":[{"role":"system","content":"shared"},{"role":"user","content":[{"type":"text","text":"%s"}]}]}`, test.field, text)
			next := strings.TrimSuffix(first, "]}") + "," + test.tool + `],"stream":true}`
			f := func(s string) []digest { return prefixes(key, digest{}, test.api, []byte(s)) }
			a, b := f(first), f(next)
			if len(a) != 1 || len(b) != 2 || a[0] != b[0] || b[0] == b[1] {
				t.Fatal("history extension")
			}
			for _, diff := range []string{
				strings.Replace(first, text, text+"x", 1),
				strings.Replace(first, "shared", "different", 1),
				strings.Replace(first, "{", `{"tools":[{}],`, 1),
				strings.Replace(first, "{", `{"chat_template_kwargs":{"thinking":true},`, 1),
			} {
				if a[0] == f(diff)[0] {
					t.Error("prompt-affecting change matched")
				}
			}
			if a[0] == prefixes(key, digest{1}, test.api, []byte(first))[0] {
				t.Error("cross-scope match")
			}
			if a[0] == prefixes([]byte("rotated"), digest{}, test.api, []byte(first))[0] {
				t.Error("key rotation")
			}
			if len(f(strings.Replace(next, `"text","text"`, `"image_url","text"`, 1))) > 0 {
				t.Error("media")
			}
		})
	}
}

func TestAbstain(t *testing.T) {
	for _, body := range []string{
		`{"messages":[{"role":"system","content":"` + strings.Repeat("s", 4000) + `"},{"role":"user","content":"short"}]}`,
		`{"messages":[{"role":"user","content":"` + strings.Repeat("s", maxBody) + `"}]}`,
		`{"previous_response_id":"x","input":[]}`, `{"messages":[null]}`, `{bad`,
	} {
		if len(prefixes(nil, digest{}, "chat", []byte(body))) != 0 {
			t.Fatal("unexpected match")
		}
	}
}

func candidates(load ...int64) []wire.Candidate {
	var set []wire.Candidate
	for i, n := range load {
		set = append(set, wire.Candidate{Cluster: fmt.Sprint("c", i), TargetID: fmt.Sprint(i), Kind: wire.KindInstance, Inflight: n})
	}
	return set
}
func TestPolicy(t *testing.T) {
	now := time.Unix(100, 0)
	for _, test := range []struct {
		name  string
		loads []int64
		want  string
	}{
		{"warm", []int64{9, 8, 8, 8, 8}, "match"},
		{"gap", []int64{11, 8, 8, 8, 8}, "spill"},
		{"ceiling", []int64{14, 13, 13, 13, 13}, "spill"},
		{"max_running", []int64{5, 5}, "spill"},
		{"probation", []int64{1, 2}, "spill"},
		{"penalty", []int64{1, 2}, "spill"},
		{"load_wins", []int64{2, 0}, "spill"},
		{"replaced", []int64{1, 2}, "cold"},
		{"weighted", []int64{1, 2}, "skip"},
		{"shared", []int64{1, 2, 3}, "shared"},
		{"all_full", []int64{5, 5}, "spill"},
	} {
		t.Run(test.name, func(t *testing.T) {
			set := candidates(test.loads...)
			c := cache{capacity: 10}
			c.learn(digest{1}, set[0].Key(), now)
			switch test.name {
			case "max_running":
				set[0].MaxRunningRequests = 5
			case "all_full":
				for i := range set {
					set[i].MaxRunningRequests = 5
				}
			case "probation":
				set[0].Probation = true
			case "penalty":
				set[0].Penalty = 1
			case "weighted":
				set[1].Weight = new(int64)
			case "replaced":
				set[0].Cluster = "new"
			case "shared":
				for _, x := range set {
					c.learn(digest{1}, x.Key(), now)
				}
			}
			owner, got := c.recommend([]digest{{1}}, set, policy{3, 14}, now)
			if got != test.want || (got == "match") != (owner != "") {
				t.Fatalf("%q %s", owner, got)
			}
		})
	}
}
func TestDeepestAndEviction(t *testing.T) {
	c := cache{capacity: 2}
	set := candidates(7, 8)
	now := time.Unix(100, 0)
	c.learn(digest{1}, set[0].Key(), now)
	c.learn(digest{2}, set[1].Key(), now)
	owner, _ := c.recommend([]digest{{1}, {2}, {3}}, set, policy{3, 14}, now)
	if owner != set[1].Key() {
		t.Fatal("shallower prefix won")
	}
	c.learn(digest{1}, set[0].Key(), now.Add(time.Second))
	c.learn(digest{3}, set[0].Key(), now.Add(time.Second))
	if c.byPrefix[digest{2}] != nil || len(c.byPrefix) != 2 {
		t.Fatal("capacity")
	}
	c.expire(now.Add(lifetime+time.Second), 2)
	if c.age.Len() != 0 || len(c.byPrefix) != 0 {
		t.Fatal("expiry")
	}
}
func BenchmarkLong(b *testing.B) {
	body := bytes.Join([][]byte{[]byte(`{"messages":[{"role":"user","content":"`), bytes.Repeat([]byte("x"), 1<<20), []byte(`"}]}`)}, nil)
	b.SetBytes(int64(len(body)))
	for b.Loop() {
		if len(prefixes(nil, digest{}, "chat", body)) != 1 {
			b.Fatal("miss")
		}
	}
}
