package main

import (
	"crypto/hmac"
	"crypto/rand"
	"crypto/sha256"
	"encoding/json"
	"strings"
	"time"

	"github.com/gpustack/gpustack-higress-plugins/extensions/gpustack-lb/wire"
	pw "github.com/higress-group/proxy-wasm-go-sdk/proxywasm"
	"github.com/higress-group/proxy-wasm-go-sdk/proxywasm/types"
)

func main() {}
func init() { pw.SetVMContext(&vm{}) }

type vm struct{ types.DefaultVMContext }

func (*vm) NewPluginContext(uint32) types.PluginContext { return &plugin{} }

type plugin struct {
	types.DefaultPluginContext
	Config struct {
		Route        string
		Gap, Ceiling int
		Shared       bool
	}
	index   cache
	key     [32]byte
	pending int
	counts  map[string]pw.MetricCounter
}

func (p *plugin) OnPluginStart(int) types.OnPluginStartStatus {
	data, err := pw.GetPluginConfiguration()
	if err != nil || json.Unmarshal(data, &p.Config) != nil || p.Config.Route == "" || p.Config.Gap < 1 || p.Config.Ceiling < 1 {
		return types.OnPluginStartStatusFailed
	}
	rand.Read(p.key[:])
	p.index = cache{capacity: maxEntries}
	p.counts = map[string]pw.MetricCounter{}
	for _, k := range strings.Fields("seen skip session unsupported oversize cold shared agree disagree spill learned failed unavailable index_error cas_retry") {
		p.counts[k] = pw.DefineCounterMetric("tg_prefix_shadow_" + k)
	}
	if p.Config.Shared {
		idx := &sharedIndex{get: pw.GetSharedData, set: pw.SetSharedData, retry: func() { p.counts["cas_retry"].Increment(1) }}
		if !idx.init(&p.key) {
			return types.OnPluginStartStatusFailed
		}
		p.index.shared = idx
	}
	return types.OnPluginStartStatusOK
}
func (p *plugin) NewHttpContext(uint32) types.HttpContext { return &stream{plugin: p} }

type stream struct {
	types.DefaultHttpContext
	*plugin
	api, actual         string
	scope               digest
	body                []byte
	set                 wire.CandidateSet
	last                digest
	ready, ok, complete bool
}

func (s *stream) inc(name string) { s.counts[name].Increment(1) }
func header(k string) string      { v, _ := pw.GetHttpRequestHeader(k); return v }

func protocol(path string) string {
	path, _, _ = strings.Cut(path, "?")
	switch {
	case strings.HasSuffix(path, "/v1/chat/completions"):
		return "chat"
	case strings.HasSuffix(path, "/v1/responses"):
		return "responses"
	case strings.HasSuffix(path, "/v1/messages"):
		return "messages"
	}
	return ""
}

// Install AFTER the finisher. This observer has no API for publishing ranks,
// altering headers, stopping iteration, dispatching HTTP calls or reading response bodies.
func (s *stream) OnHttpRequestHeaders(_ int, end bool) types.Action {
	route, _ := pw.GetProperty([]string{"route_name"})
	if string(route) != s.Config.Route {
		return types.ActionContinue
	}
	s.inc("seen")
	if header("session-id") != "" {
		s.inc("session")
		return types.ActionContinue
	}
	consumer := header("x-mse-consumer") // stamped by ext-auth, used only as an isolation boundary
	model := header("x-higress-llm-model")
	api := protocol(header(":path"))
	mime, _, _ := strings.Cut(header("content-type"), ";")
	if end || api == "" || header(":method") != "POST" || consumer == "" || consumer == "none" || model == "" ||
		header("content-encoding") != "" || header("x-higress-fallback-from") != "" || !strings.EqualFold(strings.TrimSpace(mime), "application/json") {
		s.inc("skip")
		return types.ActionContinue
	}
	raw, err := pw.GetProperty([]string{wire.FilterStateCandidates})
	if err != nil || json.Unmarshal(raw, &s.set) != nil || len(s.set.Candidates) < 2 {
		s.inc("unavailable")
		return types.ActionContinue
	}
	chosen := header("x-higress-target-cluster")
	for _, x := range s.set.Candidates {
		if x.Weight != nil || x.Kind != wire.KindInstance || x.TargetID == "" || x.Cluster == "" {
			s.inc("skip")
			return types.ActionContinue
		}
		if x.Cluster == chosen {
			if s.actual != "" {
				s.inc("unavailable")
				return types.ActionContinue
			}
			s.actual = x.Key()
		}
	}
	if s.actual == "" {
		s.inc("unavailable")
		return types.ActionContinue
	}
	h := hmac.New(sha256.New, s.key[:])
	for _, v := range []string{s.Config.Route, consumer, model} {
		field(h, []byte(v))
	}
	h.Sum(s.scope[:0])
	s.api = api
	return types.ActionContinue
}

func (s *stream) release() {
	s.pending -= len(s.body)
	s.body = nil
	s.api = ""
	s.set.Candidates = nil
}
func (s *stream) OnHttpRequestBody(n int, end bool) types.Action {
	if s.api == "" {
		return types.ActionContinue
	}
	if n < 0 || n > maxBody-len(s.body) || n > 3*maxBody-s.pending {
		s.inc("oversize")
		s.release()
		return types.ActionContinue
	}
	if n > 0 {
		part, err := pw.GetHttpRequestBody(0, n)
		if err != nil || len(part) != n {
			s.inc("unsupported")
			s.release()
			return types.ActionContinue
		}
		if len(s.body) == 0 && end {
			// Host has already copied the full frame into Wasm memory.
			s.body = part
		} else {
			s.body = append(s.body, part...)
		}
		s.pending += n
	}
	if !end {
		return types.ActionContinue
	}
	defer s.release()
	marks := prefixes(s.key[:], s.scope, s.api, s.body)
	if len(marks) == 0 {
		s.inc("unsupported")
		return types.ActionContinue
	}
	s.last = marks[len(marks)-1]
	s.ready = true
	target, outcome := s.index.recommend(marks, s.set.Candidates, policy{s.Config.Gap, s.Config.Ceiling}, time.Now())
	if outcome == "match" {
		outcome = "disagree"
		if target == s.actual {
			outcome = "agree"
		}
	}
	s.inc(outcome)
	return types.ActionContinue
}

func (s *stream) OnHttpResponseHeaders(_ int, end bool) types.Action {
	status, _ := pw.GetHttpResponseHeader(":status")
	s.ok = status == "200"
	s.complete = end
	return types.ActionContinue
}
func (s *stream) OnHttpResponseBody(_ int, end bool) types.Action {
	s.complete = end
	return types.ActionContinue
}
func (s *stream) OnHttpResponseTrailers(int) types.Action {
	s.complete = true
	return types.ActionContinue
}
func (s *stream) OnHttpStreamDone() {
	s.release()
	if !s.ready {
		return
	}
	if !s.complete || !s.ok {
		s.inc("failed")
		return
	}
	if !s.index.learn(s.last, s.actual, time.Now()) {
		s.inc("index_error")
		return
	}
	s.inc("learned")
}
