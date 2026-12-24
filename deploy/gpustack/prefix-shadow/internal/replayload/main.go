// Test fixture ONLY. Replace the inflight counts with an ordered recording on
// synthetic candidates. This binary must never be installed on a real gateway.
package main

import (
	"encoding/json"
	"github.com/gpustack/gpustack-higress-plugins/extensions/gpustack-lb/wire"
	pw "github.com/higress-group/proxy-wasm-go-sdk/proxywasm"
	"github.com/higress-group/proxy-wasm-go-sdk/proxywasm/types"
)

func main() {}
func init() { pw.SetVMContext(&vm{}) }

type vm struct{ types.DefaultVMContext }
type plugin struct {
	types.DefaultPluginContext
	Rows    [][]int64
	pos     int
	applied pw.MetricCounter
}

func (*vm) NewPluginContext(uint32) types.PluginContext { return &plugin{} }
func (p *plugin) OnPluginStart(int) types.OnPluginStartStatus {
	data, err := pw.GetPluginConfiguration()
	if err != nil || json.Unmarshal(data, &p.Rows) != nil || len(p.Rows) == 0 {
		return types.OnPluginStartStatusFailed
	}
	p.applied = pw.DefineCounterMetric("tg_replay_applied")
	return types.OnPluginStartStatusOK
}

type stream struct {
	types.DefaultHttpContext
	*plugin
}

func (p *plugin) NewHttpContext(uint32) types.HttpContext { return &stream{plugin: p} }
func (s *stream) OnHttpRequestHeaders(int, bool) types.Action {
	k := []string{wire.FilterStateCandidates}
	b, _ := pw.GetProperty(k)
	var set wire.CandidateSet
	if json.Unmarshal(b, &set) != nil || s.pos >= len(s.Rows) {
		return types.ActionContinue
	}
	row := s.Rows[s.pos]
	s.pos++
	if len(set.Candidates) != len(row) {
		return types.ActionContinue
	}
	for i, n := range row {
		if n < 0 || set.Candidates[i].Cluster != "mock-"+string(rune('a'+i)) {
			return types.ActionContinue
		}
		set.Candidates[i].Inflight = n
	}
	data, _ := json.Marshal(set)
	if pw.SetProperty(k, data) == nil {
		s.applied.Increment(1)
	}
	return types.ActionContinue
}
