// Package main implements a shadow-only GPUStack LB observer.
package main

import (
	"bytes"
	"container/list"
	"crypto/hmac"
	"crypto/sha256"
	"encoding/binary"
	"encoding/json"
	"hash"
	"slices"
	"time"

	"github.com/gpustack/gpustack-higress-plugins/extensions/gpustack-lb/wire"
	"github.com/tidwall/gjson"
)

const (
	maxBody    = 4 << 20
	maxItems   = 4096
	minText    = 2048 // bytes of task content, never system or tools
	maxEntries = 8192
	lifetime   = 10 * time.Minute
)

type digest [32]byte

// Length framing distinguishes e.g. adjacent messages from one combined string.
func field(h hash.Hash, data []byte) {
	var n [8]byte
	binary.BigEndian.PutUint64(n[:], uint64(len(data)))
	h.Write(n[:])
	h.Write(data)
}

// Keep only complete text histories. Count task text rather than the size of
// tool schemas, system instructions or base64 payloads.
func textSize(v gjson.Result) (int, bool) {
	if v.Type == gjson.String {
		return len(v.Str), true
	}
	if !v.IsArray() {
		return 0, false
	}
	n, ok := 0, true
	v.ForEach(func(_, part gjson.Result) bool {
		switch part.Get("type").Str {
		case "text", "input_text", "output_text":
			text := part.Get("text")
			ok = text.Type == gjson.String
			n += len(text.Str)
		default:
			ok = false
		}
		return ok
	})
	return n, ok
}

// Compact and validate once. Read item spans directly from the compacted
// buffer so a long conversation is not repeatedly decoded and re-encoded.
func prefixes(key []byte, scope digest, api string, body []byte) []digest {
	if len(body) > maxBody {
		return nil
	}
	var buf bytes.Buffer
	if json.Compact(&buf, body) != nil {
		return nil
	}
	req := gjson.Parse(buf.String())
	if !req.IsObject() {
		return nil
	}
	fields := make(map[string]gjson.Result)
	valid := true
	req.ForEach(func(k, v gjson.Result) bool {
		if _, dup := fields[k.Str]; dup || len(fields) >= 128 {
			valid = false
			return false
		}
		fields[k.Str] = v
		return true
	})
	if !valid || fields["previous_response_id"].Exists() || fields["conversation"].Exists() || fields["images"].Exists() {
		return nil
	}
	items := fields["messages"]
	if api == "responses" {
		items = fields["input"]
	}
	if !items.IsArray() {
		return nil
	}
	h := hmac.New(sha256.New, key)
	field(h, scope[:])
	field(h, []byte(api))
	for _, k := range []string{
		"instructions", "system", "tools", "tool_choice", "chat_template_kwargs", "thinking",
		"reasoning", "response_format", "text", "parallel_tool_calls", "prompt", "functions",
		"function_call", "chat_template", "cache_salt",
	} {
		field(h, []byte(fields[k].Raw))
	}
	var marks []digest
	count, size := 0, 0
	items.ForEach(func(_, item gjson.Result) bool {
		count++
		if count > maxItems || !item.IsObject() {
			valid = false
			return false
		}
		field(h, []byte(item.Raw))
		role := item.Get("role").Str
		content := item.Get("content")
		switch item.Get("type").Str {
		case "function_call", "reasoning":
			valid = api == "responses"
			return valid
		case "function_call_output":
			if api != "responses" {
				valid = false
				return false
			}
			role, content = "tool", item.Get("output")
		case "", "message":
		default:
			valid = false
			return false
		}
		n, ok := textSize(content)
		if !ok && !(role == "assistant" && content.Type == gjson.Null && item.Get("tool_calls").IsArray()) {
			valid = false
			return false
		}
		switch role {
		case "system", "developer", "assistant":
		case "tool", "user":
			size += n
			if size >= minText && n > 0 {
				var d digest
				h.Sum(d[:0])
				marks = append(marks, d)
			}
		default:
			valid = false
		}
		return valid
	})
	if !valid {
		return nil
	}
	return marks
}

// One owner record per prefix and actual instance. A single worker owns this
// index. No locks, persistent storage, request bodies or client IDs.
type entry struct {
	prefix digest
	owner  string
	until  time.Time
}

type cache struct {
	shared   *sharedIndex
	byPrefix map[digest]map[string]*list.Element
	age      list.List
	capacity int
}

func (c *cache) expire(now time.Time, limit int) {
	for c.age.Len() > 0 {
		first := c.age.Front()
		e := first.Value.(entry)
		if c.age.Len() <= limit && now.Before(e.until) {
			break
		}
		owners := c.byPrefix[e.prefix]
		delete(owners, e.owner)
		if len(owners) == 0 {
			delete(c.byPrefix, e.prefix)
		}
		c.age.Remove(first)
	}
}

func (c *cache) learn(d digest, owner string, now time.Time) bool {
	if c.shared != nil {
		return c.shared.learn(d, owner, now)
	}
	if c.byPrefix == nil {
		c.byPrefix = make(map[digest]map[string]*list.Element)
	}
	if c.byPrefix[d] == nil {
		c.byPrefix[d] = make(map[string]*list.Element)
	}
	v := entry{d, owner, now.Add(lifetime)}
	if old := c.byPrefix[d][owner]; old != nil {
		old.Value = v
		c.age.MoveToBack(old)
	} else {
		c.byPrefix[d][owner] = c.age.PushBack(v)
	}
	c.expire(now, c.capacity)
	return true
}

func (c *cache) owners(d digest, now time.Time) ([]string, bool) {
	if c.shared != nil {
		return c.shared.owners(d, now)
	}
	var keys []string
	for k := range c.byPrefix[d] {
		keys = append(keys, k)
	}
	return keys, true
}

type policy struct {
	Gap     int
	Ceiling int
}

// A blank recommendation means abstention: keep the real LB decision. When
// only one prefix owner votes, its L1-normalized score is 1. Suppress the
// vote entirely on overload rather than reducing the raw score to near zero.
func (c *cache) recommend(marks []digest, candidates []wire.Candidate, p policy, now time.Time) (string, string) {
	c.expire(now, c.capacity)
	var minLoad int64 = 1 << 62
	sum := 0.0
	for _, x := range candidates {
		if x.Weight != nil || x.Kind != wire.KindInstance || x.Inflight < 0 || x.Penalty < 0 {
			return "", "skip"
		}
		if x.MaxRunningRequests > 0 && x.Inflight >= x.MaxRunningRequests {
			continue
		}
		minLoad = min(minLoad, x.Inflight)
		sum += 1 / (1 + float64(x.Inflight) + x.Penalty)
	}
	// Limit cross-VM host calls even on long histories with no matching turns.
	for i := len(marks) - 1; i >= max(0, len(marks)-16); i-- {
		owners, ok := c.owners(marks[i], now)
		if !ok {
			return "", "index_error"
		}
		if len(owners) == 0 {
			continue
		}
		if len(owners) >= 3 {
			return "", "shared"
		}
		best := ""
		bestLoad := int64(1 << 62)
		matched := false
		for _, x := range candidates {
			if !slices.Contains(owners, x.Key()) {
				continue
			}
			matched = true
			if x.Probation || x.Penalty > 0 || x.Inflight >= int64(p.Ceiling) || x.Inflight-minLoad >= int64(p.Gap) ||
				(x.MaxRunningRequests > 0 && x.Inflight >= x.MaxRunningRequests) {
				continue
			}
			if x.Inflight < bestLoad {
				best, bestLoad = x.Key(), x.Inflight
			}
		}
		if !matched {
			continue
		}
		if best == "" {
			return "", "spill"
		}
		// Compare the strongest prefix candidate with the best possible
		// least-load score. Ties defer to the native plugin.
		advantage := 1.5 * (1/(1+float64(minLoad)) - 1/(1+float64(bestLoad))) / sum
		if advantage >= 0.2 {
			return "", "spill"
		}
		return best, "match"
	}
	return "", "cold"
}
