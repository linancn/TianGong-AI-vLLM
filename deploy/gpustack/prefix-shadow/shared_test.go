package main

import (
	"slices"
	"sync"
	"sync/atomic"
	"testing"
	"time"

	"github.com/higress-group/proxy-wasm-go-sdk/proxywasm/types"
)

// Match the host semantics: CAS 0 means unconditional overwrite.
func memoryStore() *sharedIndex {
	type item struct {
		b   []byte
		cas uint32
	}
	var mu sync.Mutex
	data := map[string]item{}
	return &sharedIndex{
		get: func(k string) ([]byte, uint32, error) {
			mu.Lock()
			defer mu.Unlock()
			v, ok := data[k]
			if !ok {
				return nil, 0, types.ErrorStatusNotFound
			}
			return v.b, v.cas, nil
		},
		set: func(k string, b []byte, cas uint32) error {
			mu.Lock()
			defer mu.Unlock()
			if cas != 0 && cas != data[k].cas {
				return types.ErrorStatusCasMismatch
			}
			data[k] = item{slices.Clone(b), data[k].cas + 1}
			return nil
		},
		retry: func() {},
	}
}

func TestSharedLifecycle(t *testing.T) {
	a := memoryStore()
	b := *a
	keyA, keyB := [32]byte{1}, [32]byte{2}
	now := time.Unix(100, 0)
	if !a.init(&keyA) || !a.learn(digest{}, "old", now) || !b.init(&keyB) || keyA != keyB {
		t.Fatal("startup")
	}
	if v, ok := b.owners(digest{}, now); !ok || !slices.Equal(v, []string{"old"}) {
		t.Fatal("worker startup reset a shared slot")
	}
	// Deliberately collide without aliasing full marks.
	for i := 1; i <= slots; i++ {
		if !a.learn(digest{2: byte(i)}, "new", now) {
			t.Fatal("write")
		}
	}
	if v, _ := b.owners(digest{}, now); len(v) != 0 {
		t.Fatal("eviction")
	}
	d := digest{2: 2}
	if v, _ := b.owners(d, now); len(v) != 1 {
		t.Fatal("collision")
	}
	if !a.learn(d, "new", now.Add(time.Second)) {
		t.Fatal("refresh")
	}
	if v, _ := b.owners(d, now.Add(lifetime)); len(v) != 1 {
		t.Fatal("refresh lost")
	}
	if v, _ := b.owners(d, now.Add(lifetime+time.Second)); len(v) != 0 {
		t.Fatal("expired")
	}
}

func TestSharedConcurrentCAS(t *testing.T) {
	idx := memoryStore()
	if !idx.init(&[32]byte{}) {
		t.Fatal("init")
	}
	// Force all four writers to read the same version before committing.
	var retries atomic.Int32
	idx.retry = func() { retries.Add(1) }
	gate := sync.WaitGroup{}
	done := sync.WaitGroup{}
	gate.Add(4)
	now := time.Unix(100, 0)
	for _, owner := range []string{"a", "b", "c", "d"} {
		done.Add(1)
		go func() {
			defer done.Done()
			worker := *idx
			var once sync.Once
			worker.set = func(k string, b []byte, cas uint32) error {
				once.Do(func() { gate.Done(); gate.Wait() })
				return idx.set(k, b, cas)
			}
			if !worker.learn(digest{}, owner, now) {
				t.Error("write failed")
			}
		}()
	}
	done.Wait()
	v, ok := idx.owners(digest{}, now)
	slices.Sort(v)
	if !ok || retries.Load() < 3 || !slices.Equal(v, []string{"a", "b", "c", "d"}) {
		t.Fatal("lost owner", v)
	}
	retries.Store(0)
	idx.set = func(string, []byte, uint32) error { return types.ErrorStatusCasMismatch }
	if idx.learn(digest{}, "e", now) || retries.Load() != attempts {
		t.Fatal("retry budget")
	}
	idx.get = func(string) ([]byte, uint32, error) { return []byte("invalid"), 1, nil }
	c := cache{shared: idx}
	if target, reason := c.recommend([]digest{{}}, candidates(0, 1), policy{3, 14}, now); target != "" || reason != "index_error" {
		t.Fatal("corrupt store")
	}
}
