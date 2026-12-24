package main

import (
	"encoding/binary"
	"encoding/hex"
	"encoding/json"
	"strconv"
	"time"

	"github.com/higress-group/proxy-wasm-go-sdk/proxywasm/types"
)

// Proxy-Wasm shared data is process-local and scoped by vm_id. Fixed keys
// avoid unbounded host storage: TTL alone cannot reclaim abandoned keys.
const (
	namespace = "tg_prefix_v1/"
	slots     = 8
	buckets   = maxEntries / slots
	attempts  = 8
)

type sharedIndex struct {
	get   func(string) ([]byte, uint32, error)
	set   func(string, []byte, uint32) error
	retry func()
}

type record struct {
	Mark  string
	Owner string
	Until int64
}

func bucket(i int) string       { return namespace + strconv.Itoa(i) }
func bucketFor(d digest) string { return bucket(int(binary.BigEndian.Uint16(d[:])) % buckets) }

// The lab starts all VMs before admitting requests. CAS 0 is only used
// here to seed absent keys, never while learning from concurrent streams.
func (idx *sharedIndex) init(key *[32]byte) bool {
	const seed = namespace + "seed"
	b, _, err := idx.get(seed)
	if err == types.ErrorStatusNotFound {
		if idx.set(seed, key[:], 0) != nil {
			return false
		}
		b, _, err = idx.get(seed)
	}
	if err != nil || len(b) != len(key) {
		return false
	}
	copy(key[:], b)
	for i := 0; i < buckets; i++ {
		k := bucket(i)
		_, _, err = idx.get(k)
		if err == types.ErrorStatusNotFound {
			err = idx.set(k, []byte("[]"), 0)
		}
		if err != nil {
			return false
		}
	}
	return true
}

func (idx *sharedIndex) read(k string) ([]record, uint32) {
	b, cas, err := idx.get(k)
	var rows []record
	if err != nil || cas == 0 || json.Unmarshal(b, &rows) != nil || len(rows) > slots {
		return nil, 0
	}
	return rows, cas
}

func (idx *sharedIndex) owners(d digest, now time.Time) ([]string, bool) {
	rows, cas := idx.read(bucketFor(d))
	mark := hex.EncodeToString(d[:])
	var owners []string
	for _, r := range rows {
		if r.Mark == mark && r.Until > now.UnixMilli() {
			owners = append(owners, r.Owner)
		}
	}
	return owners, cas != 0
}

func (idx *sharedIndex) learn(d digest, owner string, now time.Time) bool {
	k := bucketFor(d)
	mark := hex.EncodeToString(d[:])
	for i := 0; i < attempts; i++ {
		rows, cas := idx.read(k)
		if cas == 0 {
			return false
		}
		live := rows[:0]
		for _, r := range rows {
			if r.Until > now.UnixMilli() && !(r.Mark == mark && r.Owner == owner) {
				live = append(live, r)
			}
		}
		if len(live) == slots {
			live = live[1:]
		}
		b, err := json.Marshal(append(live, record{mark, owner, now.Add(lifetime).UnixMilli()}))
		if err != nil {
			return false
		}
		err = idx.set(k, b, cas)
		if err != types.ErrorStatusCasMismatch {
			return err == nil
		}
		idx.retry()
	}
	return false
}
