package internal

import (
	"math/rand/v2"
	"strings"
	"testing"
)

// OldDecode is Vocab.Decode before the slots: a strings.Builder of the bytes of each token. It
// is the reference of TestOldDecode and BenchmarkOldDecode.
//
// No benchmark: BenchmarkOldDecode measures it.
//
// Revisions:
//   - 2026-12-31 22:45: initial creation (from Vocab.Decode)
func OldDecode(v *Vocab, ids []int32) string {
	var (
		b    strings.Builder
		size = 0
	)

	for _, id := range ids {
		if id >= 0 && int(id) < len(v.tokens) {
			size += len(v.tokens[id])
		}
	}

	b.Grow(size)

	for _, id := range ids {
		if id < 0 || int(id) >= len(v.tokens) {
			continue
		}

		if tok := v.tokens[id]; len(tok) == 1 {
			b.WriteByte(tok[0])
		} else {
			b.Write(tok)
		}
	}

	return b.String()
}

// TestOldDecode checks that Decode gives the bytes of OldDecode with each vocabulary of
// BenchVocabs: random ids (some not in the vocabulary), each id, and the tokens of more than
// SlotBytes bytes.
//
// Revisions:
//   - 2026-12-31 22:45: initial creation
func TestOldDecode(t *testing.T) {
	t.Parallel()

	const count, extra = 5000, 10

	rng := rand.New(rand.NewPCG(9, 10))

	for _, v := range BenchVocabs(t) {
		var (
			n    = len(v.vocab.tokens)
			all  = make([]int32, 0, n)
			long []int32
			ids  = make([]int32, count)
		)

		for id := range n {
			all = append(all, int32(id))

			if len(v.vocab.tokens[id]) > SlotBytes {
				long = append(long, int32(id))
			}
		}

		for i := range ids {
			ids[i] = int32(rng.IntN(n+2*extra) - extra) //nolint:gosec // a small id
		}

		t.Logf("%s: %d tokens, %d of more than %d bytes",
			v.name, n, len(long), SlotBytes)

		for _, list := range [][]int32{ids, all, long, Interleave(long, all)} {
			got, want := v.vocab.Decode(list), OldDecode(v.vocab, list)
			if got != want {
				t.Errorf("%s: %d ids: %d bytes, want %d",
					v.name, len(list), len(got), len(want))
			}
		}
	}
}

// Interleave gives the ids of a, then each id of b after a long token of a, so that the copy of
// a slot follows the copy of a long token.
//
// No benchmark: a test helper.
//
// Revisions:
//   - 2026-12-31 22:45: initial creation
func Interleave(a, b []int32) []int32 {
	ids := append([]int32{}, a...)

	for i, id := range b {
		if len(a) > 0 {
			ids = append(ids, a[i%len(a)])
		}

		ids = append(ids, id)
	}

	return ids
}
