package internal

import (
	"encoding/binary"
	"errors"
	"math/rand/v2"
	"os"
	"path/filepath"
	"slices"
	"testing"

	"github.com/thebagchi/jexp/nn/nanogpt_go/internal/must"
)

// The start token of the tests of Packer.
//
// Revisions:
//   - 2026-12-31 17:54: initial creation
const (
	TestBOS = 7
)

// WriteIDs writes a token file with the ids and opens it; the test closes it.
//
// No benchmark: test setup.
//
// Revisions:
//   - 2026-12-31 17:54: initial creation
func WriteIDs(tb testing.TB, ids []uint16) *Tokens {
	tb.Helper()

	var (
		path = filepath.Join(tb.TempDir(), "train.bin")
		raw  = make([]byte, 0, len(ids)*TokenBytes)
	)

	for _, id := range ids {
		raw = binary.LittleEndian.AppendUint16(raw, id)
	}

	must.OK(tb, os.WriteFile(path, raw, 0o600))

	toks := must.Get(OpenTokens(path)).Of(tb)
	tb.Cleanup(func() {
		_ = toks.Close()
	})

	return toks
}

// RandomDocs gives n tokens: a head without TestBOS, then documents of 1 to maxLen tokens
// that start with TestBOS. The other tokens are not TestBOS; some have the bytes of TestBOS
// across two tokens.
//
// No benchmark: test setup.
//
// Revisions:
//   - 2026-12-31 17:54: initial creation
func RandomDocs(rng *rand.Rand, n, maxLen int) []uint16 {
	ids := []uint16{1, 2, 3}

	for len(ids) < n {
		ids = append(ids, TestBOS)
		for range rng.IntN(maxLen) {
			ids = append(ids, RandomPair(rng)...)
		}
	}

	return ids[:n]
}

// RandomPair gives two tokens that are not TestBOS: the first one has the byte of TestBOS
// last, and the second one can have the byte 0 first, thus the two bytes of TestBOS can be
// across the two tokens.
//
// No benchmark: test setup.
//
// Revisions:
//   - 2026-12-31 18:01: initial creation
func RandomPair(rng *rand.Rand) []uint16 {
	var (
		across = TestBOS<<8 | rng.IntN(TestBOS)
		other  = rng.IntN(1<<16-8) + 8
	)

	return []uint16{uint16(across), uint16(other)} //nolint:gosec // below 1<<16
}

// RefDocs gives the documents of ids in order: from the first TestBOS, each one up to the
// next TestBOS or the end.
//
// No benchmark: test reference.
//
// Revisions:
//   - 2026-12-31 17:54: initial creation
func RefDocs(ids []uint16) [][]int32 {
	var docs [][]int32

	for i, id := range ids {
		switch {
		case id == TestBOS:
			docs = append(docs, []int32{TestBOS})
		case len(docs) > 0:
			docs[len(docs)-1] = append(docs[len(docs)-1], int32(ids[i]))
		}
	}

	return docs
}

// RefPacker is the dataloader of nanochat, as in Python: a list of documents in the order of
// the reading, a linear search for the largest one that fits, else the shortest one.
//
// Revisions:
//   - 2026-12-31 17:54: initial creation
type RefPacker struct {
	docs, buffer [][]int32
	next         int
}

// Row gives one row of n tokens.
//
// No benchmark: test reference.
//
// Revisions:
//   - 2026-12-31 17:54: initial creation
func (r *RefPacker) Row(n int) []int32 {
	row := make([]int32, 0, n)

	for len(row) < n {
		for len(r.buffer) < PackBuffer {
			r.buffer = append(r.buffer, r.docs[r.next%len(r.docs)])
			r.next++
		}

		var (
			room = n - len(row)
			best = -1
		)

		for i, doc := range r.buffer {
			if len(doc) <= room && (best < 0 || len(doc) > len(r.buffer[best])) {
				best = i
			}
		}

		if best < 0 {
			best = 0
			for i, doc := range r.buffer {
				if len(doc) < len(r.buffer[best]) {
					best = i
				}
			}
		}

		doc := r.buffer[best]
		r.buffer = slices.Delete(r.buffer, best, best+1)

		row = append(row, doc[:min(len(doc), room)]...)
	}

	return row
}

// TestPackerNanochat checks the batches of Packer against the dataloader of nanochat, for
// short and long documents, over more than one pass of the file.
//
// Revisions:
//   - 2026-12-31 17:54: initial creation
func TestPackerNanochat(t *testing.T) {
	t.Parallel()

	for _, maxLen := range []int{20, 200} {
		var (
			rng    = rand.New(rand.NewPCG(1, 2))
			ids    = RandomDocs(rng, 50000, maxLen)
			toks   = WriteIDs(t, ids)
			ref    = &RefPacker{docs: RefDocs(ids), buffer: nil, next: 0}
			packer = must.Get(toks.NewPacker(TestBOS, 0)).Of(t)
			x, y   = make([]int32, 8*64), make([]int32, 8*64)
		)

		for range 100 {
			must.OK(t, packer.Batch(x, y, 64))

			for r := range 8 {
				var (
					want   = ref.Row(65)
					gx, gy = x[r*64 : (r+1)*64], y[r*64 : (r+1)*64]
				)

				if !slices.Equal(gx, want[:64]) || !slices.Equal(gy, want[1:]) ||
					want[0] != TestBOS {
					t.Fatalf("max %d, row %d: %v, want %v", maxLen, r, gx[:8],
						want[:8])
				}
			}
		}

		if lost := packer.Lost(); packer.used != 100*8*65 || lost <= 0 || lost >= 1 {
			t.Errorf("max %d: %d used, %.3f lost", maxLen, packer.used, lost)
		}
	}
}

// TestPackerStart checks that NewPacker starts at the first start token at or after start,
// and at the first one of the file after the last one.
//
// Revisions:
//   - 2026-12-31 17:54: initial creation
func TestPackerStart(t *testing.T) {
	t.Parallel()

	toks := WriteIDs(t, []uint16{1, TestBOS, 2, 3, TestBOS, 4})

	for start, want := range map[int]int{0: 1, 1: 1, 2: 4, 5: 1} {
		if p := must.Get(toks.NewPacker(TestBOS, start)).Of(t); p.next != want {
			t.Errorf("start %d: first document at %d, want %d", start, p.next, want)
		}
	}

	p := must.Get(toks.NewPacker(TestBOS, 2)).Of(t)
	for _, want := range []Doc{{start: 4, n: 2}, {start: 1, n: 3}, {start: 4, n: 2}} {
		if got := p.NextDoc(); got != want {
			t.Errorf("document %+v, want %+v", got, want)
		}
	}
}

// TestPackerMisuse checks that each wrong argument gives ErrInput: a start token that is not
// an id, a start outside the file, a file without the start token, a bad shape, and a closed
// file.
//
// Revisions:
//   - 2026-12-31 17:54: initial creation
func TestPackerMisuse(t *testing.T) {
	t.Parallel()

	var (
		toks = WriteIDs(t, []uint16{TestBOS, 1, 2, TestBOS, 3})
		x, y = make([]int32, 4), make([]int32, 4)
	)

	for _, c := range []struct {
		bos   int32
		start int
	}{{-1, 0}, {1 << 16, 0}, {TestBOS, -1}, {TestBOS, 5}, {9, 0}} {
		if _, err := toks.NewPacker(c.bos, c.start); !errors.Is(err, ErrInput) {
			t.Errorf("%+v: %v", c, err)
		}
	}

	p := must.Get(toks.NewPacker(TestBOS, 0)).Of(t)
	for _, err := range []error{p.Batch(x, y, 0), p.Batch(x, y[:3], 2)} {
		if !errors.Is(err, ErrInput) {
			t.Errorf("bad shape: %v", err)
		}
	}

	must.OK(t, toks.Close())

	if err := p.Batch(x, y, 2); !errors.Is(err, ErrInput) {
		t.Errorf("closed: %v", err)
	}
}
