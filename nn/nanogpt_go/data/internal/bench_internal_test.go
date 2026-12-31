package internal

import (
	"encoding/binary"
	"math/rand/v2"
	"os"
	"path/filepath"
	"testing"

	"github.com/thebagchi/jexp/nn/nanogpt_go/internal/must"
)

// BenchTokens is the number of tokens of the token file of the benchmarks.
//
// Revisions:
//   - 2026-12-19 21:41: initial creation
const (
	BenchTokens = 1 << 20
)

// BenchShape is a batch shape of a model: rows of seqLen tokens.
//
// Revisions:
//   - 2026-12-19 21:41: initial creation
type BenchShape struct {
	name         string
	rows, seqLen int
}

// BenchShapes gives the batch shapes of the OpenWebText model and of GPT-2.
//
// Revisions:
//   - 2026-12-19 21:41: initial creation
func BenchShapes() []BenchShape {
	return []BenchShape{
		{name: "owt", rows: 12, seqLen: 64},
		{name: "gpt2", rows: 1, seqLen: 1024},
	}
}

// BenchFile writes a token file of BenchTokens random tokens and opens it.
//
// Revisions:
//   - 2026-12-19 21:41: initial creation
func BenchFile(b *testing.B) *Tokens {
	b.Helper()

	raw := make([]byte, BenchTokens*TokenBytes)
	_, _ = rand.NewChaCha8([32]byte{}).Read(raw)

	path := filepath.Join(b.TempDir(), "train.bin")
	if err := os.WriteFile(path, raw, 0o600); err != nil {
		b.Fatal(err)
	}

	toks, err := OpenTokens(path)
	if err != nil {
		b.Fatal(err)
	}

	b.Cleanup(func() {
		_ = toks.Close()
	})

	return toks
}

// BenchmarkBatch measures Tokens.Batch for each shape of BenchShapes. The bytes are the
// bytes of the tokens of x.
//
// Revisions:
//   - 2026-12-19 21:41: initial creation
func BenchmarkBatch(b *testing.B) {
	var (
		toks = BenchFile(b)
		rng  = rand.New(rand.NewPCG(1, 2))
	)

	for _, s := range BenchShapes() {
		b.Run(s.name, func(b *testing.B) {
			x, y := make([]int32, s.rows*s.seqLen), make([]int32, s.rows*s.seqLen)

			b.SetBytes(int64(len(x) * TokenBytes))

			for b.Loop() {
				must.OK(b, toks.Batch(rng, x, y, s.seqLen))
			}
		})
	}
}

// BenchmarkWindow measures Tokens.Window for each shape of BenchShapes, at the positions of
// one pass over the file, as the exact evaluation reads it.
//
// Revisions:
//   - 2026-12-19 21:41: initial creation
func BenchmarkWindow(b *testing.B) {
	toks := BenchFile(b)

	for _, s := range BenchShapes() {
		b.Run(s.name, func(b *testing.B) {
			var (
				n     = s.rows * s.seqLen
				x, y  = make([]int32, n), make([]int32, n)
				start = 0
			)

			b.SetBytes(int64(n * TokenBytes))

			for b.Loop() {
				if start+n >= toks.Len() {
					start = 0
				}

				must.OK(b, toks.Window(x, y, start))
				start += n
			}
		})
	}
}

// BenchmarkPack measures Packer.Batch for each shape of BenchShapes, on documents of 1 to
// 2,000 tokens (about the mean length of OpenWebText). The bytes are the bytes of the tokens
// of x.
//
// Revisions:
//   - 2026-12-31 17:55: initial creation
func BenchmarkPack(b *testing.B) {
	var (
		rng  = rand.New(rand.NewPCG(1, 2))
		toks = WriteIDs(b, RandomDocs(rng, BenchTokens, 2000))
	)

	for _, s := range BenchShapes() {
		b.Run(s.name, func(b *testing.B) {
			var (
				p    = must.Get(toks.NewPacker(TestBOS, 0)).Of(b)
				n    = s.rows * s.seqLen
				x, y = make([]int32, n), make([]int32, n)
			)

			b.SetBytes(int64(len(x) * TokenBytes))

			for b.Loop() {
				must.OK(b, p.Batch(x, y, s.seqLen))
			}
		})
	}
}

// BenchmarkIndexToken measures Tokens.IndexToken over the random tokens of BenchFile, for an
// id that is not in the file (the bytes are those of the file).
//
// Revisions:
//   - 2026-12-31 17:55: initial creation
func BenchmarkIndexToken(b *testing.B) {
	var (
		raw  = BenchFile(b)
		ids  = make([]uint16, raw.Len())
		none = uint16(0)
	)

	for i := range ids {
		ids[i] = binary.LittleEndian.Uint16(raw.raw[i*TokenBytes:])
		if ids[i] == none {
			ids[i] = 1
		}
	}

	toks := WriteIDs(b, ids)

	b.SetBytes(int64(toks.Len() * TokenBytes))

	for b.Loop() {
		if toks.IndexToken(none, 0) >= 0 {
			b.Fatal("found")
		}
	}
}

// BenchmarkCopy measures Tokens.Copy of 4,096 tokens at the positions of one pass over the
// file (the bytes are those of the tokens).
//
// Revisions:
//   - 2026-12-31 22:22: initial creation
func BenchmarkCopy(b *testing.B) {
	var (
		toks  = BenchFile(b)
		ids   = make([]int32, 4096)
		start = 0
	)

	b.SetBytes(int64(len(ids) * TokenBytes))

	for b.Loop() {
		if start+len(ids) > toks.Len() {
			start = 0
		}

		must.OK(b, toks.Copy(ids, start))
		start += len(ids)
	}
}
