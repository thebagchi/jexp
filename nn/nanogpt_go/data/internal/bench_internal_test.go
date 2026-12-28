package internal

import (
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
