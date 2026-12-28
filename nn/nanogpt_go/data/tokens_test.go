package data_test

import (
	"math/rand/v2"
	"os"
	"path/filepath"
	"testing"

	"github.com/thebagchi/jexp/nn/nanogpt_go/data"
	"github.com/thebagchi/jexp/nn/nanogpt_go/internal/must"
)

// TestBatch writes the tokens 0..999 and checks that each row of a batch is a run of
// consecutive tokens and that y is x moved by one.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func TestBatch(t *testing.T) {
	t.Parallel()

	const count, seqLen, rows = 1000, 16, 8

	raw := make([]byte, 2*count)
	for i := range count {
		raw[2*i], raw[2*i+1] = byte(i), byte(i>>8)
	}

	path := filepath.Join(t.TempDir(), "train.bin")
	if err := os.WriteFile(path, raw, 0o600); err != nil {
		t.Fatal(err)
	}

	tok, err := data.OpenTokens(path)
	if err != nil {
		t.Fatal(err)
	}

	defer func() {
		_ = tok.Close()
	}()

	if tok.Len() != count {
		t.Fatalf("Len: got %d, want %d", tok.Len(), count)
	}

	x, y := make([]int32, rows*seqLen), make([]int32, rows*seqLen)
	must.OK(t, tok.Batch(rand.New(rand.NewPCG(1, 2)), x, y, seqLen))

	for i, v := range x {
		if y[i] != v+1 {
			t.Fatalf("position %d: x %d, y %d", i, v, y[i])
		}
	}

	for i := 1; i < len(x); i++ {
		if i%seqLen != 0 && x[i] != x[i-1]+1 {
			t.Fatalf("position %d: x %d after %d", i, x[i], x[i-1])
		}
	}
}
