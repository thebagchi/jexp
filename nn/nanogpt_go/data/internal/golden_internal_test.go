package internal

import (
	"math"
	"slices"
	"testing"

	"github.com/thebagchi/jexp/nn/nanogpt_go/internal/must"
)

// GoldenDocs gives a token file of four documents with TestBOS: 5, 3, 7 and 2 tokens.
//
// No benchmark: test setup.
//
// Revisions:
//   - 2026-12-31 23:31: initial creation
func GoldenDocs() []uint16 {
	return []uint16{
		TestBOS, 10, 11, 12, 13,
		TestBOS, 20, 21,
		TestBOS, 30, 31, 32, 33, 34, 35,
		TestBOS, 40,
	}
}

// TestPackerGolden checks the rows of Packer.Batch for GoldenDocs by hand values. The buffer
// has copies of all four documents (the Packer reads the file again after its end). Rows of
// 8+1 tokens: the largest document that fits (7 tokens), then the 2-token one, no cut. Rows
// of 5+1 tokens: the 5-token document, then the shortest one (2 tokens) cut to 1 token; Lost
// is then 1/7 (each row takes 6 tokens of 7).
//
// Revisions:
//   - 2026-12-31 23:31: initial creation
func TestPackerGolden(t *testing.T) {
	t.Parallel()

	tests := []struct {
		seqLen, rows int
		x, y         []int32
		lost         float64
	}{
		{
			seqLen: 8, rows: 2,
			x: []int32{
				TestBOS, 30, 31, 32, 33, 34, 35, TestBOS,
				TestBOS, 30, 31, 32, 33, 34, 35, TestBOS,
			},
			y: []int32{
				30, 31, 32, 33, 34, 35, TestBOS, 40,
				30, 31, 32, 33, 34, 35, TestBOS, 40,
			},
			lost: 0,
		},
		{
			seqLen: 5, rows: 3,
			x: []int32{
				TestBOS, 10, 11, 12, 13,
				TestBOS, 10, 11, 12, 13,
				TestBOS, 10, 11, 12, 13,
			},
			y: []int32{
				10, 11, 12, 13, TestBOS,
				10, 11, 12, 13, TestBOS,
				10, 11, 12, 13, TestBOS,
			},
			lost: 1.0 / 7,
		},
	}

	for _, test := range tests {
		var (
			p = must.Get(WriteIDs(t, GoldenDocs()).NewPacker(TestBOS, 0)).Of(t)
			x = make([]int32, test.rows*test.seqLen)
			y = make([]int32, len(x))
		)

		must.OK(t, p.Batch(x, y, test.seqLen))

		if !slices.Equal(x, test.x) || !slices.Equal(y, test.y) {
			t.Errorf("seqLen %d: x %v, y %v; want %v, %v",
				test.seqLen, x, y, test.x, test.y)
		}

		if math.Abs(p.Lost()-test.lost) > 1e-12 {
			t.Errorf("seqLen %d: Lost %v, want %v", test.seqLen, p.Lost(), test.lost)
		}
	}
}
