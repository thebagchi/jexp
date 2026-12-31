package internal

import (
	"fmt"
	"math"
	"testing"
)

// The guard value after dst in TestTranspose: a NaN with a payload that no input has.
//
// Revisions:
//   - 2026-12-30 18:52: initial creation
const (
	TransposeGuard = 0x7fa5a5a5
)

// TransposeShapes gives the shapes of TestTranspose: smaller and larger than a block and a
// tile, with and without edges, and the matrices of GPT-2 124M that weights transposes
// (c_attn, c_proj of the attention, c_fc and c_proj of the MLP) last.
//
// No benchmark: the data of a test.
//
// Revisions:
//   - 2026-12-30 18:52: initial creation
//   - 2026-12-31 10:55: 8x8 and 132x40 for the blocks of 8 rows of AVX2
func TransposeShapes() [][2]int {
	return [][2]int{
		{0, 0},
		{0, 5},
		{1, 1},
		{3, 5},
		{4, 4},
		{8, 8},
		{1, 40},
		{40, 1},
		{33, 70},
		{64, 32},
		{36, 100},
		{97, 131},
		{132, 40},
		{768, 2304},
		{768, 768},
		{768, 3072},
		{3072, 768},
	}
}

// TestTranspose checks transpose of each kernel set against the plain loop by the bits,
// with random bits (NaN payloads too), and that no value after dst changes.
//
// Revisions:
//   - 2026-12-30 18:52: initial creation
func TestTranspose(t *testing.T) {
	t.Parallel()

	rng := BenchRng()

	for _, s := range TransposeShapes() {
		var (
			rows, cols = s[0], s[1]
			n          = rows * cols
			src        = make([]float32, n)
		)

		for i := range src {
			src[i] = math.Float32frombits(rng.Uint32())
		}

		for _, k := range AllKernels() {
			dst := make([]float32, n+1)
			dst[n] = math.Float32frombits(TransposeGuard)
			k.Transpose(dst[:n], src, rows, cols)
			t.Run(fmt.Sprintf("%s/%dx%d", k.Name(), rows, cols), func(t *testing.T) {
				t.Parallel()
				CheckTranspose(t, dst, src, s)
			})
		}
	}
}

// CheckTranspose checks that dst (with the guard value after the cols x rows values) is the
// transpose of src (shape rows x cols), by the bits.
//
// No benchmark: a check of a test.
//
// Revisions:
//   - 2026-12-30 18:52: initial creation
func CheckTranspose(t *testing.T, dst, src []float32, shape [2]int) {
	t.Helper()

	rows, cols := shape[0], shape[1]

	for r := range rows {
		for c := range cols {
			var (
				got  = math.Float32bits(dst[c*rows+r])
				want = math.Float32bits(src[r*cols+c])
			)

			if got != want {
				t.Fatalf("(%d, %d) 0x%08x, want 0x%08x", r, c, got, want)
			}
		}
	}

	if got := math.Float32bits(dst[rows*cols]); got != TransposeGuard {
		t.Fatalf("the value after dst is 0x%08x", got)
	}
}

// TestTransposeShort checks that transpose of each kernel set panics when src or dst has
// fewer than rows*cols values.
//
// Revisions:
//   - 2026-12-30 18:52: initial creation
func TestTransposeShort(t *testing.T) {
	t.Parallel()

	for _, k := range AllKernels() {
		var (
			shortSrc = func() {
				k.Transpose(make([]float32, 64), make([]float32, 63), 8, 8)
			}
			shortDst = func() {
				k.Transpose(make([]float32, 63), make([]float32, 64), 8, 8)
			}
		)

		if !Panics(shortSrc) || !Panics(shortDst) {
			t.Errorf("%s: no panic for a short slice", k.Name())
		}
	}
}

// BenchmarkTranspose measures transpose of each kernel set on the matrices of GPT-2 124M
// that weights transposes (the bytes of the result per second).
//
// Revisions:
//   - 2026-12-30 18:52: initial creation
func BenchmarkTranspose(b *testing.B) {
	shapes := TransposeShapes()

	for _, s := range shapes[len(shapes)-4:] {
		var (
			rows, cols = s[0], s[1]
			src        = RandomSlice(BenchRng(), rows*cols)
			dst        = make([]float32, rows*cols)
		)

		for _, k := range AllKernels() {
			b.Run(fmt.Sprintf("%dx%d/%s", rows, cols, k.Name()), func(b *testing.B) {
				b.SetBytes(int64(len(dst) * BytesPerFloat))

				for b.Loop() {
					k.Transpose(dst, src, rows, cols)
				}
			})
		}
	}
}
