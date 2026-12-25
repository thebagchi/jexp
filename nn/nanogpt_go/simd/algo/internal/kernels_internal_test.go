package internal

import (
	"math"
	"math/rand/v2"
	"slices"
	"testing"
)

// KernelTol is the relative tolerance between a kernel set and the pure-Go set (the
// order of the additions is different).
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
const (
	KernelTol = 1e-5
)

// RandomSlice gives n random floats in -1..1.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func RandomSlice(rng *rand.Rand, n int) []float32 {
	x := make([]float32, n)
	for i := range x {
		x[i] = float32(rng.Float64()*2 - 1)
	}

	return x
}

// CloseTo tells if got and want agree within KernelTol * (1 + |want|).
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func CloseTo(got, want []float32) bool {
	for i := range want {
		if math.Abs(float64(got[i]-want[i])) > KernelTol*(1+math.Abs(float64(want[i]))) {
			return false
		}
	}

	return true
}

// TestKernels compares each kernel set of this machine with the pure-Go set, for
// lengths with and without a remainder of 8.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
//   - 2026-12-19 10:31: quantized matrices, Q1_0, SWAR decoders, var blocks
func TestKernels(t *testing.T) {
	t.Parallel()

	var (
		ref = GoKernels()
		rng = rand.New(rand.NewPCG(3, 4))
	)

	for _, k := range AllKernels() {
		lengths := []int{0, 1, 7, 8, 9, 15, 16, 17, 24, 33, 64, 127, 128, 131, 384}
		for _, n := range lengths {
			var (
				stride = n + 5
				x      = RandomSlice(rng, 3*stride+n)
				w      = RandomSlice(rng, n)
				c      = [TileRows]float32(RandomSlice(rng, TileRows))
			)

			var got, want [TileRows]float32

			k.dot4(x, stride, w, &got)
			ref.dot4(x, stride, w, &want)

			if !CloseTo(got[:], want[:]) {
				t.Errorf("%s dot4 n=%d: got %v, want %v", k.name, n, got, want)
			}

			dstGot, dstWant := RandomSlice(rng, n), make([]float32, n)
			copy(dstWant, dstGot)
			k.axpy4(dstGot, x, stride, &c)
			ref.axpy4(dstWant, x, stride, &c)

			if !CloseTo(dstGot, dstWant) {
				t.Errorf("%s axpy4 n=%d", k.name, n)
			}

			gGot, gWant := RandomSlice(rng, 3*stride+n), make([]float32, 3*stride+n)
			copy(gWant, gGot)
			k.ger4(gGot, stride, w, &c)
			ref.ger4(gWant, stride, w, &c)

			if !CloseTo(gGot, gWant) {
				t.Errorf("%s ger4 n=%d", k.name, n)
			}
		}
	}
}

// TestPackRows compares PackRows of each kernel set with the definition, for k values
// that use the 4-value steps and the rest.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func TestPackRows(t *testing.T) {
	t.Parallel()

	for _, k := range AllKernels() {
		for _, n := range []int{1, 3, 4, 9, 128} {
			rows, row := k.TileRows(), n+5
			a := make([]float32, rows*row)

			for i := range a {
				a[i] = float32(i)
			}

			ap := make([]float32, rows*n)
			k.PackRows(ap, a, row, n)

			for kk := range n {
				for r := range rows {
					if ap[kk*rows+r] != a[r*row+kk] {
						t.Fatalf("%s k=%d: %d", k.name, n, kk*rows+r)
					}
				}
			}
		}
	}
}

// TestTiles compares Tile and Narrow of each kernel set with the definition, for packed
// A, B and C with strides longer than the tile, for some k values, with one tile and
// with 3 tiles side by side (panels).
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
//   - 2026-12-19 10:31: quantized matrices, Q1_0, SWAR decoders, var blocks
func TestTiles(t *testing.T) {
	t.Parallel()

	rng := rand.New(rand.NewPCG(3, 4))

	for _, k := range AllKernels() {
		var (
			kernels = []func(*TileArgs){k.Tile, k.Narrow}
			widths  = []int{k.TileWidth(), k.NarrowWidth()}
		)

		for i, tile := range kernels {
			for _, n := range []int{1, 2, 7, 64} {
				for _, panels := range []int{1, 3} {
					s := TileShape{
						rows:    k.TileRows(),
						width:   widths[i],
						k:       n,
						bStride: widths[i] + 3,
						cStride: panels*widths[i] + 5,
					}
					if !CheckTile(rng, tile, s, panels) {
						t.Errorf("%s %+v panels %d", k.name, s, panels)
					}
				}
			}
		}
	}
}

// TileShape is the size of a tile (rows, columns and k values) and the strides of B
// and C.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
type TileShape struct {
	rows, width, k   int
	bStride, cStride int
}

// CheckTile runs tile on random A, B and C of the shape s with panels tiles side by
// side, and tells if it agrees with TileWant.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
//   - 2026-12-19 10:31: quantized matrices, Q1_0, SWAR decoders, var blocks
func CheckTile(rng *rand.Rand, tile func(*TileArgs), s TileShape, panels int) bool {
	var (
		a    = RandomSlice(rng, s.rows*s.k)
		b    = RandomSlice(rng, panels*s.bStride*s.k)
		c    = RandomSlice(rng, s.rows*s.cStride)
		want = slices.Clone(c)
	)

	for p := range panels {
		TileWant(a, b[p*s.k*s.bStride:], want[p*s.width:], s)
	}

	args := new(TileArgs)
	args.SetA(a, 1, s.rows)
	args.SetB(b, s.bStride)
	args.SetC(c, s.cStride)
	args.SetK(s.k)
	args.SetPanels(panels)
	tile(args)

	return CloseTo(c, want)
}

// TileWant adds A . B to the tile of c in float64 (A packed: a[k*rows + r]); the values
// of c outside the tile stay.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func TileWant(a, b, c []float32, s TileShape) {
	bStride, cStride := s.bStride, s.cStride

	for r := range s.rows {
		for j := range s.width {
			sum := float64(c[r*cStride+j])
			for kk := range s.k {
				sum += float64(a[kk*s.rows+r]) * float64(b[kk*bStride+j])
			}

			c[r*cStride+j] = float32(sum)
		}
	}
}

// TestPackPanels compares PackPanel and PackColumns of each kernel set with the
// definition, for k values that use the steps of the kernels and the rest.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
//   - 2026-12-25 15:00: the steps of 8 and 16 k values (packcols.h)
func TestPackPanels(t *testing.T) {
	t.Parallel()

	for _, k := range AllKernels() {
		for _, n := range []int{1, 3, 4, 8, 9, 16, 17, 33, 128} {
			width, stride := k.TileWidth(), k.TileWidth()+n+5
			b := make([]float32, width*stride+n*stride)

			for i := range b {
				b[i] = float32(i)
			}

			rows, cols := make([]float32, width*n), make([]float32, width*n)
			k.PackPanel(rows, b, stride, n)
			k.PackColumns(cols, b, stride, n)

			for kk := range n {
				for j := range width {
					at := kk*width + j
					inRow, inCol := b[kk*stride+j], b[j*stride+kk]

					if rows[at] != inRow || cols[at] != inCol {
						t.Fatalf("%s k=%d: %d", k.name, n, at)
					}
				}
			}
		}
	}
}
