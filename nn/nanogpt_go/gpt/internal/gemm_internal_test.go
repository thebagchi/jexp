package internal

import (
	"math"
	"math/rand/v2"
	"testing"

	"github.com/thebagchi/jexp/nn/nanogpt_go/simd/algo"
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

// NaiveGemm is C += A . B with the A layout of gemm.go, in the plain order.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func NaiveGemm(job *GemmJob) {
	for i := range job.rows {
		for j := range job.cols {
			var sum float32
			for k := range job.k {
				sum += job.a[i*job.aRow+k*job.aK] * job.b[k*job.bK+j*job.bJ]
			}

			job.c[i*job.cStride+j] += sum
		}
	}
}

// TestGemm compares the blocked product of each kernel set with NaiveGemm, for both A
// layouts of the backward pass and for sizes with partial tiles at the edges.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
//   - 2026-12-19 10:31: quantized matrices, Q1_0, SWAR decoders, var blocks
func TestGemm(t *testing.T) {
	t.Parallel()

	var (
		rng   = rand.New(rand.NewPCG(5, 6))
		sizes = [][3]int{
			{4, 16, 1},
			{8, 32, 7},
			{70, 48, 33},
			{13, 19, 5},
			{64, 128, 96},
			{9, 300, 270},
			{300, 40, 600},
		}
	)

	for _, k := range algo.AllKernels() {
		p := NewPool(3, k)
		t.Cleanup(p.team.Stop)

		for _, sz := range sizes {
			rows, cols, inner := sz[0], sz[1], sz[2]

			for _, transposed := range []bool{false, true} {
				a := RandomSlice(rng, rows*inner)
				aRow, aK := inner, 1

				if transposed {
					aRow, aK = 1, rows
				}

				var (
					c    = RandomSlice(rng, rows*cols)
					want = make([]float32, len(c))
				)
				copy(want, c)

				b := RandomSlice(rng, inner*cols)
				bK, bJ := cols, 1

				if transposed {
					bK, bJ = 1, inner
				}

				var (
					job = GemmJob{
						c:       c,
						cStride: cols,
						a:       a,
						aRow:    aRow,
						aK:      aK,
						b:       b,
						bK:      bK,
						bJ:      bJ,
						rows:    rows,
						cols:    cols,
						k:       inner,
						init: GemmInit{
							res:  nil,
							bias: nil,
							set:  false,
						},
						bq: nil,
					}
					ref = job
				)

				ref.c = want

				p.Gemm(&job)
				NaiveGemm(&ref)

				if !CloseTo(c, want) {
					t.Errorf(
						"%s gemm %v transposed=%v",
						k.Name(),
						sz,
						transposed,
					)
				}
			}
		}
	}
}

// TestGemmInit compares the products with a start value of each kernel set (GemmInit
// with res and bias, and with none: C = A . B) with NaiveGemm on the start value.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
//   - 2026-12-19 10:31: quantized matrices, Q1_0, SWAR decoders, var blocks
func TestGemmInit(t *testing.T) {
	t.Parallel()

	var (
		rng   = rand.New(rand.NewPCG(7, 8))
		sizes = [][3]int{
			{8, 32, 7},
			{70, 48, 33},
			{13, 19, 5},
			{9, 300, 270},
		}
	)

	for _, k := range algo.AllKernels() {
		p := NewPool(3, k)
		t.Cleanup(p.team.Stop)

		for _, sz := range sizes {
			rows, cols := sz[0], sz[1]
			inits := []GemmInit{
				{
					res:  RandomSlice(rng, rows*cols),
					bias: RandomSlice(rng, cols),
					set:  true,
				},
				{res: nil, bias: nil, set: true},
			}

			for _, in := range inits {
				if !CheckGemmInit(p, rng, sz, in) {
					t.Errorf("%s gemm %v res %d", k.Name(), sz, len(in.res))
				}
			}
		}
	}
}

// CheckGemmInit runs one product (rows, cols, k of sz) with the start value in, on a C
// with random values, and tells if it agrees with NaiveGemm on the start value.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
//   - 2026-12-19 10:31: quantized matrices, Q1_0, SWAR decoders, var blocks
func CheckGemmInit(p Pool, rng *rand.Rand, sz [3]int, in GemmInit) bool {
	rows, cols, inner := sz[0], sz[1], sz[2]

	var (
		c    = RandomSlice(rng, rows*cols)
		want = make([]float32, len(c))
	)

	if len(in.res) > 0 {
		for i := range want {
			want[i] = in.res[i] + in.bias[i%cols]
		}
	}

	var (
		job = GemmJob{
			c: c, cStride: cols, a: RandomSlice(rng, rows*inner), aRow: inner, aK: 1,
			b: RandomSlice(rng, inner*cols), bK: cols, bJ: 1,
			rows: rows, cols: cols, k: inner, init: in, bq: nil,
		}
		ref = job
	)

	ref.c = want

	p.Gemm(&job)
	NaiveGemm(&ref)

	return CloseTo(c, want)
}
