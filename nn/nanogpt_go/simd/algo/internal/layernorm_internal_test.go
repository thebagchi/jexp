package internal

import (
	"math/rand/v2"
	"slices"
	"testing"
)

// TestEps is the epsilon of the layernorm in TestNorm.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
const (
	TestEps = 1e-5
)

// TestNorm compares the layernorm kernels of each kernel set with the Go kernels, for
// rows that use the steps of the kernels and rows that do not, with and without bias.
// The rows of 24 and 48 floats go to the next set (the steps of 16 and 32 floats).
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
//   - 2026-12-25 13:30: the rows of the steps of the amd64 kernels (layernorm.h)
func TestNorm(t *testing.T) {
	t.Parallel()

	rng := rand.New(rand.NewPCG(5, 6))

	for _, k := range AllKernels() {
		for _, n := range []int{8, 12, 16, 24, 32, 48, 128, 768} {
			for _, nb := range []int{n, 0} {
				x, w := RandomSlice(rng, n), RandomSlice(rng, n)
				b := RandomSlice(rng, nb)
				got, want := NormRun(k, x, w, b), NormRun(GoKernels(), x, w, b)

				for i := range want {
					if !CloseTo(got[i], want[i]) {
						t.Errorf("%s n=%d bias %d: %d", k.name, n, nb, i)
					}
				}
			}
		}
	}
}

// NormRun runs the forward and the backward kernel of k on one row and gives the
// output with the mean and rstd, and the gradients dinp, dw and db.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
//   - 2026-12-19 10:31: quantized matrices, Q1_0, SWAR decoders, var blocks
func NormRun(k *Kernels, x, w, b []float32) [4][]float32 {
	var (
		n    = len(x)
		rng  = rand.New(rand.NewPCG(7, 8))
		out  = make([]float32, n)
		dout = RandomSlice(rng, n)
	)

	dinp, dw, db := RandomSlice(rng, n), RandomSlice(rng, n), RandomSlice(rng, n)
	a := new(NormArgs)

	a.SetRow(x, w)
	a.SetForward(out, b, TestEps)
	k.NormForward(a)
	a.SetBackward(dinp, dout, dw, db)
	k.NormBackward(a)

	mean, rstd := a.Stats()

	return [4][]float32{slices.Concat(out, []float32{mean, rstd}), dinp, dw, db}
}
