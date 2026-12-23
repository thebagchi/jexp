package internal

import (
	"math"
	"math/rand/v2"
	"testing"
)

// GeluTol is the largest error of the float32 GELU and of its gradient, relative to
// 1 + |exact value|.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
const (
	GeluTol = 2e-6
)

// GeluExact gives the GELU x * Phi(x) and its gradient Phi(x) + x * phi(x) in float64.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
//   - 2026-12-19 10:31: quantized matrices, Q1_0, SWAR decoders, var blocks
func GeluExact(x float64) (float64, float64) {
	var (
		cdf = 0.5 * math.Erfc(-x/math.Sqrt2)
		pdf = math.Exp(-0.5*x*x) / math.Sqrt(2*math.Pi)
	)

	return x * cdf, cdf + x*pdf
}

// TestGelu compares the GELU of each kernel set with GeluExact, for lengths that use each
// step of the kernels (8 and 4 lanes, and the rest in Go: 12 = 8+4, 15 = 8+4+3) and for
// values from -12 to 12 (the tails of erfc and the clamp of exp).
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
//   - 2026-12-19 10:31: quantized matrices, Q1_0, SWAR decoders, var blocks
func TestGelu(t *testing.T) {
	t.Parallel()

	rng := rand.New(rand.NewPCG(9, 10))

	for _, k := range AllKernels() {
		for _, n := range []int{1, 3, 4, 7, 12, 15, 64, 1001} {
			inp := make([]float32, n)
			for i := range inp {
				inp[i] = float32(rng.Float64()*24 - 12)
			}

			inp[0] = 0

			var (
				out  = make([]float32, n)
				dout = make([]float32, n)
				dinp = make([]float32, n)
			)

			for i := range dout {
				// GeluBackward writes dinp: 0.5 must not stay
				dout[i], dinp[i] = 1, 0.5
			}

			k.geluForward(out, inp)
			k.geluBackward(dinp, inp, dout)

			for i, x := range inp {
				y, dy := GeluExact(float64(x))

				var (
					errY  = math.Abs(float64(out[i])-y) / (1 + math.Abs(y))
					errDy = math.Abs(float64(dinp[i])-dy) / (1 + math.Abs(dy))
				)

				if errY > GeluTol || errDy > GeluTol {
					t.Fatalf(
						"%s n=%d x=%v: gelu %v (%v), grad %v (%v)",
						k.name,
						n,
						x,
						out[i],
						y,
						dinp[i],
						dy,
					)
				}
			}
		}
	}
}
