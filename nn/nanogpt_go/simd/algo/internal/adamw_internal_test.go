package internal

import (
	"math"
	"math/rand/v2"
	"testing"
)

// AdamTol is the largest error of a float32 AdamW step, relative to 1 + |exact value|.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
const (
	AdamTol = 1e-6
)

// AdamState is the state of a test of the AdamW kernels: the parameters, gradients and
// moments, as float32 (for the kernels) and float64 (for AdamExact).
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
type AdamState struct {
	f32 [4][]float32
	f64 [4][]float64
}

// The settings of TestAdamW.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
const (
	TestLR     = 1e-3
	TestDecay  = 0.1
	TestBeta1  = 0.9
	TestBeta2  = 0.95
	TestAdamEp = 1e-8
)

// NewAdamState makes a state of n values: random parameters, gradients and first moments
// in [-1, 1), random second moments in [0, 1), and some gradients of 0.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func NewAdamState(rng *rand.Rand, n int) AdamState {
	var s AdamState

	for t := range s.f32 {
		s.f32[t] = make([]float32, n)
		s.f64[t] = make([]float64, n)

		for i := range n {
			x := float32(rng.Float64()*2 - 1)
			if t == 3 {
				x = float32(rng.Float64())
			}

			if t == 1 && i%5 == 0 {
				x = 0
			}

			s.f32[t][i], s.f64[t][i] = x, float64(x)
		}
	}

	return s
}

// AdamExact does the AdamW step of step count step in float64.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
//   - 2026-12-19 10:31: quantized matrices, Q1_0, SWAR decoders, var blocks
func AdamExact(s AdamState, step int) {
	lr, wd, b1, b2, eps := TestLR, TestDecay, TestBeta1, TestBeta2, TestAdamEp

	var (
		bc1 = 1 - math.Pow(b1, float64(step))
		bc2 = 1 - math.Pow(b2, float64(step))
	)

	p, g, m, v := s.f64[0], s.f64[1], s.f64[2], s.f64[3]

	for i := range p {
		m[i] = b1*m[i] + (1-b1)*g[i]
		v[i] = b2*v[i] + (1-b2)*g[i]*g[i]
		p[i] = p[i]*(1-lr*wd) - lr/bc1*m[i]/(math.Sqrt(v[i])/math.Sqrt(bc2)+eps)
	}
}

// TestAdamW compares the AdamW step of each kernel set with AdamExact, for lengths that
// use each step of the kernels (8 and 4 lanes, and the rest in Go) and for 3 steps.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func TestAdamW(t *testing.T) {
	t.Parallel()

	rng := rand.New(rand.NewPCG(11, 12))

	for _, k := range AllKernels() {
		for _, n := range []int{1, 3, 4, 7, 12, 15, 64, 1001} {
			s := NewAdamState(rng, n)

			for step := 1; step <= 3; step++ {
				var a AdamArgs

				a.SetBetas(TestBeta1, TestBeta2, TestAdamEp, step)
				a.SetRate(TestLR, TestDecay)
				a.SetTensors(s.f32[0], s.f32[1], s.f32[2], s.f32[3])
				k.AdamW(&a)
				AdamExact(s, step)
				CheckAdam(t, k.name, s)
			}
		}
	}
}

// CheckAdam fails the test if a float32 value of the state is far from the float64 value.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func CheckAdam(t *testing.T, name string, s AdamState) {
	t.Helper()

	for v, x32 := range s.f32 {
		for i, x := range x32 {
			want := s.f64[v][i]
			if math.Abs(float64(x)-want)/(1+math.Abs(want)) > AdamTol {
				t.Fatalf(
					"%s n=%d tensor %d value %d: %v, want %v",
					name,
					len(x32),
					v,
					i,
					x,
					want,
				)
			}
		}
	}
}
