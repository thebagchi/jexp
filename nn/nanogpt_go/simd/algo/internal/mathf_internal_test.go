package internal

import (
	"math"
	"math/rand/v2"
	"slices"
	"testing"
)

// TestExpf compares Expf with math.Exp on -87..88.7, in steps of 1e-3.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
//   - 2026-12-19 10:31: quantized matrices, Q1_0, SWAR decoders, var blocks
func TestExpf(t *testing.T) {
	t.Parallel()

	var worst float64

	for x := float32(ExpMin); x <= ExpMax; x += 1e-3 {
		var (
			want = math.Exp(float64(x))
			got  = float64(Expf(x))
		)

		worst = max(worst, math.Abs(got-want)/want)
	}

	// 2 ulp of float32 is 2^-22 relative
	if worst > 1.0/(1<<22) {
		t.Errorf("expf: largest relative error %.3g", worst)
	}

	if Expf(-100) != 0 || !math.IsInf(float64(Expf(100)), 1) || Expf(0) != 1 {
		t.Error("expf: wrong value at a limit")
	}
}

// TestErff compares Erff with math.Erf on -6..6, in steps of 1e-4.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func TestErff(t *testing.T) {
	t.Parallel()

	var worst float64

	for x := float32(-6); x <= 6; x += 1e-4 {
		worst = max(worst, math.Abs(float64(Erff(x))-math.Erf(float64(x))))
	}

	if worst > 6e-7 {
		t.Errorf("erff: largest absolute error %.3g", worst)
	}
}

// TestNormCDF compares NormCDF with the exact Phi(x) on -8..8.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func TestNormCDF(t *testing.T) {
	t.Parallel()

	var worst float64

	for x := float32(-8); x <= 8; x += 1e-4 {
		want := Half * math.Erfc(-float64(x)/math.Sqrt2)
		worst = max(worst, math.Abs(float64(NormCDF(x))-want))
	}

	if worst > 3e-7 {
		t.Errorf("normCDF: largest absolute error %.3g", worst)
	}
}

// TestScale is the factor of the scores in TestExpSum.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
const (
	TestScale = 0.7
)

// TestExpSum compares ExpSum of each kernel set with Expf and its sum, for rows with
// lengths that use the steps of the kernels and the rest.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
//   - 2026-12-19 10:31: quantized matrices, Q1_0, SWAR decoders, var blocks
func TestExpSum(t *testing.T) {
	t.Parallel()

	for _, k := range AllKernels() {
		for _, n := range []int{1, 3, 4, 9, 64} {
			var (
				x    = make([]float32, n)
				want = make([]float32, n)
				m    = float32(n) / 4
			)

			var sum float64

			for j := range x {
				x[j] = m - float32(j)*0.37
				want[j] = Expf(TestScale * (x[j] - m))
				sum += float64(want[j])
			}

			x[n/2] = -200
			sum -= float64(want[n/2])
			want[n/2] = 0
			got := k.ExpSum(x, m, TestScale)

			if !CloseTo(x, want) || math.Abs(float64(got)-sum) > KernelTol*sum {
				t.Errorf("%s n=%d: sum %v, want %v", k.name, n, got, sum)
			}
		}
	}
}

// TestSoftmaxGrad compares SoftmaxGrad of each kernel set with a float64 reference, for
// rows with lengths that use the steps of the kernels (16 and 4 values) and the tail.
//
// Revisions:
//   - 2026-12-24 07:15: initial creation
func TestSoftmaxGrad(t *testing.T) {
	t.Parallel()

	for _, k := range AllKernels() {
		for _, n := range []int{1, 3, 4, 9, 16, 21, 64, 1023} {
			var (
				p    = make([]float32, n)
				dp   = make([]float32, n)
				want = make([]float64, n)
				dot  float64
			)

			for j := range p {
				p[j] = float32(j%7+1) / float32(4*n)
				dp[j] = float32(j%5) - 2.1
				dot += float64(p[j]) * float64(dp[j])
			}

			for j := range p {
				want[j] = float64(p[j]) * (float64(dp[j]) - dot) * TestScale
			}

			k.SoftmaxGrad(dp, p, TestScale)

			for j, v := range dp {
				tol := KernelTol * (math.Abs(want[j]) + 1e-3)
				if math.Abs(float64(v)-want[j]) > tol {
					t.Fatalf("%s n=%d: dp[%d] %v, want %v", k.name, n, j, v,
						want[j])
				}
			}
		}
	}
}

// TestExpScores compares ExpScores of each kernel set with ExpScoresGo (math.Exp) bit for
// bit: scores from 0 down past the underflow (the subnormal results and 0), values near
// the largest one (near zero), -Inf, and all -Inf (top -Inf).
//
// Revisions:
//   - 2026-12-24 12:30: initial creation
func TestExpScores(t *testing.T) {
	t.Parallel()

	rng := rand.New(rand.NewPCG(17, 18))

	for _, k := range AllKernels() {
		for _, n := range []int{1, 2, 3, 7, 64, 1001} {
			for _, temp := range []float64{0.01, 0.1, 0.8, 1.7} {
				l := ScoreSlice(rng, n)
				CheckExpScores(t, k, l, temp)
			}
		}

		CheckExpScores(t, k, []float32{
			float32(math.Inf(-1)),
			float32(math.Inf(-1)),
			float32(math.Inf(-1)),
		}, 1)
	}
}

// ScoreSlice gives n logits from 0 down to approximately -12: the largest is 0, some are
// a little below it, and one is -Inf (for n > 2).
//
// Revisions:
//   - 2026-12-24 12:30: initial creation
func ScoreSlice(rng *rand.Rand, n int) []float32 {
	l := make([]float32, n)
	for j := range l {
		l[j] = -12 * rng.Float32()
	}

	l[rng.IntN(n)] = 0

	if n > 2 {
		l[rng.IntN(n)] = -1e-9
		l[rng.IntN(n)] = float32(math.Inf(-1))
	}

	return l
}

// CheckExpScores checks ExpScores of k against ExpScoresGo for the logits l and temp, with
// top the largest of l divided by temp.
//
// Revisions:
//   - 2026-12-24 12:30: initial creation
func CheckExpScores(t *testing.T, k *Kernels, l []float32, temp float64) {
	t.Helper()

	var (
		top  = float64(slices.Max(l)) / temp
		got  = make([]float64, len(l))
		want = make([]float64, len(l))
		gs   = k.ExpScores(got, l, temp, top)
		ws   = ExpScoresGo(want, l, temp, top)
	)

	for j := range got {
		if math.Float64bits(got[j]) != math.Float64bits(want[j]) {
			t.Fatalf("%s n %d temp %g: p[%d] %v, want %v (l %v)", k.name, len(l), temp,
				j, got[j], want[j], l[j])
		}
	}

	if math.Float64bits(gs) != math.Float64bits(ws) {
		t.Fatalf("%s n %d temp %g: sum %v, want %v", k.name, len(l), temp, gs, ws)
	}
}
