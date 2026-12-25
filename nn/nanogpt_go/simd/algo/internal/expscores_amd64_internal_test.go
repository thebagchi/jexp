//go:build amd64 && !purego

package internal

import (
	"math"
	"math/rand/v2"
	"testing"
)

// The constants of math.Exp of Go on amd64 (math/exp_amd64.s), with the same decimal
// text, thus the same bits.
//
// Revisions:
//   - 2026-12-25 14:30: initial creation
const (
	ExpLog2e     = 1.4426950408889634073599246810018920
	ExpLn2U      = 0.69314718055966295651160180568695068359375
	ExpLn2L      = 0.28235290563031577122588448175013436025525412068e-12
	ExpOverflow  = 7.09782712893384e+02
	ExpSixteenth = 0.0625
	ExpAmdBias   = 0x3ff
	ExpMinBias   = -52
)

// ExpTaylor returns the coefficients of the Taylor series of math.Exp on amd64, the last
// first (exprodata<>+64 .. +24, then +0 and +8).
//
// Revisions:
//   - 2026-12-25 14:30: initial creation
func ExpTaylor() []float64 {
	return []float64{
		2.4801587301587301587e-5,
		1.9841269841269841270e-4,
		1.3888888888888888889e-3,
		8.3333333333333333333e-3,
		4.1666666666666666667e-2,
		1.6666666666666666667e-1,
		0.5,
		1.0,
	}
}

// ExpMadd is a*b + c in float64: math.FMA (one rounding, the path of math.Exp with FMA)
// or ExpMaddRound (two roundings, the path without).
//
// Revisions:
//   - 2026-12-25 14:30: initial creation
type ExpMadd func(a, b, c float64) float64

// ExpMaddRound gives a*b + c with two roundings: the explicit conversion keeps the compiler
// from fusing the product and the sum.
//
// Revisions:
//   - 2026-12-25 14:30: initial creation
func ExpMaddRound(a, b, c float64) float64 {
	return float64(a*b) + c
}

// ExpAmd64 is math.Exp of Go on amd64 (archExp) in Go, with madd for the path with FMA
// (math.FMA) or without (ExpMaddRound): the reference of the ExpScores kernels of
// expscores.h. x - a*b is madd(-a, b, x) in both paths.
//
// Revisions:
//   - 2026-12-25 14:30: initial creation
func ExpAmd64(x float64, madd ExpMadd) float64 {
	if e, ok := ExpSpecial(x); ok {
		return e
	}

	k := int32(math.MinInt32)
	if v := math.RoundToEven(ExpLog2e * x); v >= math.MinInt32 && v <= math.MaxInt32 {
		k = int32(v)
	}

	var (
		fk = float64(k)
		c  = ExpTaylor()
		t  = c[0]
	)

	x = madd(-ExpLn2U, fk, x)
	x = madd(-ExpLn2L, fk, x)
	x *= ExpSixteenth

	for _, ci := range c[1:] {
		t = madd(t, x, ci)
	}

	y := x * t
	for range 3 {
		y *= y + 2
	}

	return ExpScale(madd(y, y+2, 1), k)
}

// ExpSpecial gives math.Exp of x on amd64 and true if archExp ends at once: -Inf, NaN,
// +Inf or overflow.
//
// Revisions:
//   - 2026-12-25 14:30: initial creation
func ExpSpecial(x float64) (float64, bool) {
	switch {
	case math.IsInf(x, -1):
		return 0, true
	case math.IsNaN(x) || math.IsInf(x, 1):
		return x, true
	case x > ExpOverflow:
		return math.Inf(1), true
	}

	return 0, false
}

// ExpScale gives y * 2^k as archExp: the exponent e = k + 1023 at most 0 gives two
// factors (2^(e-1) and 2^-1022), e below -52 gives 0.
//
// Revisions:
//   - 2026-12-25 14:30: initial creation
func ExpScale(y float64, k int32) float64 {
	e := int(k) + ExpAmdBias
	if e <= 0 {
		if e < ExpMinBias {
			return 0
		}

		y *= math.Ldexp(1, e-1)
		e = 1
	}

	return y * math.Ldexp(1, e-ExpAmdBias)
}

// ExpTestValues gives arguments for math.Exp, all at most 0: the edges (ExpEdges) and
// random values.
//
// Revisions:
//   - 2026-12-25 14:30: initial creation
func ExpTestValues(rng *rand.Rand) []float64 {
	const random = 20000

	xs := append(make([]float64, 0, 3*random), ExpEdges()...)

	for range random {
		xs = append(xs, -750*rng.Float64(), -20*rng.Float64(), -1e-6*rng.Float64())
	}

	return xs
}

// ExpEdges gives the edge arguments of ExpTestValues: 0, -0, tiny values, near the
// subnormal results and past them, -Inf, NaN and large negative values.
//
// Revisions:
//   - 2026-12-25 14:30: initial creation
func ExpEdges() []float64 {
	return []float64{
		0, math.Copysign(0, -1), -1e-300, -1e-20, -1e-9, -0.5, -1,
		-708.3, -708.4, -709, -720, -744, -745.1, -745.2, -746, -1e10, -1e30,
		math.Inf(-1), math.NaN(), -math.MaxFloat64, -math.SmallestNonzeroFloat64,
	}
}

// ExpWithPositive gives xs, the negative values of half of xs and values near the
// overflow (for the check of ExpAmd64).
//
// Revisions:
//   - 2026-12-25 14:30: initial creation
func ExpWithPositive(xs []float64) []float64 {
	for _, x := range xs[:len(xs)/2] {
		xs = append(xs, -x)
	}

	return append(xs, 709.7, 709.8, math.Inf(1))
}

// TestExpAmd64 checks ExpAmd64 against math.Exp bit for bit, with the path of math.Exp on
// this CPU (with FMA if the CPU has AVX and FMA).
//
// Revisions:
//   - 2026-12-25 14:30: initial creation
func TestExpAmd64(t *testing.T) {
	t.Parallel()

	madd := ExpMadd(ExpMaddRound)
	if HasAVXFMA() {
		madd = math.FMA
	}

	for _, x := range ExpWithPositive(ExpTestValues(rand.New(rand.NewPCG(19, 20)))) {
		got, want := ExpAmd64(x, madd), math.Exp(x)
		if math.Float64bits(got) != math.Float64bits(want) {
			t.Fatalf("FMA %v: ExpAmd64(%v) %v, want %v", HasAVXFMA(), x, got, want)
		}
	}
}

// TestExpScoresAmd64 checks the assembly ExpScores kernels against ExpAmd64 bit for bit,
// on this CPU: the sse kernel against the path without FMA, the avx2 and avx512 kernels
// (if the CPU has them) against the path with FMA, in each lane. The argument is l/temp
// - top with l = 0, temp 1 and top = -x (for NaN: -x is the NaN with the other sign).
//
// Revisions:
//   - 2026-12-25 14:30: initial creation
func TestExpScoresAmd64(t *testing.T) {
	t.Parallel()

	type kernel struct {
		name  string
		madd  ExpMadd
		lanes int
		asm   func(p []float64, l []float32, temp, top float64) float64
	}

	kernels := []kernel{{"sse", ExpMaddRound, ExpScoresLanesSSE, ExpScoresSSEAsm}}
	if HasAVX2FMA() {
		kernels = append(kernels,
			kernel{"avx2", math.FMA, ExpScoresLanesAVX2, ExpScoresAVX2Asm})
	}

	if HasAVX512() {
		kernels = append(kernels,
			kernel{"avx512", math.FMA, ExpScoresLanesAVX512, ExpScoresAVX512Asm})
	}

	xs := ExpTestValues(rand.New(rand.NewPCG(21, 22)))

	for _, k := range kernels {
		var (
			l = make([]float32, k.lanes)
			p = make([]float64, k.lanes)
		)

		for _, x := range xs {
			var (
				top  = -x
				want = ExpAmd64(float64(l[0])-top, k.madd)
			)

			k.asm(p, l, 1, top)

			for j, v := range p {
				if math.Float64bits(v) != math.Float64bits(want) {
					t.Fatalf("%s: x %v: p[%d] %v, want %v", k.name, x, j, v,
						want)
				}
			}
		}
	}
}
