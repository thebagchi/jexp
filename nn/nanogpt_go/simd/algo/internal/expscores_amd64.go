//go:build amd64 && !purego

package internal

// The ExpScores of the avx512, avx2 and sse sets, one source (expscores.h) for 8, 4 and 2
// float64 lanes, with the operations of math.Exp of Go on amd64, thus the same bits as
// ExpScoresGo. math.Exp has a path with FMA (the CPU has AVX and FMA) and one without:
// the avx512 and avx2 kernels follow the path with FMA (these sets need FMA), the sse
// kernel the path without, thus the sse set uses it only on CPUs without AVX and FMA
// (SSEKernels). GODEBUG=cpu.fma=off changes math.Exp, not the kernels. The tail of the
// row (less than one register) is in Go; the sum adds it value by value, in order.

// ExpScoresLanesAVX512, ExpScoresLanesAVX2 and ExpScoresLanesSSE are the numbers of values
// in one step of the kernels.
//
// Revisions:
//   - 2026-12-25 14:30: initial creation
const (
	ExpScoresLanesAVX512 = 8
	ExpScoresLanesAVX2   = 4
	ExpScoresLanesSSE    = 2
)

// ExpScoresAVX512Asm is the assembly part of ExpScoresAVX512: len(p) values, a multiple of
// 8 and not 0, and len(l) the same. It gives the sum of p in the order of j.
//
// Benchmark: BenchmarkExpScores.
//
// Revisions:
//   - 2026-12-25 14:30: initial creation
//
//go:noescape
func ExpScoresAVX512Asm(p []float64, l []float32, temp, top float64) float64

// ExpScoresAVX2Asm is the assembly part of ExpScoresAVX2: len(p) values, a multiple of 4
// and not 0, and len(l) the same. It gives the sum of p in the order of j.
//
// Benchmark: BenchmarkExpScores.
//
// Revisions:
//   - 2026-12-25 14:30: initial creation
//
//go:noescape
func ExpScoresAVX2Asm(p []float64, l []float32, temp, top float64) float64

// ExpScoresSSEAsm is the assembly part of ExpScoresSSE: len(p) values, a multiple of 2 and
// not 0, and len(l) the same. It gives the sum of p in the order of j.
//
// Benchmark: BenchmarkExpScores.
//
// Revisions:
//   - 2026-12-25 14:30: initial creation
//
//go:noescape
func ExpScoresSSEAsm(p []float64, l []float32, temp, top float64) float64

// ExpScoresAdd gives sum plus the values of p, added in the order of j.
//
// Benchmark: BenchmarkExpScores.
//
// Revisions:
//   - 2026-12-25 14:30: initial creation
func ExpScoresAdd(sum float64, p []float64) float64 {
	for _, e := range p {
		sum += e
	}

	return sum
}

// ExpScoresAVX512 is ExpScoresGo with AVX-512: 8 values a step with the operations of the
// FMA path of math.Exp, then the tail in Go.
//
// Revisions:
//   - 2026-12-25 14:30: initial creation
func ExpScoresAVX512(p []float64, l []float32, temp, top float64) float64 {
	var (
		n8  = len(p) &^ (ExpScoresLanesAVX512 - 1)
		sum float64
	)

	l = l[:len(p)]

	if n8 > 0 {
		sum = ExpScoresAVX512Asm(p[:n8], l[:n8], temp, top)
	}

	ExpScoresGo(p[n8:], l[n8:], temp, top)

	return ExpScoresAdd(sum, p[n8:])
}

// ExpScoresAVX2 is ExpScoresGo with AVX2: 4 values a step with the operations of the FMA
// path of math.Exp, then the tail in Go.
//
// Revisions:
//   - 2026-12-25 14:30: initial creation
func ExpScoresAVX2(p []float64, l []float32, temp, top float64) float64 {
	var (
		n4  = len(p) &^ (ExpScoresLanesAVX2 - 1)
		sum float64
	)

	l = l[:len(p)]

	if n4 > 0 {
		sum = ExpScoresAVX2Asm(p[:n4], l[:n4], temp, top)
	}

	ExpScoresGo(p[n4:], l[n4:], temp, top)

	return ExpScoresAdd(sum, p[n4:])
}

// ExpScoresSSE is ExpScoresGo with SSE2: 2 values a step with the operations of the path
// of math.Exp without FMA, then the tail in Go. Only for CPUs without AVX and FMA (else
// the bits are not those of math.Exp).
//
// Revisions:
//   - 2026-12-25 14:30: initial creation
func ExpScoresSSE(p []float64, l []float32, temp, top float64) float64 {
	var (
		n2  = len(p) &^ (ExpScoresLanesSSE - 1)
		sum float64
	)

	l = l[:len(p)]

	if n2 > 0 {
		sum = ExpScoresSSEAsm(p[:n2], l[:n2], temp, top)
	}

	ExpScoresGo(p[n2:], l[n2:], temp, top)

	return ExpScoresAdd(sum, p[n2:])
}
