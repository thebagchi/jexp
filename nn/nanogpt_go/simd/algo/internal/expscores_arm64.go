//go:build arm64 && !purego

package internal

// ExpScoresNEONAsm is the assembly part of ExpScoresNEON: len(p) values, a multiple of 2,
// and len(l) the same. It gives the sum of p, added in the order of j to sum.
//
// Revisions:
//   - 2026-12-24 12:30: initial creation
//
//go:noescape
func ExpScoresNEONAsm(p []float64, l []float32, temp, top float64) float64

// ExpScoresNEON is ExpScoresGo with NEON: 2 values a step with the same operations as
// math.Exp of Go on arm64 (the same fused operations, the same order), thus the same bits.
// The last value of an odd length is in Go.
//
// Benchmark: BenchmarkExpScores.
//
// Revisions:
//   - 2026-12-24 12:30: initial creation
func ExpScoresNEON(p []float64, l []float32, temp, top float64) float64 {
	var (
		n2  = len(p) &^ 1
		sum float64
	)

	l = l[:len(p)]

	if n2 > 0 {
		sum = ExpScoresNEONAsm(p[:n2], l[:n2], temp, top)
	}

	if n2 < len(p) {
		sum += ExpScoresGo(p[n2:], l[n2:], temp, top)
	}

	return sum
}
