package internal

import "math"

// ExpScoresGo sets p[j] = e^(v - top) with v = float64(l[j]) / temp, and p[j] = 0 for v =
// -Inf, and gives the sum of p in the order of j (the probabilities of all tokens before
// the division by the sum, as Sampler.Draw). temp is more than 0 and top is at least each
// v. len(l) must be at least len(p).
//
// Benchmark: BenchmarkExpScores.
//
// Revisions:
//   - 2026-12-24 12:30: initial creation
func ExpScoresGo(p []float64, l []float32, temp, top float64) float64 {
	var (
		low = math.Inf(-1)
		sum float64
	)

	l = l[:len(p)]

	for j, x := range l {
		var e float64
		if v := float64(x) / temp; v != low {
			e = math.Exp(v - top)
		}

		p[j] = e
		sum += e
	}

	return sum
}
