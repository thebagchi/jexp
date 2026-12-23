package internal

// ExpSumGo sets x[j] = e^(scale*(x[j] - m)) and gives the sum of the new x (the softmax
// of a row of scores with its largest value m and the factor scale, before the division
// by the sum).
//
// Benchmark: BenchmarkExpSum.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
//   - 2026-12-19 21:41: a benchmark for each function, convention check
func ExpSumGo(x []float32, m, scale float32) float32 {
	var s0, s1 float32

	n2 := len(x) &^ 1
	for j := 0; j < n2; j += 2 {
		x[j] = Expf(scale * (x[j] - m))
		x[j+1] = Expf(scale * (x[j+1] - m))
		s0 += x[j]
		s1 += x[j+1]
	}

	sum := s0 + s1

	for j := n2; j < len(x); j++ {
		x[j] = Expf(scale * (x[j] - m))
		sum += x[j]
	}

	return sum
}
