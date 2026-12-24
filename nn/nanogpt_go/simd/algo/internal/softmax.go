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

// SoftmaxGradGo sets dp[j] = p[j] * (dp[j] - dot) * scale, with dot the sum of p[j] *
// dp[j] (the gradient of the scores of a softmax row with the weights p, from the
// gradient dp of the weights). len(p) must be len(dp).
//
// Benchmark: BenchmarkSoftmaxGrad.
//
// Revisions:
//   - 2026-12-24 07:15: initial creation
func SoftmaxGradGo(dp, p []float32, scale float32) {
	var s0, s1 float32

	p = p[:len(dp)]
	n2 := len(dp) &^ 1

	for j := 0; j < n2; j += 2 {
		s0 += p[j] * dp[j]
		s1 += p[j+1] * dp[j+1]
	}

	dot := s0 + s1

	for j := n2; j < len(dp); j++ {
		dot += p[j] * dp[j]
	}

	for j, v := range p {
		dp[j] = v * (dp[j] - dot) * scale
	}
}
