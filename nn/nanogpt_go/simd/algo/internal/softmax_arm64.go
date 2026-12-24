//go:build arm64 && !purego

package internal

// ExpSumLanes is the number of floats in one step of ExpSumNEONAsm.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
const (
	ExpSumLanes = 4
)

// ExpSumNEONAsm is the assembly part of ExpSumNEON: len(x) floats, a multiple of 4, all
// at most m. The caller checks the length.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
//
//go:noescape
func ExpSumNEONAsm(x []float32, m, scale float32) float32

// ExpSumNEON is ExpSumGo with NEON for x[j] <= m and scale > 0 (the softmax): 4 floats a
// step, with the method of Expf.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func ExpSumNEON(x []float32, m, scale float32) float32 {
	n4 := len(x) &^ (ExpSumLanes - 1)

	var sum float32
	if n4 > 0 {
		sum = ExpSumNEONAsm(x[:n4], m, scale)
	}

	return sum + ExpSumGo(x[n4:], m, scale)
}

// SoftmaxGradNEONAsm is the assembly part of SoftmaxGradNEON: len(dp) floats, a multiple
// of 4, and len(p) the same; dot is the sum of p[j] * dp[j] of the other values of the row.
// It gives the dot of the whole row.
//
// Revisions:
//   - 2026-12-24 07:15: initial creation
//
//go:noescape
func SoftmaxGradNEONAsm(dp, p []float32, dot, scale float32) float32

// SoftmaxGradNEON is SoftmaxGradGo with NEON: 16 floats a step for the dot (4
// accumulators), then 4 a step for dp. The tail of the row (len % 4) is in Go.
//
// Benchmark: BenchmarkSoftmaxGrad.
//
// Revisions:
//   - 2026-12-24 07:15: initial creation
func SoftmaxGradNEON(dp, p []float32, scale float32) {
	var (
		n4  = len(dp) &^ (ExpSumLanes - 1)
		dot float32
	)

	p = p[:len(dp)]

	for j := n4; j < len(dp); j++ {
		dot += p[j] * dp[j]
	}

	if n4 > 0 {
		dot = SoftmaxGradNEONAsm(dp[:n4], p[:n4], dot, scale)
	}

	for j := n4; j < len(dp); j++ {
		dp[j] = p[j] * (dp[j] - dot) * scale
	}
}
