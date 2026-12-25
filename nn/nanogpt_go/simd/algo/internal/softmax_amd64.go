//go:build amd64 && !purego

package internal

// The softmax exp of the avx512, avx2 and sse sets, one source (expsum.h) for 16, 8 and 4
// lanes, as the GELU (gelu_amd64.go): avx512 does 16 floats a step, then the rest as
// avx2; avx2 does 8 floats a step, then one SSE step of 4 floats, then the last 0 to 3
// floats in Go; sse does 4 floats a step, then the rest in Go.
//
// The SoftmaxGrad of the avx512, avx2 and sse sets, one source (softgrad.h) for 16, 8 and
// 4 lanes: the dot needs the whole row, thus the tail of the row (less than one register)
// is in Go, as for NEON.

// ExpSumLanesAVX512, ExpSumLanesAVX2 and ExpSumLanesSSE are the numbers of floats in one
// step of the kernels.
//
// Revisions:
//   - 2026-12-24 14:30: initial creation
//   - 2026-12-25 12:30: the avx512 set (lanes_avx512_amd64.h)
const (
	ExpSumLanesAVX512 = 16
	ExpSumLanesAVX2   = 8
	ExpSumLanesSSE    = 4
)

// ExpSumAVX512Asm is the assembly part of ExpSumAVX512: len(x) floats, a multiple of 16,
// all at most m. The caller checks the length.
//
// Revisions:
//   - 2026-12-25 12:30: initial creation
//
//go:noescape
func ExpSumAVX512Asm(x []float32, m, scale float32) float32

// ExpSumAVX2Asm is the assembly part of ExpSumAVX2: len(x) floats, a multiple of 8, all at
// most m. The caller checks the length.
//
// Revisions:
//   - 2026-12-24 14:30: initial creation
//
//go:noescape
func ExpSumAVX2Asm(x []float32, m, scale float32) float32

// ExpSumSSEAsm is the assembly part of ExpSumSSE: len(x) floats, a multiple of 4, all at
// most m. The caller checks the length.
//
// Revisions:
//   - 2026-12-24 14:30: initial creation
//
//go:noescape
func ExpSumSSEAsm(x []float32, m, scale float32) float32

// ExpSumAVX512 is ExpSumGo with AVX-512 for x[j] <= m and scale > 0 (the softmax), then
// AVX2, SSE and Go for the rest.
//
// Benchmark: BenchmarkExpSum.
//
// Revisions:
//   - 2026-12-25 12:30: initial creation
func ExpSumAVX512(x []float32, m, scale float32) float32 {
	n16 := len(x) &^ (ExpSumLanesAVX512 - 1)

	var sum float32
	if n16 > 0 {
		sum = ExpSumAVX512Asm(x[:n16], m, scale)
	}

	return sum + ExpSumAVX2(x[n16:], m, scale)
}

// ExpSumAVX2 is ExpSumGo with AVX2 for x[j] <= m and scale > 0 (the softmax), then SSE
// and Go for the rest.
//
// Benchmark: BenchmarkExpSum.
//
// Revisions:
//   - 2026-12-24 14:30: initial creation
func ExpSumAVX2(x []float32, m, scale float32) float32 {
	n8 := len(x) &^ (ExpSumLanesAVX2 - 1)

	var sum float32
	if n8 > 0 {
		sum = ExpSumAVX2Asm(x[:n8], m, scale)
	}

	return sum + ExpSumSSE(x[n8:], m, scale)
}

// ExpSumSSE is ExpSumGo with SSE2 for x[j] <= m and scale > 0 (the softmax), then Go for
// the rest. SSE2 has no FMA: the exp rounds twice in each FMA step.
//
// Benchmark: BenchmarkExpSum.
//
// Revisions:
//   - 2026-12-24 14:30: initial creation
func ExpSumSSE(x []float32, m, scale float32) float32 {
	n4 := len(x) &^ (ExpSumLanesSSE - 1)

	var sum float32
	if n4 > 0 {
		sum = ExpSumSSEAsm(x[:n4], m, scale)
	}

	return sum + ExpSumGo(x[n4:], m, scale)
}

// SoftGradLanesAVX512, SoftGradLanesAVX2 and SoftGradLanesSSE are the numbers of floats
// in one register of the SoftmaxGrad kernels (softgrad.h).
//
// Revisions:
//   - 2026-12-25 14:00: initial creation
const (
	SoftGradLanesAVX512 = 16
	SoftGradLanesAVX2   = 8
	SoftGradLanesSSE    = 4
)

// SoftmaxGradAVX512Asm is the assembly part of SoftmaxGradAVX512: len(dp) floats, a
// multiple of 16 and not 0, and len(p) the same; dot is the sum of p[j] * dp[j] of the
// other values of the row. It gives the dot of the whole row.
//
// Benchmark: BenchmarkSoftmaxGrad.
//
// Revisions:
//   - 2026-12-25 14:00: initial creation
//
//go:noescape
func SoftmaxGradAVX512Asm(dp, p []float32, dot, scale float32) float32

// SoftmaxGradAVX2Asm is the assembly part of SoftmaxGradAVX2: len(dp) floats, a multiple
// of 8 and not 0, and len(p) the same; dot is the sum of p[j] * dp[j] of the other values
// of the row. It gives the dot of the whole row.
//
// Benchmark: BenchmarkSoftmaxGrad.
//
// Revisions:
//   - 2026-12-25 14:00: initial creation
//
//go:noescape
func SoftmaxGradAVX2Asm(dp, p []float32, dot, scale float32) float32

// SoftmaxGradSSEAsm is the assembly part of SoftmaxGradSSE: len(dp) floats, a multiple of
// 4 and not 0, and len(p) the same; dot is the sum of p[j] * dp[j] of the other values of
// the row. It gives the dot of the whole row.
//
// Benchmark: BenchmarkSoftmaxGrad.
//
// Revisions:
//   - 2026-12-25 14:00: initial creation
//
//go:noescape
func SoftmaxGradSSEAsm(dp, p []float32, dot, scale float32) float32

// SoftGradDot gives the sum of p[j] * dp[j] (the tail of a row of the SoftmaxGrad
// kernels). len(p) must be len(dp).
//
// Benchmark: BenchmarkSoftmaxGrad.
//
// Revisions:
//   - 2026-12-25 14:00: initial creation
func SoftGradDot(dp, p []float32) float32 {
	var dot float32

	p = p[:len(dp)]

	for j, v := range dp {
		dot += p[j] * v
	}

	return dot
}

// SoftGradSet sets dp[j] = p[j] * (dp[j] - dot) * scale (the tail of a row of the
// SoftmaxGrad kernels). len(p) must be len(dp).
//
// Benchmark: BenchmarkSoftmaxGrad.
//
// Revisions:
//   - 2026-12-25 14:00: initial creation
func SoftGradSet(dp, p []float32, dot, scale float32) {
	p = p[:len(dp)]

	for j, v := range dp {
		dp[j] = p[j] * (v - dot) * scale
	}
}

// SoftmaxGradAVX512 is SoftmaxGradGo with AVX-512: 64 floats a step for the dot (4
// accumulators), then 16 a step, then 16 a step for dp. The tail of the row (len % 16)
// is in Go.
//
// Revisions:
//   - 2026-12-25 14:00: initial creation
func SoftmaxGradAVX512(dp, p []float32, scale float32) {
	var (
		n   = len(dp)
		n16 = n &^ (SoftGradLanesAVX512 - 1)
	)

	p = p[:n]
	dot := SoftGradDot(dp[n16:], p[n16:])

	if n16 > 0 {
		dot = SoftmaxGradAVX512Asm(dp[:n16], p[:n16], dot, scale)
	}

	SoftGradSet(dp[n16:], p[n16:], dot, scale)
}

// SoftmaxGradAVX2 is SoftmaxGradGo with AVX2: 32 floats a step for the dot (4
// accumulators), then 8 a step, then 8 a step for dp. The tail of the row (len % 8) is in
// Go.
//
// Revisions:
//   - 2026-12-25 14:00: initial creation
func SoftmaxGradAVX2(dp, p []float32, scale float32) {
	var (
		n  = len(dp)
		n8 = n &^ (SoftGradLanesAVX2 - 1)
	)

	p = p[:n]
	dot := SoftGradDot(dp[n8:], p[n8:])

	if n8 > 0 {
		dot = SoftmaxGradAVX2Asm(dp[:n8], p[:n8], dot, scale)
	}

	SoftGradSet(dp[n8:], p[n8:], dot, scale)
}

// SoftmaxGradSSE is SoftmaxGradGo with SSE2: 16 floats a step for the dot (4
// accumulators), then 4 a step, then 4 a step for dp. The tail of the row (len % 4) is in
// Go. SSE2 has no FMA: each product rounds before the sum.
//
// Revisions:
//   - 2026-12-25 14:00: initial creation
func SoftmaxGradSSE(dp, p []float32, scale float32) {
	var (
		n  = len(dp)
		n4 = n &^ (SoftGradLanesSSE - 1)
	)

	p = p[:n]
	dot := SoftGradDot(dp[n4:], p[n4:])

	if n4 > 0 {
		dot = SoftmaxGradSSEAsm(dp[:n4], p[:n4], dot, scale)
	}

	SoftGradSet(dp[n4:], p[n4:], dot, scale)
}
