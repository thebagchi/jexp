//go:build amd64 && !purego

package internal

// The softmax exp of the avx512, avx2 and sse sets, one source (expsum.h) for 16, 8 and 4
// lanes, as the GELU (gelu_amd64.go): avx512 does 16 floats a step, then the rest as
// avx2; avx2 does 8 floats a step, then one SSE step of 4 floats, then the last 0 to 3
// floats in Go; sse does 4 floats a step, then the rest in Go.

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
