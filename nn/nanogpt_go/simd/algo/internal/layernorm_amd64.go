//go:build amd64 && !purego

package internal

// The layernorm of the avx512, avx2 and sse sets, one source (layernorm.h) for 16, 8 and 4
// lanes. A step is two registers; the mean and the variance need the whole row, thus a
// row that is not a multiple of a step goes to the next set: avx512 (32 floats) to avx2,
// avx2 (16 floats) to sse, sse (8 floats) to Go. The sums are float32 sums of the lanes,
// as NEON.

// NormLanesAVX512, NormLanesAVX2 and NormLanesSSE are the numbers of floats in one step of
// the kernels.
//
// Revisions:
//   - 2026-12-25 13:30: initial creation
const (
	NormLanesAVX512 = 32
	NormLanesAVX2   = 16
	NormLanesSSE    = 8
)

// NormForwardAVX512Asm is the assembly part of NormForwardAVX512: a row of a multiple of
// 32 floats. The caller checks the bounds.
//
// Benchmark: BenchmarkNormForward.
//
// Revisions:
//   - 2026-12-25 13:30: initial creation
//
//go:noescape
func NormForwardAVX512Asm(a *NormArgs)

// NormBackwardAVX512Asm is the assembly part of NormBackwardAVX512: a row of a multiple
// of 32 floats. The caller checks the bounds.
//
// Benchmark: BenchmarkNormBackward.
//
// Revisions:
//   - 2026-12-25 13:30: initial creation
//
//go:noescape
func NormBackwardAVX512Asm(a *NormArgs)

// NormForwardAVX2Asm is the assembly part of NormForwardAVX2: a row of a multiple of 16
// floats. The caller checks the bounds.
//
// Benchmark: BenchmarkNormForward.
//
// Revisions:
//   - 2026-12-25 13:30: initial creation
//
//go:noescape
func NormForwardAVX2Asm(a *NormArgs)

// NormBackwardAVX2Asm is the assembly part of NormBackwardAVX2: a row of a multiple of 16
// floats. The caller checks the bounds.
//
// Benchmark: BenchmarkNormBackward.
//
// Revisions:
//   - 2026-12-25 13:30: initial creation
//
//go:noescape
func NormBackwardAVX2Asm(a *NormArgs)

// NormForwardSSEAsm is the assembly part of NormForwardSSE: a row of a multiple of 8
// floats. The caller checks the bounds.
//
// Benchmark: BenchmarkNormForward.
//
// Revisions:
//   - 2026-12-25 13:30: initial creation
//
//go:noescape
func NormForwardSSEAsm(a *NormArgs)

// NormBackwardSSEAsm is the assembly part of NormBackwardSSE: a row of a multiple of 8
// floats. The caller checks the bounds.
//
// Benchmark: BenchmarkNormBackward.
//
// Revisions:
//   - 2026-12-25 13:30: initial creation
//
//go:noescape
func NormBackwardSSEAsm(a *NormArgs)

// NormSteps tells if the row of a is not empty and a multiple of lanes floats: the rows
// of the assembly kernels.
//
// Revisions:
//   - 2026-12-25 13:30: initial creation
func NormSteps(a *NormArgs, lanes int) bool {
	n := len(a.x)

	return n > 0 && n%lanes == 0
}

// NormForwardBounds panics if out, w or b (when it is not empty) is shorter than x.
//
// Revisions:
//   - 2026-12-25 13:30: initial creation
func NormForwardBounds(a *NormArgs) {
	n := len(a.x)
	_ = a.out[n-1]
	_ = a.w[n-1]

	if len(a.b) > 0 {
		_ = a.b[n-1]
	}
}

// NormBackwardBounds panics if dout, dinp, w, dw or db is shorter than x.
//
// Revisions:
//   - 2026-12-25 13:30: initial creation
func NormBackwardBounds(a *NormArgs) {
	n := len(a.x)
	_ = a.dout[n-1]
	_ = a.dinp[n-1]
	_ = a.w[n-1]
	_ = a.dw[n-1]
	_ = a.db[n-1]
}

// NormForwardAVX512 is NormForwardGo with AVX-512 for rows of a multiple of 32 floats
// (else NormForwardAVX2).
//
// Revisions:
//   - 2026-12-25 13:30: initial creation
func NormForwardAVX512(a *NormArgs) {
	if !NormSteps(a, NormLanesAVX512) {
		NormForwardAVX2(a)

		return
	}

	NormForwardBounds(a)
	NormForwardAVX512Asm(a)
}

// NormBackwardAVX512 is NormBackwardGo with AVX-512 for rows of a multiple of 32 floats
// (else NormBackwardAVX2).
//
// Revisions:
//   - 2026-12-25 13:30: initial creation
func NormBackwardAVX512(a *NormArgs) {
	if !NormSteps(a, NormLanesAVX512) {
		NormBackwardAVX2(a)

		return
	}

	NormBackwardBounds(a)
	NormBackwardAVX512Asm(a)
}

// NormForwardAVX2 is NormForwardGo with AVX2 for rows of a multiple of 16 floats (else
// NormForwardSSE).
//
// Revisions:
//   - 2026-12-25 13:30: initial creation
func NormForwardAVX2(a *NormArgs) {
	if !NormSteps(a, NormLanesAVX2) {
		NormForwardSSE(a)

		return
	}

	NormForwardBounds(a)
	NormForwardAVX2Asm(a)
}

// NormBackwardAVX2 is NormBackwardGo with AVX2 for rows of a multiple of 16 floats (else
// NormBackwardSSE).
//
// Revisions:
//   - 2026-12-25 13:30: initial creation
func NormBackwardAVX2(a *NormArgs) {
	if !NormSteps(a, NormLanesAVX2) {
		NormBackwardSSE(a)

		return
	}

	NormBackwardBounds(a)
	NormBackwardAVX2Asm(a)
}

// NormForwardSSE is NormForwardGo with SSE2 for rows of a multiple of 8 floats (else
// NormForwardGo).
//
// Revisions:
//   - 2026-12-25 13:30: initial creation
func NormForwardSSE(a *NormArgs) {
	if !NormSteps(a, NormLanesSSE) {
		NormForwardGo(a)

		return
	}

	NormForwardBounds(a)
	NormForwardSSEAsm(a)
}

// NormBackwardSSE is NormBackwardGo with SSE2 for rows of a multiple of 8 floats (else
// NormBackwardGo).
//
// Revisions:
//   - 2026-12-25 13:30: initial creation
func NormBackwardSSE(a *NormArgs) {
	if !NormSteps(a, NormLanesSSE) {
		NormBackwardGo(a)

		return
	}

	NormBackwardBounds(a)
	NormBackwardSSEAsm(a)
}
