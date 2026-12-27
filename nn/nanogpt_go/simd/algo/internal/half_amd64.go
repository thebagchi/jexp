//go:build amd64 && !purego

package internal

// The float16 kernels of the amd64 sets (half.go): the assembly code is in
// half_<set>_amd64.s (half.h, half_amd64.h). The assembly code does HalfBlock values of
// each row a step (HalfChunk for axpyrh); the Go wrappers check the bounds and do the rest
// with the Go code.

// DotRowsHalfAVX512Asm is the assembly part of DotRowsHalfAVX512: len(scores) a multiple
// of 4, len(q) a multiple of HalfBlock. The caller checks the bounds.
//
// Revisions:
//   - 2026-12-27 00:30: initial creation
//
//go:noescape
func DotRowsHalfAVX512Asm(scores []float32, x []uint16, stride int, q []float32)

// AxpyRowsHalfAVX512Asm is the assembly part of AxpyRowsHalfAVX512: len(o) a multiple of
// HalfChunk. The caller checks the bounds.
//
// Revisions:
//   - 2026-12-27 00:30: initial creation
//
//go:noescape
func AxpyRowsHalfAVX512Asm(o []float32, x []uint16, stride int, p []float32)

// EncodeHalfAVX512Asm is the assembly part of EncodeHalfAVX512: the first len(src) values, a
// multiple of HalfBlock. The caller checks the bounds.
//
// Revisions:
//   - 2026-12-26 05:00: initial creation
//
//go:noescape
func EncodeHalfAVX512Asm(dst []uint16, src []float32)

// DotRowsHalfAVX512 is dotrh with AVX-512: the groups of 4 rows and the first values of a
// multiple of HalfBlock in the assembly code, the rest in Go.
//
// Benchmark: BenchmarkDotRowsHalf (avx512).
//
// Revisions:
//   - 2026-12-27 00:30: initial creation
func DotRowsHalfAVX512(scores []float32, x []uint16, stride int, q []float32) {
	var (
		n   = len(q)
		n16 = n &^ (HalfBlock - 1)
		r4  = len(scores) &^ (TileRows - 1)
	)
	CheckHalfRows(x, stride, len(scores), n)

	if n16 == 0 || r4 == 0 {
		DotRowsHalfGo(scores, x, stride, q)

		return
	}

	DotRowsHalfAVX512Asm(scores[:r4], x, stride, q[:n16])
	DotRowsHalfAdd(scores[:r4], x[n16:], stride, q[n16:])

	if r4 < len(scores) {
		DotRowsHalfGo(scores[r4:], x[r4*stride:], stride, q)
	}
}

// AxpyRowsHalfAVX512 is axpyrh with AVX-512: the first values of o of a multiple of HalfChunk
// in the assembly code, the rest in Go.
//
// Benchmark: BenchmarkAxpyRowsHalf (avx512).
//
// Revisions:
//   - 2026-12-27 00:30: initial creation
func AxpyRowsHalfAVX512(o []float32, x []uint16, stride int, p []float32) {
	var (
		n   = len(o)
		n32 = n &^ (HalfChunk - 1)
	)
	CheckHalfRows(x, stride, len(p), n)

	if len(p) == 0 {
		return
	}

	if n32 > 0 {
		AxpyRowsHalfAVX512Asm(o[:n32], x, stride, p)
	}

	AxpyRowsHalfGo(o[n32:], x[n32:], stride, p)
}

// EncodeHalfAVX512 is encodeh with AVX-512.
//
// Benchmark: BenchmarkEncodeHalf (avx512).
//
// Revisions:
//   - 2026-12-26 05:00: initial creation
func EncodeHalfAVX512(dst []uint16, src []float32) {
	var (
		n   = len(src)
		n16 = n &^ (HalfBlock - 1)
	)

	dst = dst[:n]

	if n16 > 0 {
		EncodeHalfAVX512Asm(dst[:n16], src[:n16])
	}

	EncodeHalfGo(dst[n16:], src[n16:])
}

// DotRowsHalfAVX2Asm is the assembly part of DotRowsHalfAVX2: len(scores) a multiple
// of 4, len(q) a multiple of HalfBlock. The caller checks the bounds.
//
// Revisions:
//   - 2026-12-27 00:30: initial creation
//
//go:noescape
func DotRowsHalfAVX2Asm(scores []float32, x []uint16, stride int, q []float32)

// AxpyRowsHalfAVX2Asm is the assembly part of AxpyRowsHalfAVX2: len(o) a multiple of
// HalfChunk. The caller checks the bounds.
//
// Revisions:
//   - 2026-12-27 00:30: initial creation
//
//go:noescape
func AxpyRowsHalfAVX2Asm(o []float32, x []uint16, stride int, p []float32)

// EncodeHalfAVX2Asm is the assembly part of EncodeHalfAVX2: the first len(src) values, a
// multiple of HalfBlock. The caller checks the bounds.
//
// Revisions:
//   - 2026-12-26 05:00: initial creation
//
//go:noescape
func EncodeHalfAVX2Asm(dst []uint16, src []float32)

// DotRowsHalfAVX2 is dotrh with AVX2 and F16C: the groups of 4 rows and the first values of a
// multiple of HalfBlock in the assembly code, the rest in Go.
//
// Benchmark: BenchmarkDotRowsHalf (avx2).
//
// Revisions:
//   - 2026-12-27 00:30: initial creation
func DotRowsHalfAVX2(scores []float32, x []uint16, stride int, q []float32) {
	var (
		n   = len(q)
		n16 = n &^ (HalfBlock - 1)
		r4  = len(scores) &^ (TileRows - 1)
	)
	CheckHalfRows(x, stride, len(scores), n)

	if n16 == 0 || r4 == 0 {
		DotRowsHalfGo(scores, x, stride, q)

		return
	}

	DotRowsHalfAVX2Asm(scores[:r4], x, stride, q[:n16])
	DotRowsHalfAdd(scores[:r4], x[n16:], stride, q[n16:])

	if r4 < len(scores) {
		DotRowsHalfGo(scores[r4:], x[r4*stride:], stride, q)
	}
}

// AxpyRowsHalfAVX2 is axpyrh with AVX2 and F16C: the first values of o of a multiple of HalfChunk
// in the assembly code, the rest in Go.
//
// Benchmark: BenchmarkAxpyRowsHalf (avx2).
//
// Revisions:
//   - 2026-12-27 00:30: initial creation
func AxpyRowsHalfAVX2(o []float32, x []uint16, stride int, p []float32) {
	var (
		n   = len(o)
		n32 = n &^ (HalfChunk - 1)
	)
	CheckHalfRows(x, stride, len(p), n)

	if len(p) == 0 {
		return
	}

	if n32 > 0 {
		AxpyRowsHalfAVX2Asm(o[:n32], x, stride, p)
	}

	AxpyRowsHalfGo(o[n32:], x[n32:], stride, p)
}

// EncodeHalfAVX2 is encodeh with AVX2 and F16C.
//
// Benchmark: BenchmarkEncodeHalf (avx2).
//
// Revisions:
//   - 2026-12-26 05:00: initial creation
func EncodeHalfAVX2(dst []uint16, src []float32) {
	var (
		n   = len(src)
		n16 = n &^ (HalfBlock - 1)
	)

	dst = dst[:n]

	if n16 > 0 {
		EncodeHalfAVX2Asm(dst[:n16], src[:n16])
	}

	EncodeHalfGo(dst[n16:], src[n16:])
}

// DotRowsHalfSSEAsm is the assembly part of DotRowsHalfSSE: len(scores) a multiple
// of 4, len(q) a multiple of HalfBlock. The caller checks the bounds.
//
// Revisions:
//   - 2026-12-27 00:30: initial creation
//
//go:noescape
func DotRowsHalfSSEAsm(scores []float32, x []uint16, stride int, q []float32)

// AxpyRowsHalfSSEAsm is the assembly part of AxpyRowsHalfSSE: len(o) a multiple of
// HalfChunk. The caller checks the bounds.
//
// Revisions:
//   - 2026-12-27 00:30: initial creation
//
//go:noescape
func AxpyRowsHalfSSEAsm(o []float32, x []uint16, stride int, p []float32)

// EncodeHalfSSEAsm is the assembly part of EncodeHalfSSE: the first len(src) values, a
// multiple of HalfBlock. The caller checks the bounds.
//
// Revisions:
//   - 2026-12-26 05:00: initial creation
//
//go:noescape
func EncodeHalfSSEAsm(dst []uint16, src []float32)

// DotRowsHalfSSE is dotrh with SSE2: the groups of 4 rows and the first values of a
// multiple of HalfBlock in the assembly code, the rest in Go.
//
// Benchmark: BenchmarkDotRowsHalf (sse).
//
// Revisions:
//   - 2026-12-27 00:30: initial creation
func DotRowsHalfSSE(scores []float32, x []uint16, stride int, q []float32) {
	var (
		n   = len(q)
		n16 = n &^ (HalfBlock - 1)
		r4  = len(scores) &^ (TileRows - 1)
	)
	CheckHalfRows(x, stride, len(scores), n)

	if n16 == 0 || r4 == 0 {
		DotRowsHalfGo(scores, x, stride, q)

		return
	}

	DotRowsHalfSSEAsm(scores[:r4], x, stride, q[:n16])
	DotRowsHalfAdd(scores[:r4], x[n16:], stride, q[n16:])

	if r4 < len(scores) {
		DotRowsHalfGo(scores[r4:], x[r4*stride:], stride, q)
	}
}

// AxpyRowsHalfSSE is axpyrh with SSE2: the first values of o of a multiple of HalfChunk
// in the assembly code, the rest in Go.
//
// Benchmark: BenchmarkAxpyRowsHalf (sse).
//
// Revisions:
//   - 2026-12-27 00:30: initial creation
func AxpyRowsHalfSSE(o []float32, x []uint16, stride int, p []float32) {
	var (
		n   = len(o)
		n32 = n &^ (HalfChunk - 1)
	)
	CheckHalfRows(x, stride, len(p), n)

	if len(p) == 0 {
		return
	}

	if n32 > 0 {
		AxpyRowsHalfSSEAsm(o[:n32], x, stride, p)
	}

	AxpyRowsHalfGo(o[n32:], x[n32:], stride, p)
}

// EncodeHalfSSE is encodeh with SSE2.
//
// Benchmark: BenchmarkEncodeHalf (sse).
//
// Revisions:
//   - 2026-12-26 05:00: initial creation
func EncodeHalfSSE(dst []uint16, src []float32) {
	var (
		n   = len(src)
		n16 = n &^ (HalfBlock - 1)
	)

	dst = dst[:n]

	if n16 > 0 {
		EncodeHalfSSEAsm(dst[:n16], src[:n16])
	}

	EncodeHalfGo(dst[n16:], src[n16:])
}
