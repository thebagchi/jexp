//go:build arm64 && !purego

package internal

// The float16 kernels of the neon set (half.go). The assembly code is in half_arm64.s: it
// changes 8 halves into 8 floats with FCVTL and FCVTL2, and 8 floats into 8 halves with
// FCVTN and FCVTN2 (round to the nearest, ties to even).

// DotRowsHalfNEONAsm is the assembly part of DotRowsHalfNEON: len(scores) a multiple of
// 4, len(q) a multiple of 8. The caller checks the bounds.
//
// Revisions:
//   - 2026-12-27 00:30: initial creation
//
//go:noescape
func DotRowsHalfNEONAsm(scores []float32, x []uint16, stride int, q []float32)

// AxpyRowsHalfNEONAsm is the assembly part of AxpyRowsHalfNEON: len(o) a multiple of
// HalfChunkNEON. The caller checks the bounds.
//
// Revisions:
//   - 2026-12-27 00:30: initial creation
//
//go:noescape
func AxpyRowsHalfNEONAsm(o []float32, x []uint16, stride int, p []float32)

// EncodeHalfNEONAsm is the assembly part of EncodeHalfNEON: the first len(src) values, a
// multiple of 8. The caller checks the bounds.
//
// Revisions:
//   - 2026-12-26 05:00: initial creation
//
//go:noescape
func EncodeHalfNEONAsm(dst []uint16, src []float32)

// DotRowsHalfNEON is dotrh with NEON: the groups of 4 rows and the first values of a
// multiple of 8 in the assembly code, the rest in Go.
//
// Benchmark: BenchmarkDotRowsHalf (neon).
//
// Revisions:
//   - 2026-12-27 00:30: initial creation
func DotRowsHalfNEON(scores []float32, x []uint16, stride int, q []float32) {
	var (
		n  = len(q)
		n8 = n &^ (SimdBlock - 1)
		r4 = len(scores) &^ (TileRows - 1)
	)
	CheckHalfRows(x, stride, len(scores), n)

	if n8 == 0 || r4 == 0 {
		DotRowsHalfGo(scores, x, stride, q)

		return
	}

	DotRowsHalfNEONAsm(scores[:r4], x, stride, q[:n8])
	DotRowsHalfAdd(scores[:r4], x[n8:], stride, q[n8:])

	if r4 < len(scores) {
		DotRowsHalfGo(scores[r4:], x[r4*stride:], stride, q)
	}
}

// AxpyRowsHalfNEON is axpyrh with NEON: the first values of o of a multiple of
// HalfChunkNEON in the assembly code, the rest in Go.
//
// Benchmark: BenchmarkAxpyRowsHalf (neon).
//
// Revisions:
//   - 2026-12-27 00:30: initial creation
func AxpyRowsHalfNEON(o []float32, x []uint16, stride int, p []float32) {
	var (
		n   = len(o)
		n64 = n &^ (HalfChunkNEON - 1)
	)
	CheckHalfRows(x, stride, len(p), n)

	if len(p) == 0 {
		return
	}

	if n64 > 0 {
		AxpyRowsHalfNEONAsm(o[:n64], x, stride, p)
	}

	AxpyRowsHalfGo(o[n64:], x[n64:], stride, p)
}

// EncodeHalfNEON is encodeh with NEON.
//
// Benchmark: BenchmarkEncodeHalf (neon).
//
// Revisions:
//   - 2026-12-26 05:00: initial creation
func EncodeHalfNEON(dst []uint16, src []float32) {
	var (
		n  = len(src)
		n8 = n &^ (SimdBlock - 1)
	)

	dst = dst[:n]

	if n8 > 0 {
		EncodeHalfNEONAsm(dst[:n8], src[:n8])
	}

	EncodeHalfGo(dst[n8:], src[n8:])
}
