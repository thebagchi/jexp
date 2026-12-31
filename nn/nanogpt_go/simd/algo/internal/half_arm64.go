//go:build arm64 && !purego

package internal

// The float16 kernels of the neon set (half.go). The assembly code is in half_arm64.s: it
// changes 8 halves into 8 floats with FCVTL and FCVTL2, and 8 floats into 8 halves with
// FCVTN and FCVTN2 (round to the nearest, ties to even). DecodeBF16NEONAsm puts each
// bfloat16 value into the high half of a float32 with ZIP1 and ZIP2.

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
//   - 2026-12-31 10:31: tells if a value was NaN (its half keeps the payload)
//
//go:noescape
func EncodeHalfNEONAsm(dst []uint16, src []float32) bool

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
//   - 2026-12-31 10:31: a NaN gives sign | 0x7e00 (PlainNaNs after a NaN flag)
func EncodeHalfNEON(dst []uint16, src []float32) {
	var (
		n  = len(src)
		n8 = n &^ (SimdBlock - 1)
	)

	dst = dst[:n]

	if n8 > 0 && EncodeHalfNEONAsm(dst[:n8], src[:n8]) {
		PlainNaNs(dst[:n8])
	}

	EncodeHalfGo(dst[n8:], src[n8:])
}

// DecodeHalfNEONAsm is the assembly part of DecodeHalfNEON: len(dst) a multiple of
// HalfBlock. The caller checks the bounds.
//
// Revisions:
//   - 2026-12-30 18:31: initial creation
//
//go:noescape
func DecodeHalfNEONAsm(dst []float32, src []byte)

// DecodeHalfNEON is decodeh with NEON: the first values of a multiple of HalfBlock in the
// assembly code, the rest in Go.
//
// Benchmark: BenchmarkDecodeHalf (neon).
//
// Revisions:
//   - 2026-12-30 18:31: initial creation
func DecodeHalfNEON(dst []float32, src []byte) {
	var (
		n   = len(dst)
		n16 = n &^ (HalfBlock - 1)
	)

	src = src[:HalfBytes*n]

	if n16 > 0 {
		DecodeHalfNEONAsm(dst[:n16], src[:HalfBytes*n16])
	}

	DecodeHalfGo(dst[n16:], src[HalfBytes*n16:])
}

// DecodeBF16NEONAsm is the assembly part of DecodeBF16NEON: len(dst) a multiple of
// HalfBlock. The caller checks the bounds.
//
// Revisions:
//   - 2026-12-30 18:31: initial creation
//
//go:noescape
func DecodeBF16NEONAsm(dst []float32, src []byte)

// DecodeBF16NEON is decodeb with NEON: the first values of a multiple of HalfBlock in the
// assembly code, the rest in Go.
//
// Benchmark: BenchmarkDecodeBF16 (neon).
//
// Revisions:
//   - 2026-12-30 18:31: initial creation
func DecodeBF16NEON(dst []float32, src []byte) {
	var (
		n   = len(dst)
		n16 = n &^ (HalfBlock - 1)
	)

	src = src[:HalfBytes*n]

	if n16 > 0 {
		DecodeBF16NEONAsm(dst[:n16], src[:HalfBytes*n16])
	}

	DecodeBF16Go(dst[n16:], src[HalfBytes*n16:])
}

// DecodeFloat32NEONAsm is the assembly part of DecodeFloat32NEON: len(dst) a
// multiple of HalfChunk. The caller checks the bounds.
//
// Revisions:
//   - 2026-12-30 18:52: initial creation
//
//go:noescape
func DecodeFloat32NEONAsm(dst []float32, src []byte)

// DecodeFloat32NEON is decodef with NEON: the first values of a multiple of HalfChunk
// in the assembly code, the rest in Go.
//
// Benchmark: BenchmarkDecodeFloat32 (neon).
//
// Revisions:
//   - 2026-12-30 18:52: initial creation
func DecodeFloat32NEON(dst []float32, src []byte) {
	var (
		n   = len(dst)
		n32 = n &^ (HalfChunk - 1)
	)

	src = src[:BytesPerFloat*n]

	if n32 > 0 {
		DecodeFloat32NEONAsm(dst[:n32], src[:BytesPerFloat*n32])
	}

	DecodeFloat32Go(dst[n32:], src[BytesPerFloat*n32:])
}

// EncodeFloat32NEONAsm is the assembly part of EncodeFloat32NEON: len(src) a
// multiple of HalfChunk. The caller checks the bounds.
//
// Revisions:
//   - 2026-12-30 21:30: initial creation
//
//go:noescape
func EncodeFloat32NEONAsm(dst []byte, src []float32)

// EncodeFloat32NEON is encodef with NEON: the first values of a multiple of HalfChunk
// in the assembly code, the rest in Go.
//
// Benchmark: BenchmarkEncodeFloat32 (neon).
//
// Revisions:
//   - 2026-12-30 21:30: initial creation
func EncodeFloat32NEON(dst []byte, src []float32) {
	var (
		n   = len(src)
		n32 = n &^ (HalfChunk - 1)
	)

	dst = dst[:BytesPerFloat*n]

	if n32 > 0 {
		EncodeFloat32NEONAsm(dst[:BytesPerFloat*n32], src[:n32])
	}

	EncodeFloat32Go(dst[BytesPerFloat*n32:], src[n32:])
}
