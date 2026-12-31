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
//   - 2026-12-31 10:31: tells if a value was NaN (its half keeps the payload)
//
//go:noescape
func EncodeHalfAVX512Asm(dst []uint16, src []float32) bool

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
//   - 2026-12-31 10:31: a NaN gives sign | 0x7e00 (PlainNaNs after a NaN flag)
func EncodeHalfAVX512(dst []uint16, src []float32) {
	var (
		n   = len(src)
		n16 = n &^ (HalfBlock - 1)
	)

	dst = dst[:n]

	if n16 > 0 && EncodeHalfAVX512Asm(dst[:n16], src[:n16]) {
		PlainNaNs(dst[:n16])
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
//   - 2026-12-31 10:31: tells if a value was NaN (its half keeps the payload)
//
//go:noescape
func EncodeHalfAVX2Asm(dst []uint16, src []float32) bool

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
//   - 2026-12-31 10:31: a NaN gives sign | 0x7e00 (PlainNaNs after a NaN flag)
func EncodeHalfAVX2(dst []uint16, src []float32) {
	var (
		n   = len(src)
		n16 = n &^ (HalfBlock - 1)
	)

	dst = dst[:n]

	if n16 > 0 && EncodeHalfAVX2Asm(dst[:n16], src[:n16]) {
		PlainNaNs(dst[:n16])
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
//   - 2026-12-31 10:31: tells if a value was NaN (its half keeps the payload)
//
//go:noescape
func EncodeHalfSSEAsm(dst []uint16, src []float32) bool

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
//   - 2026-12-31 10:31: a NaN gives sign | 0x7e00 (PlainNaNs after a NaN flag)
func EncodeHalfSSE(dst []uint16, src []float32) {
	var (
		n   = len(src)
		n16 = n &^ (HalfBlock - 1)
	)

	dst = dst[:n]

	if n16 > 0 && EncodeHalfSSEAsm(dst[:n16], src[:n16]) {
		PlainNaNs(dst[:n16])
	}

	EncodeHalfGo(dst[n16:], src[n16:])
}

// DecodeHalfAVX512Asm is the assembly part of DecodeHalfAVX512: len(dst) a multiple of
// HalfBlock. The caller checks the bounds.
//
// Revisions:
//   - 2026-12-30 18:31: initial creation
//
//go:noescape
func DecodeHalfAVX512Asm(dst []float32, src []byte)

// DecodeHalfAVX512 is decodeh with AVX-512: the first values of a multiple of HalfBlock in the
// assembly code, the rest in Go.
//
// Benchmark: BenchmarkDecodeHalf (avx512).
//
// Revisions:
//   - 2026-12-30 18:31: initial creation
func DecodeHalfAVX512(dst []float32, src []byte) {
	var (
		n   = len(dst)
		n16 = n &^ (HalfBlock - 1)
	)

	src = src[:HalfBytes*n]

	if n16 > 0 {
		DecodeHalfAVX512Asm(dst[:n16], src[:HalfBytes*n16])
	}

	DecodeHalfGo(dst[n16:], src[HalfBytes*n16:])
}

// DecodeBF16AVX512Asm is the assembly part of DecodeBF16AVX512: len(dst) a multiple of
// HalfBlock. The caller checks the bounds.
//
// Revisions:
//   - 2026-12-30 18:31: initial creation
//
//go:noescape
func DecodeBF16AVX512Asm(dst []float32, src []byte)

// DecodeBF16AVX512 is decodeb with AVX-512: the first values of a multiple of HalfBlock in the
// assembly code, the rest in Go.
//
// Benchmark: BenchmarkDecodeBF16 (avx512).
//
// Revisions:
//   - 2026-12-30 18:31: initial creation
func DecodeBF16AVX512(dst []float32, src []byte) {
	var (
		n   = len(dst)
		n16 = n &^ (HalfBlock - 1)
	)

	src = src[:HalfBytes*n]

	if n16 > 0 {
		DecodeBF16AVX512Asm(dst[:n16], src[:HalfBytes*n16])
	}

	DecodeBF16Go(dst[n16:], src[HalfBytes*n16:])
}

// DecodeHalfAVX2Asm is the assembly part of DecodeHalfAVX2: len(dst) a multiple of
// HalfBlock. The caller checks the bounds.
//
// Revisions:
//   - 2026-12-30 18:31: initial creation
//
//go:noescape
func DecodeHalfAVX2Asm(dst []float32, src []byte)

// DecodeHalfAVX2 is decodeh with AVX2 (F16C): the first values of a multiple of HalfBlock in the
// assembly code, the rest in Go.
//
// Benchmark: BenchmarkDecodeHalf (avx2).
//
// Revisions:
//   - 2026-12-30 18:31: initial creation
func DecodeHalfAVX2(dst []float32, src []byte) {
	var (
		n   = len(dst)
		n16 = n &^ (HalfBlock - 1)
	)

	src = src[:HalfBytes*n]

	if n16 > 0 {
		DecodeHalfAVX2Asm(dst[:n16], src[:HalfBytes*n16])
	}

	DecodeHalfGo(dst[n16:], src[HalfBytes*n16:])
}

// DecodeBF16AVX2Asm is the assembly part of DecodeBF16AVX2: len(dst) a multiple of
// HalfBlock. The caller checks the bounds.
//
// Revisions:
//   - 2026-12-30 18:31: initial creation
//
//go:noescape
func DecodeBF16AVX2Asm(dst []float32, src []byte)

// DecodeBF16AVX2 is decodeb with AVX2 (F16C): the first values of a multiple of HalfBlock in the
// assembly code, the rest in Go.
//
// Benchmark: BenchmarkDecodeBF16 (avx2).
//
// Revisions:
//   - 2026-12-30 18:31: initial creation
func DecodeBF16AVX2(dst []float32, src []byte) {
	var (
		n   = len(dst)
		n16 = n &^ (HalfBlock - 1)
	)

	src = src[:HalfBytes*n]

	if n16 > 0 {
		DecodeBF16AVX2Asm(dst[:n16], src[:HalfBytes*n16])
	}

	DecodeBF16Go(dst[n16:], src[HalfBytes*n16:])
}

// DecodeHalfSSEAsm is the assembly part of DecodeHalfSSE: len(dst) a multiple of
// HalfBlock. The caller checks the bounds.
//
// Revisions:
//   - 2026-12-30 18:31: initial creation
//
//go:noescape
func DecodeHalfSSEAsm(dst []float32, src []byte)

// DecodeHalfSSE is decodeh with SSE2: the first values of a multiple of HalfBlock in the
// assembly code, the rest in Go.
//
// Benchmark: BenchmarkDecodeHalf (sse).
//
// Revisions:
//   - 2026-12-30 18:31: initial creation
func DecodeHalfSSE(dst []float32, src []byte) {
	var (
		n   = len(dst)
		n16 = n &^ (HalfBlock - 1)
	)

	src = src[:HalfBytes*n]

	if n16 > 0 {
		DecodeHalfSSEAsm(dst[:n16], src[:HalfBytes*n16])
	}

	DecodeHalfGo(dst[n16:], src[HalfBytes*n16:])
}

// DecodeBF16SSEAsm is the assembly part of DecodeBF16SSE: len(dst) a multiple of
// HalfBlock. The caller checks the bounds.
//
// Revisions:
//   - 2026-12-30 18:31: initial creation
//
//go:noescape
func DecodeBF16SSEAsm(dst []float32, src []byte)

// DecodeBF16SSE is decodeb with SSE2: the first values of a multiple of HalfBlock in the
// assembly code, the rest in Go.
//
// Benchmark: BenchmarkDecodeBF16 (sse).
//
// Revisions:
//   - 2026-12-30 18:31: initial creation
func DecodeBF16SSE(dst []float32, src []byte) {
	var (
		n   = len(dst)
		n16 = n &^ (HalfBlock - 1)
	)

	src = src[:HalfBytes*n]

	if n16 > 0 {
		DecodeBF16SSEAsm(dst[:n16], src[:HalfBytes*n16])
	}

	DecodeBF16Go(dst[n16:], src[HalfBytes*n16:])
}

// DecodeFloat32AVX512Asm is the assembly part of DecodeFloat32AVX512: len(dst) a
// multiple of HalfChunk. The caller checks the bounds.
//
// Revisions:
//   - 2026-12-30 18:52: initial creation
//
//go:noescape
func DecodeFloat32AVX512Asm(dst []float32, src []byte)

// DecodeFloat32AVX512 is decodef with AVX-512: the first values of a multiple of HalfChunk
// in the assembly code, the rest in Go.
//
// Benchmark: BenchmarkDecodeFloat32 (avx512).
//
// Revisions:
//   - 2026-12-30 18:52: initial creation
func DecodeFloat32AVX512(dst []float32, src []byte) {
	var (
		n   = len(dst)
		n32 = n &^ (HalfChunk - 1)
	)

	src = src[:BytesPerFloat*n]

	if n32 > 0 {
		DecodeFloat32AVX512Asm(dst[:n32], src[:BytesPerFloat*n32])
	}

	DecodeFloat32Go(dst[n32:], src[BytesPerFloat*n32:])
}

// DecodeFloat32AVX2Asm is the assembly part of DecodeFloat32AVX2: len(dst) a
// multiple of HalfChunk. The caller checks the bounds.
//
// Revisions:
//   - 2026-12-30 18:52: initial creation
//
//go:noescape
func DecodeFloat32AVX2Asm(dst []float32, src []byte)

// DecodeFloat32AVX2 is decodef with AVX2: the first values of a multiple of HalfChunk
// in the assembly code, the rest in Go.
//
// Benchmark: BenchmarkDecodeFloat32 (avx2).
//
// Revisions:
//   - 2026-12-30 18:52: initial creation
func DecodeFloat32AVX2(dst []float32, src []byte) {
	var (
		n   = len(dst)
		n32 = n &^ (HalfChunk - 1)
	)

	src = src[:BytesPerFloat*n]

	if n32 > 0 {
		DecodeFloat32AVX2Asm(dst[:n32], src[:BytesPerFloat*n32])
	}

	DecodeFloat32Go(dst[n32:], src[BytesPerFloat*n32:])
}

// DecodeFloat32SSEAsm is the assembly part of DecodeFloat32SSE: len(dst) a
// multiple of HalfChunk. The caller checks the bounds.
//
// Revisions:
//   - 2026-12-30 18:52: initial creation
//
//go:noescape
func DecodeFloat32SSEAsm(dst []float32, src []byte)

// DecodeFloat32SSE is decodef with SSE2: the first values of a multiple of HalfChunk
// in the assembly code, the rest in Go.
//
// Benchmark: BenchmarkDecodeFloat32 (sse).
//
// Revisions:
//   - 2026-12-30 18:52: initial creation
func DecodeFloat32SSE(dst []float32, src []byte) {
	var (
		n   = len(dst)
		n32 = n &^ (HalfChunk - 1)
	)

	src = src[:BytesPerFloat*n]

	if n32 > 0 {
		DecodeFloat32SSEAsm(dst[:n32], src[:BytesPerFloat*n32])
	}

	DecodeFloat32Go(dst[n32:], src[BytesPerFloat*n32:])
}

// EncodeFloat32AVX512Asm is the assembly part of EncodeFloat32AVX512: len(src) a
// multiple of HalfChunk. The caller checks the bounds.
//
// Revisions:
//   - 2026-12-30 21:30: initial creation
//
//go:noescape
func EncodeFloat32AVX512Asm(dst []byte, src []float32)

// EncodeFloat32AVX512 is encodef with AVX-512: the first values of a multiple of HalfChunk
// in the assembly code, the rest in Go.
//
// Benchmark: BenchmarkEncodeFloat32 (avx512).
//
// Revisions:
//   - 2026-12-30 21:30: initial creation
func EncodeFloat32AVX512(dst []byte, src []float32) {
	var (
		n   = len(src)
		n32 = n &^ (HalfChunk - 1)
	)

	dst = dst[:BytesPerFloat*n]

	if n32 > 0 {
		EncodeFloat32AVX512Asm(dst[:BytesPerFloat*n32], src[:n32])
	}

	EncodeFloat32Go(dst[BytesPerFloat*n32:], src[n32:])
}

// EncodeFloat32AVX2Asm is the assembly part of EncodeFloat32AVX2: len(src) a
// multiple of HalfChunk. The caller checks the bounds.
//
// Revisions:
//   - 2026-12-30 21:30: initial creation
//
//go:noescape
func EncodeFloat32AVX2Asm(dst []byte, src []float32)

// EncodeFloat32AVX2 is encodef with AVX2: the first values of a multiple of HalfChunk
// in the assembly code, the rest in Go.
//
// Benchmark: BenchmarkEncodeFloat32 (avx2).
//
// Revisions:
//   - 2026-12-30 21:30: initial creation
func EncodeFloat32AVX2(dst []byte, src []float32) {
	var (
		n   = len(src)
		n32 = n &^ (HalfChunk - 1)
	)

	dst = dst[:BytesPerFloat*n]

	if n32 > 0 {
		EncodeFloat32AVX2Asm(dst[:BytesPerFloat*n32], src[:n32])
	}

	EncodeFloat32Go(dst[BytesPerFloat*n32:], src[n32:])
}

// EncodeFloat32SSEAsm is the assembly part of EncodeFloat32SSE: len(src) a
// multiple of HalfChunk. The caller checks the bounds.
//
// Revisions:
//   - 2026-12-30 21:30: initial creation
//
//go:noescape
func EncodeFloat32SSEAsm(dst []byte, src []float32)

// EncodeFloat32SSE is encodef with SSE2: the first values of a multiple of HalfChunk
// in the assembly code, the rest in Go.
//
// Benchmark: BenchmarkEncodeFloat32 (sse).
//
// Revisions:
//   - 2026-12-30 21:30: initial creation
func EncodeFloat32SSE(dst []byte, src []float32) {
	var (
		n   = len(src)
		n32 = n &^ (HalfChunk - 1)
	)

	dst = dst[:BytesPerFloat*n]

	if n32 > 0 {
		EncodeFloat32SSEAsm(dst[:BytesPerFloat*n32], src[:n32])
	}

	EncodeFloat32Go(dst[BytesPerFloat*n32:], src[n32:])
}
