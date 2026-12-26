//go:build amd64 && !purego

package internal

// The float16 kernels of the amd64 sets (half.go): the assembly code is in
// half_<set>_amd64.s (half.h, half_amd64.h). The assembly code does HalfBlock values of
// each row a step; the Go wrappers check the bounds and do the rest with the Go code.

// Dot4HalfAVX512Asm is the assembly part of Dot4HalfAVX512: the first len(w) values, a
// multiple of HalfBlock. The caller checks the bounds.
//
// Revisions:
//   - 2026-12-26 05:00: initial creation
//
//go:noescape
func Dot4HalfAVX512Asm(x []uint16, stride int, w []float32, sums *[TileRows]float32)

// Axpy4HalfAVX512Asm is the assembly part of Axpy4HalfAVX512: the first len(dst) values, a
// multiple of HalfBlock. The caller checks the bounds.
//
// Revisions:
//   - 2026-12-26 05:00: initial creation
//
//go:noescape
func Axpy4HalfAVX512Asm(dst []float32, w []uint16, stride int, c *[TileRows]float32)

// EncodeHalfAVX512Asm is the assembly part of EncodeHalfAVX512: the first len(src) values, a
// multiple of HalfBlock. The caller checks the bounds.
//
// Revisions:
//   - 2026-12-26 05:00: initial creation
//
//go:noescape
func EncodeHalfAVX512Asm(dst []uint16, src []float32)

// Dot4HalfAVX512 is dot4h with AVX-512.
//
// Benchmark: BenchmarkDot4Half (avx512).
//
// Revisions:
//   - 2026-12-26 05:00: initial creation
func Dot4HalfAVX512(x []uint16, stride int, w []float32, sums *[TileRows]float32) {
	var (
		n   = len(w)
		n16 = n &^ (HalfBlock - 1)
	)
	CheckHalfRows(x, stride, n)

	*sums = [TileRows]float32{}
	if n16 > 0 {
		Dot4HalfAVX512Asm(x, stride, w[:n16], sums)
	}

	Dot4HalfAdd(x[n16:], stride, w[n16:], sums)
}

// Axpy4HalfAVX512 is axpy4h with AVX-512.
//
// Benchmark: BenchmarkAxpy4Half (avx512).
//
// Revisions:
//   - 2026-12-26 05:00: initial creation
func Axpy4HalfAVX512(dst []float32, w []uint16, stride int, c *[TileRows]float32) {
	var (
		n   = len(dst)
		n16 = n &^ (HalfBlock - 1)
	)
	CheckHalfRows(w, stride, n)

	if n16 > 0 {
		Axpy4HalfAVX512Asm(dst[:n16], w, stride, c)
	}

	Axpy4HalfGo(dst[n16:], w[n16:], stride, c)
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

// Dot4HalfAVX2Asm is the assembly part of Dot4HalfAVX2: the first len(w) values, a
// multiple of HalfBlock. The caller checks the bounds.
//
// Revisions:
//   - 2026-12-26 05:00: initial creation
//
//go:noescape
func Dot4HalfAVX2Asm(x []uint16, stride int, w []float32, sums *[TileRows]float32)

// Axpy4HalfAVX2Asm is the assembly part of Axpy4HalfAVX2: the first len(dst) values, a
// multiple of HalfBlock. The caller checks the bounds.
//
// Revisions:
//   - 2026-12-26 05:00: initial creation
//
//go:noescape
func Axpy4HalfAVX2Asm(dst []float32, w []uint16, stride int, c *[TileRows]float32)

// EncodeHalfAVX2Asm is the assembly part of EncodeHalfAVX2: the first len(src) values, a
// multiple of HalfBlock. The caller checks the bounds.
//
// Revisions:
//   - 2026-12-26 05:00: initial creation
//
//go:noescape
func EncodeHalfAVX2Asm(dst []uint16, src []float32)

// Dot4HalfAVX2 is dot4h with AVX2 and F16C.
//
// Benchmark: BenchmarkDot4Half (avx2).
//
// Revisions:
//   - 2026-12-26 05:00: initial creation
func Dot4HalfAVX2(x []uint16, stride int, w []float32, sums *[TileRows]float32) {
	var (
		n   = len(w)
		n16 = n &^ (HalfBlock - 1)
	)
	CheckHalfRows(x, stride, n)

	*sums = [TileRows]float32{}
	if n16 > 0 {
		Dot4HalfAVX2Asm(x, stride, w[:n16], sums)
	}

	Dot4HalfAdd(x[n16:], stride, w[n16:], sums)
}

// Axpy4HalfAVX2 is axpy4h with AVX2 and F16C.
//
// Benchmark: BenchmarkAxpy4Half (avx2).
//
// Revisions:
//   - 2026-12-26 05:00: initial creation
func Axpy4HalfAVX2(dst []float32, w []uint16, stride int, c *[TileRows]float32) {
	var (
		n   = len(dst)
		n16 = n &^ (HalfBlock - 1)
	)
	CheckHalfRows(w, stride, n)

	if n16 > 0 {
		Axpy4HalfAVX2Asm(dst[:n16], w, stride, c)
	}

	Axpy4HalfGo(dst[n16:], w[n16:], stride, c)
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

// Dot4HalfSSEAsm is the assembly part of Dot4HalfSSE: the first len(w) values, a
// multiple of HalfBlock. The caller checks the bounds.
//
// Revisions:
//   - 2026-12-26 05:00: initial creation
//
//go:noescape
func Dot4HalfSSEAsm(x []uint16, stride int, w []float32, sums *[TileRows]float32)

// Axpy4HalfSSEAsm is the assembly part of Axpy4HalfSSE: the first len(dst) values, a
// multiple of HalfBlock. The caller checks the bounds.
//
// Revisions:
//   - 2026-12-26 05:00: initial creation
//
//go:noescape
func Axpy4HalfSSEAsm(dst []float32, w []uint16, stride int, c *[TileRows]float32)

// EncodeHalfSSEAsm is the assembly part of EncodeHalfSSE: the first len(src) values, a
// multiple of HalfBlock. The caller checks the bounds.
//
// Revisions:
//   - 2026-12-26 05:00: initial creation
//
//go:noescape
func EncodeHalfSSEAsm(dst []uint16, src []float32)

// Dot4HalfSSE is dot4h with SSE2.
//
// Benchmark: BenchmarkDot4Half (sse).
//
// Revisions:
//   - 2026-12-26 05:00: initial creation
func Dot4HalfSSE(x []uint16, stride int, w []float32, sums *[TileRows]float32) {
	var (
		n   = len(w)
		n16 = n &^ (HalfBlock - 1)
	)
	CheckHalfRows(x, stride, n)

	*sums = [TileRows]float32{}
	if n16 > 0 {
		Dot4HalfSSEAsm(x, stride, w[:n16], sums)
	}

	Dot4HalfAdd(x[n16:], stride, w[n16:], sums)
}

// Axpy4HalfSSE is axpy4h with SSE2.
//
// Benchmark: BenchmarkAxpy4Half (sse).
//
// Revisions:
//   - 2026-12-26 05:00: initial creation
func Axpy4HalfSSE(dst []float32, w []uint16, stride int, c *[TileRows]float32) {
	var (
		n   = len(dst)
		n16 = n &^ (HalfBlock - 1)
	)
	CheckHalfRows(w, stride, n)

	if n16 > 0 {
		Axpy4HalfSSEAsm(dst[:n16], w, stride, c)
	}

	Axpy4HalfGo(dst[n16:], w[n16:], stride, c)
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
