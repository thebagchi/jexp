//go:build arm64 && !purego

package internal

// The float16 kernels of the neon set (half.go). The assembly code is in half_arm64.s: it
// changes 8 halves into 8 floats with FCVTL and FCVTL2, and 8 floats into 8 halves with
// FCVTN and FCVTN2 (round to the nearest, ties to even).

// Dot4HalfNEONAsm is the assembly part of Dot4HalfNEON: the first len(w) values, a
// multiple of 8. The caller checks the bounds.
//
// Revisions:
//   - 2026-12-26 05:00: initial creation
//
//go:noescape
func Dot4HalfNEONAsm(x []uint16, stride int, w []float32, sums *[TileRows]float32)

// Axpy4HalfNEONAsm is the assembly part of Axpy4HalfNEON: the first len(dst) values, a
// multiple of 8. The caller checks the bounds.
//
// Revisions:
//   - 2026-12-26 05:00: initial creation
//
//go:noescape
func Axpy4HalfNEONAsm(dst []float32, w []uint16, stride int, c *[TileRows]float32)

// EncodeHalfNEONAsm is the assembly part of EncodeHalfNEON: the first len(src) values, a
// multiple of 8. The caller checks the bounds.
//
// Revisions:
//   - 2026-12-26 05:00: initial creation
//
//go:noescape
func EncodeHalfNEONAsm(dst []uint16, src []float32)

// Dot4HalfNEON is dot4h with NEON.
//
// Benchmark: BenchmarkDot4Half (neon).
//
// Revisions:
//   - 2026-12-26 05:00: initial creation
func Dot4HalfNEON(x []uint16, stride int, w []float32, sums *[TileRows]float32) {
	var (
		n  = len(w)
		n8 = n &^ (SimdBlock - 1)
	)
	CheckHalfRows(x, stride, n)

	*sums = [TileRows]float32{}
	if n8 > 0 {
		Dot4HalfNEONAsm(x, stride, w[:n8], sums)
	}

	Dot4HalfAdd(x[n8:], stride, w[n8:], sums)
}

// Axpy4HalfNEON is axpy4h with NEON.
//
// Benchmark: BenchmarkAxpy4Half (neon).
//
// Revisions:
//   - 2026-12-26 05:00: initial creation
func Axpy4HalfNEON(dst []float32, w []uint16, stride int, c *[TileRows]float32) {
	var (
		n  = len(dst)
		n8 = n &^ (SimdBlock - 1)
	)
	CheckHalfRows(w, stride, n)

	if n8 > 0 {
		Axpy4HalfNEONAsm(dst[:n8], w, stride, c)
	}

	Axpy4HalfGo(dst[n8:], w[n8:], stride, c)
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
