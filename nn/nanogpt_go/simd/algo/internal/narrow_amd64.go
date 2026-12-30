//go:build amd64 && !purego

package internal

// The narrow kernels of the avx512, avx2 and sse sets, one source (narrow.h).

// NarrowU16AVX512Asm is the assembly part of NarrowU16AVX512: len(src) is a multiple of
// NarrowBlock, dst has 2*len(src) bytes.
//
// Revisions:
//   - 2026-12-30 18:32: initial creation
//
//go:noescape
func NarrowU16AVX512Asm(dst []byte, src []int32) bool

// NarrowU16AVX2Asm is the assembly part of NarrowU16AVX2: len(src) is a multiple of
// NarrowBlock, dst has 2*len(src) bytes.
//
// Revisions:
//   - 2026-12-30 18:32: initial creation
//
//go:noescape
func NarrowU16AVX2Asm(dst []byte, src []int32) bool

// NarrowU16SSEAsm is the assembly part of NarrowU16SSE: len(src) is a multiple of
// NarrowBlock, dst has 2*len(src) bytes.
//
// Revisions:
//   - 2026-12-30 18:32: initial creation
//
//go:noescape
func NarrowU16SSEAsm(dst []byte, src []int32) bool

// NarrowU16AVX512 is narrowU16 with AVX-512, then Go for the last values.
//
// Benchmark: BenchmarkNarrowU16 (avx512).
//
// Revisions:
//   - 2026-12-30 18:32: initial creation
func NarrowU16AVX512(dst []byte, src []int32) bool {
	CheckNarrow(dst, src)

	var (
		n  = len(src) &^ (NarrowBlock - 1)
		ok = n == 0 || NarrowU16AVX512Asm(dst[:U16Bytes*n], src[:n])
	)

	return NarrowU16Go(dst[U16Bytes*n:], src[n:]) && ok
}

// NarrowU16AVX2 is narrowU16 with AVX2, then Go for the last values.
//
// Benchmark: BenchmarkNarrowU16 (avx2).
//
// Revisions:
//   - 2026-12-30 18:32: initial creation
func NarrowU16AVX2(dst []byte, src []int32) bool {
	CheckNarrow(dst, src)

	var (
		n  = len(src) &^ (NarrowBlock - 1)
		ok = n == 0 || NarrowU16AVX2Asm(dst[:U16Bytes*n], src[:n])
	)

	return NarrowU16Go(dst[U16Bytes*n:], src[n:]) && ok
}

// NarrowU16SSE is narrowU16 with SSE2, then Go for the last values.
//
// Benchmark: BenchmarkNarrowU16 (sse).
//
// Revisions:
//   - 2026-12-30 18:32: initial creation
func NarrowU16SSE(dst []byte, src []int32) bool {
	CheckNarrow(dst, src)

	var (
		n  = len(src) &^ (NarrowBlock - 1)
		ok = n == 0 || NarrowU16SSEAsm(dst[:U16Bytes*n], src[:n])
	)

	return NarrowU16Go(dst[U16Bytes*n:], src[n:]) && ok
}
