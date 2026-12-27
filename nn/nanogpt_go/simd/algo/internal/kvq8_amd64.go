//go:build amd64 && !purego

package internal

// The Q8 values kernels of the avx512, avx2 and sse sets (kvq8.go). The assembly code is in
// kvq8_avx512_amd64.s, kvq8_avx2_amd64.s and kvq8_sse_amd64.s, with the steps of kvq8.h.

// AxpyRowsQ8AVX512Asm is the assembly part of AxpyRowsQ8AVX512: the rows len(o) bytes apart
// (len(o) a multiple of QBlock8). The caller checks the bounds.
//
// Revisions:
//   - 2026-12-27 06:00: initial creation
//
//go:noescape
func AxpyRowsQ8AVX512Asm(o []float32, q []byte, scales, p []float32)

// AxpyRowsQ8AVX512 is axpyrq8 with AVX512F.
//
// Benchmark: BenchmarkAxpyRowsQ8 (avx512).
//
// Revisions:
//   - 2026-12-27 06:00: initial creation
func AxpyRowsQ8AVX512(o []float32, r QRows, p []float32) {
	if CheckQRows(r, len(p)) {
		AxpyRowsQ8AVX512Asm(o[:r.n], r.q, r.scales, p)
	}
}

// AxpyRowsQ8AVX2Asm is the assembly part of AxpyRowsQ8AVX2: the rows len(o) bytes apart
// (len(o) a multiple of QBlock8). The caller checks the bounds.
//
// Revisions:
//   - 2026-12-27 06:00: initial creation
//
//go:noescape
func AxpyRowsQ8AVX2Asm(o []float32, q []byte, scales, p []float32)

// AxpyRowsQ8AVX2 is axpyrq8 with AVX2.
//
// Benchmark: BenchmarkAxpyRowsQ8 (avx2).
//
// Revisions:
//   - 2026-12-27 06:00: initial creation
func AxpyRowsQ8AVX2(o []float32, r QRows, p []float32) {
	if CheckQRows(r, len(p)) {
		AxpyRowsQ8AVX2Asm(o[:r.n], r.q, r.scales, p)
	}
}

// AxpyRowsQ8SSEAsm is the assembly part of AxpyRowsQ8SSE: the rows len(o) bytes apart
// (len(o) a multiple of QBlock8). The caller checks the bounds.
//
// Revisions:
//   - 2026-12-27 06:00: initial creation
//
//go:noescape
func AxpyRowsQ8SSEAsm(o []float32, q []byte, scales, p []float32)

// AxpyRowsQ8SSE is axpyrq8 with SSE2.
//
// Benchmark: BenchmarkAxpyRowsQ8 (sse).
//
// Revisions:
//   - 2026-12-27 06:00: initial creation
func AxpyRowsQ8SSE(o []float32, r QRows, p []float32) {
	if CheckQRows(r, len(p)) {
		AxpyRowsQ8SSEAsm(o[:r.n], r.q, r.scales, p)
	}
}
