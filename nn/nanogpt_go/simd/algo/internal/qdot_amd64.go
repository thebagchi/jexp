//go:build amd64 && !purego

package internal

// The integer dot4 kernels of the avx512, the avx2 and the sse sets (qdot.h,
// qdot_avx512_amd64.s, qdot_avx2_amd64.s and qdot_sse_amd64.s). Dot4IntArgs checks the
// bounds; len(a.xq) is a multiple of the block (32 values, 128 for Q1), thus the assembly
// has no tail, and for len(a.xq) 0 it writes zero sums. The kernels are the Kernels functions.

// Dot4IntQ8PackedAVX512Asm is the integer dot4 kernel of the avx512 set for the packed Q8
// rows (QMatrix.PackInt).
//
// Benchmark: BenchmarkDot4Q.
//
// Revisions:
//   - 2026-12-25 12:30: initial creation
//
//go:noescape
func Dot4IntQ8PackedAVX512Asm(a *QDotArgs)

// Dot4IntQ4PackedAVX512Asm is the integer dot4 kernel of the avx512 set for the packed Q4
// rows (QMatrix.PackInt).
//
// Benchmark: BenchmarkDot4Q.
//
// Revisions:
//   - 2026-12-25 12:30: initial creation
//
//go:noescape
func Dot4IntQ4PackedAVX512Asm(a *QDotArgs)

// Dot4IntQ8AVX512Asm is the integer dot4 kernel of the avx512 set for Q8, the rows as in the
// matrix.
//
// Benchmark: BenchmarkDot4Q.
//
// Revisions:
//   - 2026-12-25 12:30: initial creation
//
//go:noescape
func Dot4IntQ8AVX512Asm(a *QDotArgs)

// Dot4IntQ4AVX512Asm is the integer dot4 kernel of the avx512 set for Q4, the rows as in the
// matrix.
//
// Benchmark: BenchmarkDot4Q.
//
// Revisions:
//   - 2026-12-25 12:30: initial creation
//
//go:noescape
func Dot4IntQ4AVX512Asm(a *QDotArgs)

// Dot4IntQ1AVX512Asm is the integer dot4 kernel of the avx512 set for Q1, the rows as in the
// matrix.
//
// Benchmark: BenchmarkDot4Q.
//
// Revisions:
//   - 2026-12-25 12:30: initial creation
//
//go:noescape
func Dot4IntQ1AVX512Asm(a *QDotArgs)

// Dot4RowsQ1AVX512Asm is the integer dot4 kernel of the avx512 set for the Q1 rows of the KV
// cache (QRows): a scale for each 64 values, len(a.xq) a multiple of 64.
//
// Benchmark: BenchmarkDotRowsQ (q1, avx512).
//
// Revisions:
//   - 2027-01-01 21:59: initial creation
//
//go:noescape
func Dot4RowsQ1AVX512Asm(a *QDotArgs)

// Dot4IntQ8PackedAVX2Asm is the integer dot4 kernel of the avx2 set for the packed Q8 rows
// (QMatrix.PackInt).
//
// Benchmark: BenchmarkDot4Q.
//
// Revisions:
//   - 2026-12-25 10:00: initial creation
//
//go:noescape
func Dot4IntQ8PackedAVX2Asm(a *QDotArgs)

// Dot4IntQ4PackedAVX2Asm is the integer dot4 kernel of the avx2 set for the packed Q4 rows
// (QMatrix.PackInt).
//
// Benchmark: BenchmarkDot4Q.
//
// Revisions:
//   - 2026-12-25 10:00: initial creation
//
//go:noescape
func Dot4IntQ4PackedAVX2Asm(a *QDotArgs)

// Dot4IntQ8AVX2Asm is the integer dot4 kernel of the avx2 set for Q8, the rows as in the matrix.
//
// Benchmark: BenchmarkDot4Q.
//
// Revisions:
//   - 2026-12-25 10:00: initial creation
//
//go:noescape
func Dot4IntQ8AVX2Asm(a *QDotArgs)

// Dot4IntQ4AVX2Asm is the integer dot4 kernel of the avx2 set for Q4, the rows as in the matrix.
//
// Benchmark: BenchmarkDot4Q.
//
// Revisions:
//   - 2026-12-25 10:00: initial creation
//
//go:noescape
func Dot4IntQ4AVX2Asm(a *QDotArgs)

// Dot4IntQ1AVX2Asm is the integer dot4 kernel of the avx2 set for Q1.
//
// Benchmark: BenchmarkDot4Q.
//
// Revisions:
//   - 2026-12-25 10:00: initial creation
//
//go:noescape
func Dot4IntQ1AVX2Asm(a *QDotArgs)

// Dot4RowsQ1AVX2Asm is the integer dot4 kernel of the avx2 set for the Q1 rows of the KV
// cache (QRows): a scale for each 64 values, len(a.xq) a multiple of 64.
//
// Benchmark: BenchmarkDotRowsQ (q1, avx2).
//
// Revisions:
//   - 2027-01-01 21:59: initial creation
//
//go:noescape
func Dot4RowsQ1AVX2Asm(a *QDotArgs)

// Dot4IntQ8PackedSSEAsm is the integer dot4 kernel of the sse set for the packed Q8 rows
// (QMatrix.PackInt).
//
// Benchmark: BenchmarkDot4Q.
//
// Revisions:
//   - 2026-12-25 10:00: initial creation
//
//go:noescape
func Dot4IntQ8PackedSSEAsm(a *QDotArgs)

// Dot4IntQ4PackedSSEAsm is the integer dot4 kernel of the sse set for the packed Q4 rows
// (QMatrix.PackInt).
//
// Benchmark: BenchmarkDot4Q.
//
// Revisions:
//   - 2026-12-25 10:00: initial creation
//
//go:noescape
func Dot4IntQ4PackedSSEAsm(a *QDotArgs)

// Dot4IntQ8SSEAsm is the integer dot4 kernel of the sse set for Q8, the rows as in the matrix.
//
// Benchmark: BenchmarkDot4Q.
//
// Revisions:
//   - 2026-12-25 10:00: initial creation
//
//go:noescape
func Dot4IntQ8SSEAsm(a *QDotArgs)

// Dot4IntQ4SSEAsm is the integer dot4 kernel of the sse set for Q4, the rows as in the matrix.
//
// Benchmark: BenchmarkDot4Q.
//
// Revisions:
//   - 2026-12-25 10:00: initial creation
//
//go:noescape
func Dot4IntQ4SSEAsm(a *QDotArgs)

// Dot4IntQ1SSEAsm is the integer dot4 kernel of the sse set for Q1.
//
// Benchmark: BenchmarkDot4Q.
//
// Revisions:
//   - 2026-12-25 10:00: initial creation
//
//go:noescape
func Dot4IntQ1SSEAsm(a *QDotArgs)

// Dot4RowsQ1SSEAsm is the integer dot4 kernel of the sse set for the Q1 rows of the KV
// cache (QRows): a scale for each 64 values, len(a.xq) a multiple of 64.
//
// Benchmark: BenchmarkDotRowsQ (q1, sse).
//
// Revisions:
//   - 2027-01-01 21:59: initial creation
//
//go:noescape
func Dot4RowsQ1SSEAsm(a *QDotArgs)
