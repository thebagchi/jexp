//go:build amd64 && !purego

package internal

// The Transpose kernels of the amd64 sets (transpose.go): the assembly code is in
// transpose_<set>_amd64.s (transpose.h, transpose_amd64.h). The assembly code does the
// whole blocks of a tile; TransposeTiles checks the bounds and does the edges in Go.

// TransposeAVX2Asm is the assembly part of TransposeAVX2: a tile of t, in blocks of 8 x 4
// values with 256-bit registers (rows 0..3 and 4..7 in the two 128-bit parts).
//
// Revisions:
//   - 2026-12-30 18:52: initial creation
//   - 2026-12-31 10:54: blocks of 8 x 4 values in Y registers
//
//go:noescape
func TransposeAVX2Asm(t *TransposeArgs)

// TransposeSSEAsm is the assembly part of TransposeSSE: a tile of t, in blocks of 4 x 4
// values.
//
// Revisions:
//   - 2026-12-30 18:52: initial creation
//
//go:noescape
func TransposeSSEAsm(t *TransposeArgs)

// TransposeAVX2 is transpose with AVX2 (AVX512 takes it too): the tiles of
// TransposeTiles with TransposeAVX2Asm.
//
// Benchmark: BenchmarkTranspose (avx2).
//
// Revisions:
//   - 2026-12-30 18:52: initial creation
//   - 2026-12-31 10:54: the blocks of TransposeKernel
func TransposeAVX2(dst, src []float32, rows, cols int) {
	TransposeTiles(dst, src, [2]int{rows, cols}, TransposeKernel{
		Run:  TransposeAVX2Asm,
		Rows: TransposeRowsAVX2,
	})
}

// TransposeSSE is transpose with SSE2: the tiles of TransposeTiles with TransposeSSEAsm.
//
// Benchmark: BenchmarkTranspose (sse).
//
// Revisions:
//   - 2026-12-30 18:52: initial creation
//   - 2026-12-31 10:54: the blocks of TransposeKernel
func TransposeSSE(dst, src []float32, rows, cols int) {
	TransposeTiles(dst, src, [2]int{rows, cols}, TransposeKernel{
		Run:  TransposeSSEAsm,
		Rows: TransposeBlock,
	})
}
