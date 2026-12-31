//go:build arm64 && !purego

package internal

// The NEON Transpose kernel (transpose.go): the assembly code is in transpose_arm64.s
// (F_T4X4 of lanes_arm64.h). The assembly code does the whole blocks of a tile;
// TransposeTiles checks the bounds and does the edges in Go.

// TransposeNEONAsm is the assembly part of TransposeNEON: a tile of t, in blocks of 4 x 4
// values.
//
// Revisions:
//   - 2026-12-30 18:52: initial creation
//
//go:noescape
func TransposeNEONAsm(t *TransposeArgs)

// TransposeNEON is transpose with NEON: the tiles of TransposeTiles with TransposeNEONAsm.
//
// Benchmark: BenchmarkTranspose (neon).
//
// Revisions:
//   - 2026-12-30 18:52: initial creation
//   - 2026-12-31 10:54: the blocks of TransposeKernel
func TransposeNEON(dst, src []float32, rows, cols int) {
	TransposeTiles(dst, src, [2]int{rows, cols}, TransposeKernel{
		Run:  TransposeNEONAsm,
		Rows: TransposeBlock,
	})
}
