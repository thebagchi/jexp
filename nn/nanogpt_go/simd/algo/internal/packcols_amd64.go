//go:build amd64 && !purego

package internal

// The PackColumns of the avx512, avx2 and sse sets, one source (packcols.h): a transpose
// of 16 lanes (avx512), 8 lanes (avx2) or 4 lanes (sse) of k for the 16, 16 and 8
// columns of the tiles. The rest of k is in Go. PackRows and PackPanel stay Go: the
// tile kernels of amd64 read A where it is (ReadsA) and B with the columns of a row next
// to each other where it is (ReadsB), thus the gemm does not call them for full panels.

// PackColumnsLanesAVX512, PackColumnsLanesAVX2 and PackColumnsLanesSSE are the numbers of
// k values in one step of the kernels.
//
// Revisions:
//   - 2026-12-25 15:00: initial creation
const (
	PackColumnsLanesAVX512 = 16
	PackColumnsLanesAVX2   = 8
	PackColumnsLanesSSE    = 4
)

// PackColumnsAVX512Asm is the assembly part of PackColumnsAVX512: 16 columns, k a
// multiple of 16 and not 0. The caller checks the bounds.
//
// Benchmark: BenchmarkPackColumns.
//
// Revisions:
//   - 2026-12-25 15:00: initial creation
//
//go:noescape
func PackColumnsAVX512Asm(panel, b []float32, col, k int)

// PackColumnsAVX2Asm is the assembly part of PackColumnsAVX2: 16 columns, k a multiple of
// 8 and not 0. The caller checks the bounds.
//
// Benchmark: BenchmarkPackColumns.
//
// Revisions:
//   - 2026-12-25 15:00: initial creation
//
//go:noescape
func PackColumnsAVX2Asm(panel, b []float32, col, k int)

// PackColumnsSSEAsm is the assembly part of PackColumnsSSE: 8 columns, k a multiple of 4
// and not 0. The caller checks the bounds.
//
// Benchmark: BenchmarkPackColumns.
//
// Revisions:
//   - 2026-12-25 15:00: initial creation
//
//go:noescape
func PackColumnsSSEAsm(panel, b []float32, col, k int)

// PackColumnsAVX512 is PackRowsGo for 16 columns (TileWidthWide) with AVX-512: 16 k values a
// step, the rest in Go.
//
// Benchmark: BenchmarkPackColumns.
//
// Revisions:
//   - 2026-12-25 15:00: initial creation
func PackColumnsAVX512(panel, b []float32, col, k int) {
	if k == 0 {
		return
	}

	_ = b[(TileWidthWide-1)*col+k-1]
	_ = panel[TileWidthWide*k-1]
	k16 := k &^ (PackColumnsLanesAVX512 - 1)

	if k16 > 0 {
		PackColumnsAVX512Asm(panel, b, col, k16)
	}

	if k16 < k {
		PackRowsGo(panel[k16*TileWidthWide:k*TileWidthWide], b[k16:], col, k-k16)
	}
}

// PackColumnsAVX2 is PackRowsGo for 16 columns (TileWidthWide) with AVX2: 8 k values a
// step, the rest in Go.
//
// Benchmark: BenchmarkPackColumns.
//
// Revisions:
//   - 2026-12-25 15:00: initial creation
func PackColumnsAVX2(panel, b []float32, col, k int) {
	if k == 0 {
		return
	}

	_ = b[(TileWidthWide-1)*col+k-1]
	_ = panel[TileWidthWide*k-1]
	k8 := k &^ (PackColumnsLanesAVX2 - 1)

	if k8 > 0 {
		PackColumnsAVX2Asm(panel, b, col, k8)
	}

	if k8 < k {
		PackRowsGo(panel[k8*TileWidthWide:k*TileWidthWide], b[k8:], col, k-k8)
	}
}

// PackColumnsSSE is PackRowsGo for 8 columns (TileWidthGo) with SSE2: 4 k values a
// step, the rest in Go.
//
// Benchmark: BenchmarkPackColumns.
//
// Revisions:
//   - 2026-12-25 15:00: initial creation
func PackColumnsSSE(panel, b []float32, col, k int) {
	if k == 0 {
		return
	}

	_ = b[(TileWidthGo-1)*col+k-1]
	_ = panel[TileWidthGo*k-1]
	k4 := k &^ (PackColumnsLanesSSE - 1)

	if k4 > 0 {
		PackColumnsSSEAsm(panel, b, col, k4)
	}

	if k4 < k {
		PackRowsGo(panel[k4*TileWidthGo:k*TileWidthGo], b[k4:], col, k-k4)
	}
}
