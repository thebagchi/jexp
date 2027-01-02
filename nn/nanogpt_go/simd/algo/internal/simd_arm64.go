//go:build arm64 && !purego

package internal

import (
	"errors"
	"runtime"
	_ "unsafe" // the linkname of RuntimeAuxv
)

// The arm64 kernel set neon: Advanced SIMD (NEON, 4 floats in a register, fused
// multiply-add). All arm64 CPUs have it. The assembly code is in simd_arm64.s.

// Dot4NEONAsm is the assembly part of Dot4NEON: the first len(w) floats, a multiple
// of 8. The caller checks the bounds.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
//
//go:noescape
func Dot4NEONAsm(x []float32, stride int, w []float32, sums *[TileRows]float32)

// Axpy4NEONAsm is the assembly part of Axpy4NEON: the first len(dst) floats, a multiple of
// 8. The caller checks the bounds.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
//
//go:noescape
func Axpy4NEONAsm(dst, w []float32, stride int, c *[TileRows]float32)

// Ger4NEONAsm is the assembly part of Ger4NEON: the first len(x) floats, a multiple of
// 8. The caller checks the bounds.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
//
//go:noescape
func Ger4NEONAsm(g []float32, stride int, x []float32, c *[TileRows]float32)

// TileRowsNEON and TileWidthNEON are the size of the tile of the neon set: 8 rows and
// 12 columns (24 sums in registers).
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
const (
	TileRowsNEON  = 8
	TileWidthNEON = 12
)

// TileNarrowNEON is the number of columns of the narrow tile of the neon set
// (TileNEON8x8): the panel at the edge of C.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
const (
	TileNarrowNEON = 8
)

// ErrTileLayout is the panic value for a tile that is not in the layout of
// TileNEON8x12Asm.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
var (
	ErrTileLayout = errors.New("the A of the tile is not packed for the 8 x 12 kernel")
)

// TileNEON8x12Asm is the tile kernel of TileNEON (gemm.go): A with the 8 rows of each k
// next to each other (aRow 1, any aK), B with the 12 floats of each k next to each other
// (any bStride). The caller checks the bounds and the layout.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
//
//go:noescape
func TileNEON8x12Asm(t *TileArgs)

// TileNEON8x8Asm is TileNEON8x12Asm for 8 columns (the narrow kernel of TileNEON8x8). The
// caller checks the bounds and the layout.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
//
//go:noescape
func TileNEON8x8Asm(t *TileArgs)

// PackRowsLanes is the number of k values in one step of PackRows8NEONAsm.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
const (
	PackRowsLanes = 4
)

// PackRows8NEONAsm is the assembly part of PackRowsNEON: 8 rows, k a multiple of 4. The
// caller checks the bounds.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
//
//go:noescape
func PackRows8NEONAsm(ap, a []float32, row, k int)

// PackRowsNEON is PackRowsGo for 8 rows (TileRowsNEON) with NEON: 4 k values a step,
// the rest in Go.
//
// Benchmark: BenchmarkPackRows.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
//   - 2026-12-19 21:41: a benchmark for each function, convention check
func PackRowsNEON(ap, a []float32, row, k int) {
	if k == 0 {
		return
	}

	_ = a[(TileRowsNEON-1)*row+k-1]
	_ = ap[TileRowsNEON*k-1]
	k4 := k &^ (PackRowsLanes - 1)

	if k4 > 0 {
		PackRows8NEONAsm(ap, a, row, k4)
	}

	if k4 < k {
		for r := range TileRowsNEON {
			for kk := k4; kk < k; kk++ {
				ap[kk*TileRowsNEON+r] = a[r*row+kk]
			}
		}
	}
}

// PackRows12NEONAsm is the assembly part of PackColumnsNEON: 12 rows, k a multiple of 4.
// The caller checks the bounds.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
//
//go:noescape
func PackRows12NEONAsm(ap, a []float32, row, k int)

// PackColumnsNEON is PackRowsGo for 12 rows (TileWidthNEON: the columns of a panel of B
// stored as rows) with NEON: 4 k values a step, the rest in Go.
//
// Benchmark: BenchmarkPackColumns.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
//   - 2026-12-19 21:41: a benchmark for each function, convention check
func PackColumnsNEON(panel, b []float32, col, k int) {
	if k == 0 {
		return
	}

	_ = b[(TileWidthNEON-1)*col+k-1]
	_ = panel[TileWidthNEON*k-1]
	k4 := k &^ (PackRowsLanes - 1)

	if k4 > 0 {
		PackRows12NEONAsm(panel, b, col, k4)
	}

	if k4 < k {
		for j := range TileWidthNEON {
			for kk := k4; kk < k; kk++ {
				panel[kk*TileWidthNEON+j] = b[j*col+kk]
			}
		}
	}
}

// CopyRowsLanes is the number of rows in one step of CopyRows12NEONAsm.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
const (
	CopyRowsLanes = 2
)

// CopyRows12NEONAsm is the assembly part of PackPanelNEON: k a multiple of 2. The caller
// checks the bounds.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
//
//go:noescape
func CopyRows12NEONAsm(ap, b []float32, stride, k int)

// PackPanelNEON is PackPanelGo for 12 columns (TileWidthNEON) with NEON: 2 rows a step.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func PackPanelNEON(panel, b []float32, stride, k int) {
	if k == 0 {
		return
	}

	_ = b[(k-1)*stride+TileWidthNEON-1]
	_ = panel[TileWidthNEON*k-1]
	k2 := k &^ (CopyRowsLanes - 1)

	if k2 > 0 {
		CopyRows12NEONAsm(panel, b, stride, k2)
	}

	if k2 < k {
		at := k2 * stride
		copy(panel[k2*TileWidthNEON:k*TileWidthNEON], b[at:at+TileWidthNEON])
	}
}

// RuntimeAuxv gives the auxiliary vector that the runtime keeps from the start of the
// process: runtime.getAuxv, which the runtime lets golang.org/x/sys/cpu use. It does not
// read a file and does not allocate.
//
// Revisions:
//   - 2026-12-22 13:32: initial creation
//
//go:linkname RuntimeAuxv runtime.getAuxv
func RuntimeAuxv() []uintptr

// HasDotProd tells if the CPU has the dot product instructions (SDOT): Linux gives the
// feature bits in the auxiliary vector of the process, and all arm64 Macs have them.
//
// Revisions:
//   - 2026-12-22 13:32: initial creation
func HasDotProd() bool {
	switch runtime.GOOS {
	case "darwin", "ios":
		return true
	case "linux", "android":
		return AuxHasBit(RuntimeAuxv(), AuxHwcap, HwcapAsimdDP)
	}

	return false
}

// SimdKernels gives neon. Its integer kernels are the ones of the go set if the CPU has no
// dot product instructions.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
//   - 2026-12-19 10:31: quantized matrices, Q1_0, SWAR decoders, var blocks
//   - 2026-12-22 13:32: 8-bit activations with integer dot products (--int8)
//   - 2026-12-22 14:10: integer dot products for Q1_0, and an --int8 table
//   - 2026-12-22 17:55: decode quantized rows once for prompts (NEON decode kernels)
//   - 2026-12-23 22:08: packed Q4 rows for the integer dot products
//   - 2026-12-24 07:15: packed Q8 rows for the integer dot products
//   - 2026-12-24 07:15: the SoftmaxGrad kernel (ScoreGrads of the attention backward)
//   - 2026-12-24 12:30: the ExpScores kernel (Sampler.Draw for all tokens)
//   - 2026-12-25 00:30: the EncodeBlocks kernel with NEON (QVector.SetPart)
//   - 2026-12-25 21:00: readsA as a bool
//   - 2026-12-26 05:00: the float16 kernels of the KV cache (half_arm64.s)
//   - 2026-12-27 00:30: the float16 kernels of all rows of a head
//   - 2026-12-30 18:31: the float16 and bfloat16 decoders of files
//   - 2026-12-30 18:32: the NarrowU16 kernel of the token files
//   - 2026-12-30 18:52: the float32 decoder and the transpose of files
//   - 2026-12-30 21:30: the float32 encoder of files
//   - 2027-01-01 21:59: the Q4 and Q1 rows of the KV cache
//   - 2027-01-01 23:36: the Q4 encoder of the KV cache
//   - 2027-01-01 23:41: the Q1 encoder of the KV cache
func SimdKernels() []*Kernels {
	dot4i8, dot4i4, dot4i1 := Dot4IntQ8Go, Dot4IntQ4Go, Dot4IntQ1Go
	dot4p4, dot4p8, dot4r1 := Dot4IntQ4PackedGo, Dot4IntQ8PackedGo, Dot4RowsQ1Go

	if HasDotProd() {
		dot4i8, dot4i4, dot4i1 = Dot4IntQ8NEON, Dot4IntQ4NEON, Dot4IntQ1NEON
		dot4p4, dot4p8, dot4r1 = Dot4IntQ4PackedNEON, Dot4IntQ8PackedNEON, Dot4RowsQ1NEON
	}

	return []*Kernels{{
		name:         "neon",
		dot4:         Dot4NEON,
		axpy4:        Axpy4NEON,
		ger4:         Ger4NEON,
		tile:         TileNEON,
		tileRows:     TileRowsNEON,
		tileWidth:    TileWidthNEON,
		narrow:       TileNEON8x8,
		narrowWidth:  TileNarrowNEON,
		readsA:       false,
		packRows:     PackRowsNEON,
		packPanel:    PackPanelNEON,
		packColumns:  PackColumnsNEON,
		directB:      false,
		geluForward:  GeluForwardNEON,
		geluBackward: GeluBackwardNEON,
		adamW:        AdamWNEON,
		encodeBlocks: EncodeBlocksNEON,
		expSum:       ExpSumNEON,
		expScores:    ExpScoresNEON,
		softmaxGrad:  SoftmaxGradNEON,
		normForward:  NormForwardNEON,
		normBackward: NormBackwardNEON,
		classify:     ClassifyNEON,
		minIndex:     MinIndexNEON,
		dot4q8:       Dot4Q8NEON,
		dot4q4:       Dot4Q4NEON,
		dot4q1:       Dot4Q1NEON,
		dot4i8:       dot4i8,
		dot4i4:       dot4i4,
		dot4i1:       dot4i1,
		dot4p4:       dot4p4,
		dot4p8:       dot4p8,
		decode8:      DecodeQ8NEON,
		decode4:      DecodeQ4NEON,
		decode1:      DecodeQ1NEON,
		dotrh:        DotRowsHalfNEON,
		axpyrh:       AxpyRowsHalfNEON,
		encodeh:      EncodeHalfNEON,
		halfRows:     true,
		decodeh:      DecodeHalfNEON,
		decodeb:      DecodeBF16NEON,
		decodef:      DecodeFloat32NEON,
		encodef:      EncodeFloat32NEON,
		transpose:    TransposeNEON,
		axpyrq8:      AxpyRowsQ8NEON,
		axpyrq4:      AxpyRowsQ4NEON,
		axpyrq1:      AxpyRowsQ1NEON,
		dot4r1:       dot4r1,
		encrq4:       AsmEncodeQ4(EncodeRowQ4NEONAsm),
		encrq1:       AsmEncodeQ1(EncodeRowQ1NEONAsm),
		narrowU16:    NarrowU16NEON,
	}}
}

// Dot4NEON is dot4 with NEON.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
//   - 2026-12-19 10:31: quantized matrices, Q1_0, SWAR decoders, var blocks
func Dot4NEON(x []float32, stride int, w []float32, sums *[TileRows]float32) {
	var (
		n  = len(w)
		n8 = n &^ (SimdBlock - 1)
	)
	CheckRows(x, stride, n)

	*sums = [TileRows]float32{}
	if n8 > 0 {
		Dot4NEONAsm(x, stride, w[:n8], sums)
	}

	Dot4Add(x[n8:], stride, w[n8:], sums)
}

// Axpy4NEON is axpy4 with NEON.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
//   - 2026-12-19 10:31: quantized matrices, Q1_0, SWAR decoders, var blocks
func Axpy4NEON(dst, w []float32, stride int, c *[TileRows]float32) {
	var (
		n  = len(dst)
		n8 = n &^ (SimdBlock - 1)
	)
	CheckRows(w, stride, n)

	if n8 > 0 {
		Axpy4NEONAsm(dst[:n8], w, stride, c)
	}

	Axpy4Go(dst[n8:], w[n8:], stride, c)
}

// Ger4NEON is ger4 with NEON.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
//   - 2026-12-19 10:31: quantized matrices, Q1_0, SWAR decoders, var blocks
func Ger4NEON(g []float32, stride int, x []float32, c *[TileRows]float32) {
	var (
		n  = len(x)
		n8 = n &^ (SimdBlock - 1)
	)
	CheckRows(g, stride, n)

	if n8 > 0 {
		Ger4NEONAsm(g, stride, x[:n8], c)
	}

	Ger4Go(g[n8:], stride, x[n8:], c)
}

// TileNEON is the tile kernel with NEON: 8 rows, 12 columns; the assembly code does the
// tiles side by side (panels) in one call.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func TileNEON(t *TileArgs) {
	if t.aRow != 1 {
		panic(ErrTileLayout)
	}

	t.CheckTile(TileRowsNEON, TileWidthNEON)
	TileNEON8x12Asm(t)
}

// TileNEON8x8 is the narrow tile kernel with NEON: 8 rows, 8 columns.
//
// Benchmark: BenchmarkTile.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
//   - 2026-12-19 21:41: a benchmark for each function, convention check
func TileNEON8x8(t *TileArgs) {
	if t.aRow != 1 {
		panic(ErrTileLayout)
	}

	t.CheckTile(TileRowsNEON, TileNarrowNEON)

	for p := range t.Panels() {
		s := t.Panel(p, TileNarrowNEON)
		TileNEON8x8Asm(&s)
	}
}
