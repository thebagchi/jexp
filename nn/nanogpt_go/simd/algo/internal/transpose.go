package internal

// Transpose of a float32 matrix: the Conv1D weights of Hugging Face (in, out) into the
// Linear layout of nanoGPT (out, in). TransposeTiles goes in tiles of TransposeTileRows x
// TransposeTileCols values, so that the reads and the writes stay in the cache; a kernel does
// the blocks of a tile (TransposeKernel), and TransposeEdges the rows and the columns after
// the last whole block, in Go.

// TransposeBlock is the columns of a block of a Transpose kernel and the rows of most
// kernels: 4 x 4 float32 values, one 128-bit register for each row. TransposeRowsAVX2 is the
// rows of a block of the AVX2 kernel: 8 x 4 values, rows 0..3 in the low 128-bit parts of 4
// Y registers and rows 4..7 in the high parts. On the PC its stores of 32 bytes make
// 768x2304 1.2 times as fast as blocks of 4 x 4. TransposeTileRows x TransposeTileCols is a
// tile of TransposeTiles (multiples of TransposeRowsAVX2): 16 KiB of src, the rows of the
// tile in order. Of the tiles from 8 to 256 and both loop orders, 128 x 32 is the fastest for the
// matrices of GPT-2 124M on the kit and the PC (kit 768x2304: 5.0 GB/s, 3.5 for 32 x 32).
// When the rows of dst are a multiple of TransposeAliasBytes apart, the rows of dst of a
// tile are in the same sets of the L1 cache: the tiles then have TransposeTileAlias columns
// (transpose_tile_*.go).
//
// Revisions:
//   - 2026-12-30 18:52: initial creation
//   - 2026-12-31 10:54: TransposeRowsAVX2
const (
	TransposeBlock      = 4
	TransposeRowsAVX2   = 8
	TransposeTileRows   = 128
	TransposeTileCols   = 32
	TransposeAliasBytes = 4096
)

// TransposeArgs are the arguments of a Transpose kernel: the rows x cols values of a tile of
// src, with srcStride values from a row to the next, go into dst as cols x rows values, with
// dstStride values from a row to the next. rows is a multiple of the rows of a block
// (TransposeKernel), cols of TransposeBlock, and TransposeTiles checks that the tile is in src
// and dst. The assembly kernels read the fields by name (go_asm.h).
//
// Revisions:
//   - 2026-12-30 18:52: initial creation
//   - 2026-12-31 10:54: rows is a multiple of the rows of a block of the kernel
//   - 2027-01-02 12:50: the assembly reads the fields by name (go_asm.h)
type TransposeArgs struct {
	dst       []float32
	dstStride int
	src       []float32
	srcStride int
	rows      int
	cols      int
}

// TransposeKernel is a kernel of TransposeTiles: Run does the whole blocks of a tile, each
// block Rows x TransposeBlock values. Rows is TransposeBlock, or TransposeRowsAVX2 for the
// AVX2 kernel.
//
// Revisions:
//   - 2026-12-31 10:54: initial creation
type TransposeKernel struct {
	Run  func(t *TransposeArgs)
	Rows int
}

// Transpose writes the matrix src (rows x cols, row-major) into dst as its transpose (cols x
// rows). It copies the values, thus all bits stay (NaN payloads too). It panics when src or
// dst has fewer than rows*cols values.
//
// Example:
//
//	k.Transpose(linear, conv1d, in, out) // conv1d: in x out, linear: out x in
//
// Revisions:
//   - 2026-12-30 18:52: initial creation
func (k *Kernels) Transpose(dst, src []float32, rows, cols int) {
	k.transpose(dst, src, rows, cols)
}

// TransposeGo is transpose in pure Go: the tiles of TransposeTiles with TransposeBlockGo.
//
// Benchmark: BenchmarkTranspose (go).
//
// Revisions:
//   - 2026-12-30 18:52: initial creation
//   - 2026-12-31 10:54: the blocks of TransposeKernel
func TransposeGo(dst, src []float32, rows, cols int) {
	TransposeTiles(dst, src, [2]int{rows, cols}, TransposeKernel{
		Run:  TransposeBlockGo,
		Rows: TransposeBlock,
	})
}

// TransposeTiles writes src (shape[0] x shape[1]) into dst as its transpose: kernel.Run does
// the whole blocks of each tile, and TransposeEdges the rest. It panics when src or dst has
// fewer than shape[0]*shape[1] values.
//
// Benchmark: BenchmarkTranspose.
//
// Revisions:
//   - 2026-12-30 18:52: initial creation
//   - 2026-12-31 10:54: the rows of a block from kernel
func TransposeTiles(dst, src []float32, shape [2]int, kernel TransposeKernel) {
	var (
		rows, cols = shape[0], shape[1]
		rb         = rows &^ (kernel.Rows - 1)
		cb         = cols &^ (TransposeBlock - 1)
		t          = TransposeArgs{
			dst:       nil,
			dstStride: rows,
			src:       nil,
			srcStride: cols,
			rows:      0,
			cols:      0,
		}
		tc = TransposeTileCols
	)

	src, dst = src[:rows*cols], dst[:rows*cols]

	if rows*BytesPerFloat%TransposeAliasBytes == 0 {
		tc = TransposeTileAlias
	}

	for r0 := 0; r0 < rb; r0 += TransposeTileRows {
		t.rows = min(TransposeTileRows, rb-r0)

		for c0 := 0; c0 < cb; c0 += tc {
			t.cols = min(tc, cb-c0)
			t.src = src[r0*cols+c0 : (r0+t.rows-1)*cols+c0+t.cols]
			t.dst = dst[c0*rows+r0 : (c0+t.cols-1)*rows+r0+t.rows]
			kernel.Run(&t)
		}
	}

	TransposeEdges(dst, src, shape, kernel.Rows)
}

// TransposeEdges does the part of a transpose of src (shape[0] x shape[1]) that
// TransposeTiles gives to no kernel, with blocks of blockRows x TransposeBlock values: the
// columns after the last whole block in the rows of the blocks, and the rows after them.
//
// Benchmark: BenchmarkTranspose (the shapes that are not multiples of a block).
//
// Revisions:
//   - 2026-12-30 18:52: initial creation
//   - 2026-12-31 10:54: shape and the rows of a block
func TransposeEdges(dst, src []float32, shape [2]int, blockRows int) {
	var (
		rows, cols = shape[0], shape[1]
		rb         = rows &^ (blockRows - 1)
		cb         = cols &^ (TransposeBlock - 1)
	)

	for r := range rows {
		c0 := cb
		if r >= rb {
			c0 = 0
		}

		row := src[r*cols : r*cols+cols]

		for c := c0; c < cols; c++ {
			dst[c*rows+r] = row[c]
		}
	}
}

// TransposeBlockGo is the go kernel of TransposeTiles: each block of 4 x 4 values goes
// through 4 rows of src and 4 rows of dst, as the 4 registers of the assembly kernels.
//
// Benchmark: BenchmarkTranspose (go).
//
// Revisions:
//   - 2026-12-30 18:52: initial creation
func TransposeBlockGo(t *TransposeArgs) {
	var (
		ss = t.srcStride
		ds = t.dstStride
	)

	for r := 0; r < t.rows; r += TransposeBlock {
		for c := 0; c < t.cols; c += TransposeBlock {
			var (
				i0 = r*ss + c
				i1 = i0 + ss
				i2 = i1 + ss
				i3 = i2 + ss
				j0 = c*ds + r
				j1 = j0 + ds
				j2 = j1 + ds
				j3 = j2 + ds
				s0 = t.src[i0 : i0+TransposeBlock]
				s1 = t.src[i1 : i1+TransposeBlock]
				s2 = t.src[i2 : i2+TransposeBlock]
				s3 = t.src[i3 : i3+TransposeBlock]
				d0 = t.dst[j0 : j0+TransposeBlock]
				d1 = t.dst[j1 : j1+TransposeBlock]
				d2 = t.dst[j2 : j2+TransposeBlock]
				d3 = t.dst[j3 : j3+TransposeBlock]
			)

			d0[0], d0[1], d0[2], d0[3] = s0[0], s1[0], s2[0], s3[0]
			d1[0], d1[1], d1[2], d1[3] = s0[1], s1[1], s2[1], s3[1]
			d2[0], d2[1], d2[2], d2[3] = s0[2], s1[2], s2[2], s3[2]
			d3[0], d3[1], d3[2], d3[3] = s0[3], s1[3], s2[3], s3[3]
		}
	}
}
