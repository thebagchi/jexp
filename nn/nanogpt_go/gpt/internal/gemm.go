package internal

import (
	"sync"

	"github.com/thebagchi/jexp/nn/nanogpt_go/simd/algo"
)

// Blocked matrix product for the backward pass of the matmul:
//
//	C[i][j] += sum over k of A(i, k) * B(k, j)
//
// A(i, k) is at a[i*aRow + k*aK] and B(k, j) at b[k*bK + j*bJ], so the same code does
// both products of the backward pass:
//
//	input gradient:  dinp (N, C) += dout (N, OC) . weight (OC, C)
//	                 A = dout: aRow = OC, aK = 1;  B = weight: bK = C, bJ = 1; K = OC
//	weight gradient: dweight (OC, C) += dout^T (OC, N) . inp (N, C)
//	                 A = dout^T: aRow = 1, aK = OC; B = inp: bK = C, bJ = 1;  K = N
//
// The method of GotoBLAS: for each block of GemmNC columns and GemmKC values of k, the
// block of B is copied into panels of tileWidth columns (PackB), in the order that the
// kernel reads them. Each goroutine owns a range of tiles (tileRows rows) of C, in parts
// of GemmMC rows. For each block of k values it copies the rows of A of the part once
// (PackA), in the order of the kernel, and uses them for all blocks of columns. The
// kernel "tile" of the kernel set adds A . B for each panel; it keeps the tileRows x
// tileWidth values of C in registers while k goes through the block, and it reads A and
// B in memory order. Each value of C gets the blocks of k in the same order as before
// the part loop, so the result does not change with GemmMC.
//
// A kernel that can read A where it is (Kernels.ReadsA: avx2, sse and go) gets the full
// tiles of A without a copy; only a tile at the end of C (fewer than tileRows rows) is
// copied, with zeros after the end. The kernel does the same operations in the same
// order, so the result is the same. A with aRow 1 (the weight gradient) is always copied
// (DirectA); neon always copies A.

// GroupFactor is the number of parts for each goroutine part (ChunksPerThread) that
// ColumnGroups aims for: ParallelFor puts some items into one part.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
const (
	GroupFactor = 2
)

// GemmKC is the number of k values in one packed block.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
const (
	GemmKC = 256
)

// GemmNC is the number of columns in one packed block; a multiple of each tileWidth
// (8, 12 and 16).
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
const (
	GemmNC = 240
)

// GemmMC is the number of rows of A in one packed part; a multiple of each tileRows (4
// and 8).
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
const (
	GemmMC = 96
)

// GemmInit is the start value of C in a product. With set, the product writes C = res +
// bias + A . B (res has the layout of C, bias one value for each column; both can be
// empty); else it adds A . B to C. Each goroutine writes the start values of its own
// tiles just before their first block: no extra parallel region and no extra pass
// over C.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
type GemmInit struct {
	res, bias []float32
	set       bool
}

// GemmJob is one product C (rows, cols) += A (rows, k) . B (k, cols), or C = A . B
// with a start value (init). With bq, B is a quantized weight (B(k, j) is value k of row
// j of bq; b is not used), as in the forward pass of a quantized model.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
//   - 2026-12-19 10:31: quantized matrices, Q1_0, SWAR decoders, var blocks
type GemmJob struct {
	c       []float32
	cStride int
	a       []float32
	aRow    int
	aK      int
	b       []float32
	bK      int
	bJ      int
	rows    int
	cols    int
	k       int
	init    GemmInit
	bq      *algo.QMatrix
}

// Block is one packed block: the columns jb..jb+nc-1 and the k values kb..kb+kc-1.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
type Block struct {
	jb, nc, kb, kc int
}

// Packed are the packed blocks of one goroutine: b is the block of B (shared), a the
// rows of A of the current part (own), edge a tile of C for the tiles at the edges (own).
// If direct, the kernel reads A without a copy, and a holds only a tile at the end of C.
// tr is the number of rows of the tile kernel.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
//   - 2026-12-22 21:03: less RAM for sample, and the RAM in the --int8 table
type Packed struct {
	b, a, edge []float32
	tile       *algo.TileArgs
	direct     bool
	tr         int
}

// DirectB tells if the tile kernel reads B of the job without a copy: the columns of a
// row of B are next to each other (bJ 1) and the kernel set is faster so
// (Kernels.ReadsB). Then only the panels at the end of C, with fewer columns than a
// tile, are packed: the kernel reads a full tile width, and in the last row of B that
// would be past the end of b.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
//   - 2026-12-19 10:31: quantized matrices, Q1_0, SWAR decoders, var blocks
func (p Pool) DirectB(job *GemmJob) bool {
	return job.bq == nil && job.bJ == 1 && p.kern.ReadsB()
}

// Scratch holds the buffers that a Pool keeps between calls, so that a call does not
// make new buffers each time: the packed blocks of B (floats), the partial sums of the
// layernorm backward pass (norm), the input rows as 8-bit blocks (acts; ahead holds the
// blocks of aheadOf, made by ForwardGelu for the next product), the own buffers
// of the goroutines of a product (own, GemmBuffers), the state of the attention
// goroutines (attn, AttnWork), the tiles of ForwardColumns (tiles, DotTile) and the 4
// weights 1 of BiasGrad (ones; NewScratch sets them, so they are not a new heap object in
// each call), and the Tasks of the regions of one new token (tasks). The products of one
// Pool must not run at the same time.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
//   - 2026-12-22 13:32: 8-bit activations with integer dot products (--int8)
//   - 2026-12-23 19:48: GELU and the Q8 blocks of c_proj in the parts of c_fc
//   - 2026-12-26 01:00: the weights 1 of BiasGrad (ones)
//   - 2026-12-28 00:30: the Tasks of the regions of one new token
type Scratch struct {
	ones    [TileRows]float32
	floats  []float32
	norm    []float32
	acts    algo.QVector
	ahead   algo.QVector
	aheadOf []float32
	own     sync.Pool
	attn    sync.Pool
	tiles   sync.Pool
	tasks   Tasks
}

// NewScratch makes an empty Scratch with the 4 weights 1 of BiasGrad.
//
// Revisions:
//   - 2026-12-26 01:00: initial creation
func NewScratch() *Scratch {
	s := new(Scratch)
	s.ones = [TileRows]float32{1, 1, 1, 1}

	return s
}

// GemmBuffers are the own buffers of a goroutine in a product: the packed rows of A
// (part), the edge tile (edge), the decoded rows of a quantized B (rows) and the
// arguments of the tile kernel (tile).
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
//   - 2026-12-22 21:03: less RAM for sample, and the RAM in the --int8 table
type GemmBuffers struct {
	part, edge, rows []float32
	tile             algo.TileArgs
}

// Gemm does the product. It packs all blocks of B first (all goroutines), then each
// goroutine does its tile items for all blocks: two parallel regions for each product.
// (One region, with the tile items waiting for the packed panels, was not faster; nor
// were the two products of a backward pass in the same two regions.)
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
//   - 2026-12-19 10:31: quantized matrices, Q1_0, SWAR decoders, var blocks
func (p Pool) Gemm(job *GemmJob) {
	var (
		jBlocks   = (job.cols + GemmNC - 1) / GemmNC
		kBlocks   = (job.k + GemmKC - 1) / GemmKC
		packItems = jBlocks * kBlocks * (GemmNC / p.kern.TileWidth())
		packed    = p.scratch.Floats(jBlocks * kBlocks * GemmKC * GemmNC)
		tiles     = (job.rows + p.kern.TileRows() - 1) / p.kern.TileRows()
		groups    = p.ColumnGroups(job, tiles)
	)

	if !p.DirectB(job) || job.cols%p.kern.TileWidth() != 0 {
		p.ParallelFor(packItems, func(s, e int) {
			p.PackPanels(job, packed, Span{s, e})
		})
	}

	p.ParallelFor(tiles*groups, func(s, e int) {
		p.TileItems(job, packed, Span{s, e}, groups)
	})
}

// PackPanels packs the panels sp of B: panel n is panel n%panels of block n/panels
// (blocks in the order jb, kb). The panels after the end of C pack nothing; with
// DirectB, only the panels with fewer columns than a tile are packed.
//
// Benchmark: BenchmarkMatmulForward, BenchmarkMatmulBackward.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
//   - 2026-12-19 10:31: quantized matrices, Q1_0, SWAR decoders, var blocks
//   - 2026-12-19 21:41: a benchmark for each function, convention check
func (p Pool) PackPanels(job *GemmJob, packed []float32, sp Span) {
	var (
		width   = p.kern.TileWidth()
		kBlocks = (job.k + GemmKC - 1) / GemmKC
		panels  = GemmNC / width
	)

	for n := sp.start; n < sp.end; n++ {
		var (
			blk = BlockOf(job, n/panels/kBlocks, n/panels%kBlocks)
			q   = n % panels
		)

		if q*width < blk.nc && (!p.DirectB(job) || (q+1)*width > blk.nc) {
			p.PackB(job, BlockFloats(packed, job, blk), blk, Span{q, q + 1})
		}
	}
}

// TileItems does the tile items its of a product (tiles, or column groups of tiles if
// groups > 1) with the own buffers of the goroutine.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func (p Pool) TileItems(job *GemmJob, packed []float32, its Span, groups int) {
	own := p.scratch.OwnBuffers()

	if groups == 1 {
		p.GemmRange(job, p.RangeBuffers(job, its.end-its.start, own), packed, GemmWork{
			tiles: its,
			cols:  Span{0, job.cols},
		})
	} else {
		p.GemmItems(job, p.RangeBuffers(job, 1, own), packed, its)
	}

	p.scratch.PutBuffers(own)
}

// GemmWork is a part of a product: the tiles (tile numbers) and the columns of C; the
// columns start at a multiple of the tile width.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
type GemmWork struct {
	tiles, cols Span
}

// ColumnGroups gives the number of column groups of each tile: 1 if the product has
// enough tiles for the goroutines; else so many that each goroutine gets parts of
// about the same size (at most one group for each panel of columns). Products with few
// rows (the weight gradients) thus use all goroutines to the end.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func (p Pool) ColumnGroups(job *GemmJob, tiles int) int {
	want := p.threads * ChunksPerThread
	if p.threads <= 1 || tiles >= want {
		return 1
	}

	panels := (job.cols + p.kern.TileWidth() - 1) / p.kern.TileWidth()

	return max(1, min(panels, (GroupFactor*want+tiles-1)/tiles))
}

// GemmItems does the items its of a product with column groups: item i is column group
// i%groups of tile i/groups. The groups of one tile next to each other are one call of
// GemmRange.
//
// Benchmark: BenchmarkMatmulForward, BenchmarkMatmulBackward.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
//   - 2026-12-19 10:31: quantized matrices, Q1_0, SWAR decoders, var blocks
//   - 2026-12-19 21:41: a benchmark for each function, convention check
func (p Pool) GemmItems(job *GemmJob, pk Packed, packed []float32, its Span) {
	var (
		tiles  = (job.rows + p.kern.TileRows() - 1) / p.kern.TileRows()
		groups = p.ColumnGroups(job, tiles)
		width  = p.kern.TileWidth()
		panels = (job.cols + width - 1) / width
	)

	for i := its.start; i < its.end; {
		tile, g := i/groups, i%groups
		n := min(its.end-i, groups-g)

		p.GemmRange(job, pk, packed, GemmWork{
			tiles: Span{tile, tile + 1},
			cols: Span{
				g * panels / groups * width,
				min((g+n)*panels/groups*width, job.cols),
			},
		})

		i += n
	}
}

// DirectA tells if the tile kernel reads A where it is, without a copy (Kernels.ReadsA).
// A with aRow 1 (the weight gradient: aK = OC) is always copied. Its k stride is often a
// multiple of 4 KiB (OC 1024, 3072), so the GemmKC cache lines of a block of A share one
// set of the L1 cache and push each other out; the packed copy is in memory order.
// Gemm/columns, one thread: PC avx2 44.6 -> 32.4 ms, kit neon -3 %.
//
// Benchmark: BenchmarkGemm.
//
// Revisions:
//   - 2026-12-25 18:30: initial creation
//   - 2026-12-25 21:00: Kernels.ReadsA without the row stride
func (p Pool) DirectA(job *GemmJob) bool {
	return job.aRow != 1 && p.kern.ReadsA()
}

// RangeBuffers gives the own buffers of a goroutine for n tiles, from own: the packed
// rows of A of a part (one tile if the kernel reads A without a copy) and the edge tile.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
//   - 2026-12-19 10:31: quantized matrices, Q1_0, SWAR decoders, var blocks
//   - 2026-12-22 21:03: less RAM for sample, and the RAM in the --int8 table
//   - 2026-12-25 18:30: DirectA (A with aRow 1 is copied)
func (p Pool) RangeBuffers(job *GemmJob, n int, own *GemmBuffers) Packed {
	var (
		tr     = p.kern.TileRows()
		direct = p.DirectA(job)
	)

	aTiles := min(n, GemmMC/tr)
	if direct {
		aTiles = 1
	}

	aLen, edgeLen := aTiles*tr*min(job.k, GemmKC), tr*p.kern.TileWidth()

	return Packed{
		b:      nil,
		a:      own.Part(aLen),
		edge:   own.Edge(edgeLen),
		tile:   &own.tile,
		direct: direct,
		tr:     tr,
	}
}

// GemmRange does the tiles and columns w of C for all packed blocks of B, in parts of
// GemmMC rows; pk holds the own buffers (RangeBuffers).
//
// Benchmark: BenchmarkMatmulForward, BenchmarkMatmulBackward.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
//   - 2026-12-19 21:41: a benchmark for each function, convention check
func (p Pool) GemmRange(job *GemmJob, pk Packed, packed []float32, w GemmWork) {
	var (
		tr        = pk.tr
		partTiles = GemmMC / tr
		kBlocks   = (job.k + GemmKC - 1) / GemmKC
	)

	for t0 := w.tiles.start; t0 < w.tiles.end; t0 += partTiles {
		sp := Span{t0 * tr, min(min(t0+partTiles, w.tiles.end)*tr, job.rows)}
		if job.init.set {
			job.InitC(sp, w.cols)
		}

		for kb := range kBlocks {
			if !pk.direct {
				p.PackPart(job, pk.a, sp, BlockOf(job, 0, kb))
			}

			for jb := w.cols.start / GemmNC; jb*GemmNC < w.cols.end; jb++ {
				blk, first := p.SubBlock(job, BlockOf(job, jb, kb), w.cols)
				pk.b = BlockFloats(packed, job, blk)[first:]
				p.GemmTiles(job, pk, blk, sp)
			}
		}
	}
}

// InitC writes the start values of C (GemmInit) into the rows sp and the columns cols.
//
// Benchmark: BenchmarkMatmulForward, BenchmarkMatmulBackward.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
//   - 2026-12-19 10:31: quantized matrices, Q1_0, SWAR decoders, var blocks
//   - 2026-12-19 21:41: a benchmark for each function, convention check
func (job *GemmJob) InitC(sp, cols Span) {
	in := job.init

	for r := sp.start; r < sp.end; r++ {
		var (
			at  = r*job.cStride + cols.start
			row = job.c[at : at+cols.end-cols.start]
		)

		if len(in.res) > 0 {
			copy(row, in.res[at:])
		} else {
			clear(row)
		}

		if len(in.bias) > 0 {
			for j, b := range in.bias[cols.start:cols.end] {
				row[j] += b
			}
		}
	}
}

// SubBlock gives the part of block blk in the columns cols, and the index of its first
// packed float in the packed block.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
//   - 2026-12-19 10:31: quantized matrices, Q1_0, SWAR decoders, var blocks
func (p Pool) SubBlock(job *GemmJob, blk Block, cols Span) (Block, int) {
	var (
		start = max(blk.jb, cols.start)
		end   = min(blk.jb+blk.nc, cols.end)
		sub   = Block{jb: start, nc: end - start, kb: blk.kb, kc: blk.kc}
	)

	return sub, (start - blk.jb) * blk.kc
}

// BlockOf gives block (jb, kb) of a product: the columns jb*GemmNC.. and the k values
// kb*GemmKC.., cut at the end of the product.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func BlockOf(job *GemmJob, jb, kb int) Block {
	return Block{
		jb: jb * GemmNC,
		nc: min(GemmNC, job.cols-jb*GemmNC),
		kb: kb * GemmKC,
		kc: min(GemmKC, job.k-kb*GemmKC),
	}
}

// BlockFloats gives the part of the packed buffer for a block: each block has the
// space of a full block, in the order (jb, kb). A part of a block (SubBlock) gives the
// buffer of its block.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
//   - 2026-12-19 10:31: quantized matrices, Q1_0, SWAR decoders, var blocks
func BlockFloats(packed []float32, job *GemmJob, blk Block) []float32 {
	var (
		kBlocks = (job.k + GemmKC - 1) / GemmKC
		n       = (blk.jb/GemmNC*kBlocks + blk.kb/GemmKC) * GemmKC * GemmNC
	)

	return packed[n : n+GemmKC*GemmNC]
}

// Floats gives the buffer of the packed blocks of B with n floats; the values are not
// set. A nil Scratch gives a new buffer.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func (s *Scratch) Floats(n int) []float32 {
	if s == nil {
		return make([]float32, n)
	}

	return Grow(&s.floats, n)
}

// NormSums gives the buffer of the partial sums of LayernormBackward with n floats; the
// values are not set. A nil Scratch gives a new buffer.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func (s *Scratch) NormSums(n int) []float32 {
	if s == nil {
		return make([]float32, n)
	}

	return Grow(&s.norm, n)
}

// OwnBuffers gives the own buffers of one goroutine of a product: buffers of an earlier
// product if there are some, else new buffers. The goroutines of a product thus make
// no new buffers in most calls.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
//   - 2026-12-22 21:03: less RAM for sample, and the RAM in the --int8 table
func (s *Scratch) OwnBuffers() *GemmBuffers {
	if s != nil {
		if b, ok := s.own.Get().(*GemmBuffers); ok {
			return b
		}
	}

	return &GemmBuffers{part: nil, edge: nil, rows: nil, tile: algo.TileArgs{}}
}

// PutBuffers keeps the own buffers of a goroutine for the next product.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func (s *Scratch) PutBuffers(b *GemmBuffers) {
	if s != nil {
		s.own.Put(b)
	}
}

// Part gives the buffer of the packed rows of A with n floats; the values are not set.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func (b *GemmBuffers) Part(n int) []float32 {
	return Grow(&b.part, n)
}

// Edge gives the buffer of the edge tile with n floats; the values are not set.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func (b *GemmBuffers) Edge(n int) []float32 {
	return Grow(&b.edge, n)
}

// Rows gives the buffer of the decoded rows of a quantized B with n floats; the values
// are not set.
//
// Revisions:
//   - 2026-12-22 21:03: initial creation
func (b *GemmBuffers) Rows(n int) []float32 {
	return Grow(&b.rows, n)
}

// Grow gives (*buf)[:n]; it makes a new buffer if *buf has fewer than n floats.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func Grow(buf *[]float32, n int) []float32 {
	if len(*buf) < n {
		*buf = make([]float32, n)
	}

	return (*buf)[:n]
}

// PackB copies the panels sp of the block of B: panel q holds the columns
// jb+q*width..jb+q*width+width-1, k after k; the columns after the end of C are zero.
// Full panels of B with the columns or the k values next to each other use the
// PackPanel or PackColumns kernel of the set.
//
// Benchmark: BenchmarkMatmulForward, BenchmarkMatmulBackward.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
//   - 2026-12-19 10:31: quantized matrices, Q1_0, SWAR decoders, var blocks
//   - 2026-12-19 21:41: a benchmark for each function, convention check
func (p Pool) PackB(job *GemmJob, packed []float32, blk Block, sp Span) {
	width := p.kern.TileWidth()

	if job.bq != nil {
		p.PackQuant(job, packed, blk, sp)

		return
	}

	for q := sp.start; q < sp.end; q++ {
		var (
			panel = packed[q*blk.kc*width : (q+1)*blk.kc*width]
			cols  = min(width, blk.nc-q*width)
			at    = blk.kb*job.bK + (blk.jb+q*width)*job.bJ
		)

		switch {
		case cols == width && job.bJ == 1:
			p.kern.PackPanel(panel, job.b[at:], job.bK, blk.kc)
		case cols == width && job.bK == 1:
			p.kern.PackColumns(panel, job.b[at:], job.bJ, blk.kc)
		case job.bK == 1:
			job.PackColumns(panel, blk, q*width, cols)
		default:
			job.PackRowsOfB(panel, blk, q*width, cols)
		}
	}
}

// PackQuant is PackB for a quantized B (job.bq): for each panel it decodes the k values
// kb..kb+kc-1 of its rows of bq (the columns of B) into a buffer, then writes them with
// the PackColumns kernel (a full panel) or in Go (fewer columns than a tile). kb and kc
// are multiples of the block of bq, because GemmKC and k (the columns of bq) are. The
// buffer is one of the own buffers of the goroutine, thus a product makes no garbage.
//
// Benchmark: BenchmarkQuantForward.
//
// Revisions:
//   - 2026-12-19 10:31: initial creation
//   - 2026-12-19 21:41: a benchmark for each function, convention check
//   - 2026-12-22 17:55: decode quantized rows once for prompts (NEON decode kernels)
//   - 2026-12-22 21:03: less RAM for sample, and the RAM in the --int8 table
func (p Pool) PackQuant(job *GemmJob, packed []float32, blk Block, sp Span) {
	var (
		width = p.kern.TileWidth()
		own   = p.scratch.OwnBuffers()
		rows  = own.Rows(width * blk.kc)
	)

	defer p.scratch.PutBuffers(own)

	for q := sp.start; q < sp.end; q++ {
		var (
			panel = packed[q*blk.kc*width : (q+1)*blk.kc*width]
			j0    = blk.jb + q*width
			cols  = min(width, blk.nc-q*width)
		)

		for jj := range cols {
			p.kern.DecodeRow(job.bq, rows[jj*blk.kc:(jj+1)*blk.kc], j0+jj, blk.kb)
		}

		if cols == width {
			p.kern.PackColumns(panel, rows, blk.kc, blk.kc)

			continue
		}

		for kk := range blk.kc {
			row := panel[kk*width : (kk+1)*width]
			for jj := range cols {
				row[jj] = rows[jj*blk.kc+kk]
			}

			clear(row[cols:])
		}
	}
}

// PackRowsOfB is PackB for one panel with fewer columns than a tile (at the end of C)
// and any strides of B: the panel starts at column j0 of the block and has cols columns.
//
// Benchmark: BenchmarkMatmulForward, BenchmarkMatmulBackward.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
//   - 2026-12-19 10:31: quantized matrices, Q1_0, SWAR decoders, var blocks
//   - 2026-12-19 21:41: a benchmark for each function, convention check
func (job *GemmJob) PackRowsOfB(panel []float32, blk Block, j0, cols int) {
	width := len(panel) / blk.kc

	for kk := range blk.kc {
		var (
			row = panel[kk*width : (kk+1)*width]
			src = (blk.kb+kk)*job.bK + (blk.jb+j0)*job.bJ
		)

		if job.bJ == 1 {
			copy(row[:cols], job.b[src:src+cols])
		} else {
			for jj := range cols {
				row[jj] = job.b[src+jj*job.bJ]
			}
		}

		clear(row[cols:])
	}
}

// The row lengths of the tile kernels (TileRows and TileWidth of the kernel sets) that
// CopyRow copies as arrays.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
const (
	RowLen4  = 4
	RowLen8  = 8
	RowLen12 = 12
	RowLen16 = 16
)

// CopyRow copies src to dst (len(dst) floats). The row lengths of the tile kernels are
// copied as arrays, in place of a call of memmove for each row: the packing copies many
// short rows (4 to 16 floats).
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func CopyRow(dst, src []float32) {
	switch len(dst) {
	case RowLen4:
		*(*[RowLen4]float32)(dst) = *(*[RowLen4]float32)(src)
	case RowLen8:
		*(*[RowLen8]float32)(dst) = *(*[RowLen8]float32)(src)
	case RowLen12:
		*(*[RowLen12]float32)(dst) = *(*[RowLen12]float32)(src)
	case RowLen16:
		*(*[RowLen16]float32)(dst) = *(*[RowLen16]float32)(src)
	default:
		copy(dst, src)
	}
}

// PackColumns is PackRowsOfB for B with columns in memory order (bK = 1, as the weight
// in the forward pass): it reads each column in order and writes it with a stride of
// width. The panel starts at column j0 of the block and has cols columns.
//
// Benchmark: BenchmarkMatmulForward, BenchmarkMatmulBackward.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
//   - 2026-12-19 21:41: a benchmark for each function, convention check
func (job *GemmJob) PackColumns(panel []float32, blk Block, j0, cols int) {
	width := len(panel) / blk.kc

	for jj := range width {
		if jj >= cols {
			for kk := range blk.kc {
				panel[kk*width+jj] = 0
			}

			continue
		}

		start := (blk.jb+j0+jj)*job.bJ + blk.kb
		for kk, v := range job.b[start : start+blk.kc] {
			panel[kk*width+jj] = v
		}
	}
}

// GemmTiles does the tiles of C in the rows sp for one packed block; pk.a holds the rows
// sp of A for the k values of the block (PackPart). The full tiles of a row of tiles
// with packed B are one call of the kernel (FullPanels); the others one call each.
//
// Benchmark: BenchmarkMatmulForward, BenchmarkMatmulBackward.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
//   - 2026-12-19 10:31: quantized matrices, Q1_0, SWAR decoders, var blocks
//   - 2026-12-19 21:41: a benchmark for each function, convention check
//   - 2026-12-22 21:03: less RAM for sample, and the RAM in the --int8 table
func (p Pool) GemmTiles(job *GemmJob, pk Packed, blk Block, sp Span) {
	var (
		width = p.kern.TileWidth()
		tr    = p.kern.TileRows()
	)
	// one TileArgs for all tiles, from the own buffers of the goroutine: the kernel is a
	// function value, so the TileArgs is on the heap, and one for each call would be a new
	// heap object for each call
	row := TileRow{
		t:    pk.tile,
		a:    TileOfA{a: nil, row: 0, step: 0},
		i:    0,
		rows: 0,
		q:    0,
	}

	for i := sp.start; i < sp.end; i += tr {
		row.i, row.rows = i, min(tr, sp.end-i)
		row.a = job.TileA(pk, blk, Span{i, i + row.rows}, i-sp.start)

		for row.q = p.FullPanels(job, pk, blk, row); row.q*width < blk.nc; row.q++ {
			p.OneTile(job, pk, blk, row)
		}
	}
}

// TileRow is one row of tiles in GemmTiles: the TileArgs of the kernel, the A of the
// row, its first row i of C, its number of rows and the current panel q.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
type TileRow struct {
	t          *algo.TileArgs
	a          TileOfA
	i, rows, q int
}

// FullPanels does the full tiles of a row of tiles in one call of the kernel (TileArgs
// panels), if B is packed, and gives their number (0 if it does not).
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func (p Pool) FullPanels(job *GemmJob, pk Packed, blk Block, row TileRow) int {
	full := blk.nc / p.kern.TileWidth()
	if row.rows != p.kern.TileRows() || full == 0 || p.DirectB(job) {
		return 0
	}

	t := row.t
	t.SetC(job.c[row.i*job.cStride+blk.jb:], job.cStride)
	row.a.Set(t)
	t.SetK(blk.kc)
	t.SetB(pk.b, p.kern.TileWidth())
	t.SetPanels(full)
	p.kern.Tile(t)
	t.SetPanels(1)

	return full
}

// OneTile does tile row.q of a row of tiles: the kernel of the set, the narrow kernel or
// EdgeTile.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func (p Pool) OneTile(job *GemmJob, pk Packed, blk Block, row TileRow) {
	width := p.kern.TileWidth()
	t, q := row.t, row.q
	cols := min(width, blk.nc-q*width)

	t.SetC(job.c[row.i*job.cStride+blk.jb+q*width:], job.cStride)
	row.a.Set(t)
	t.SetK(blk.kc)

	if cols == width && p.DirectB(job) {
		t.SetB(job.b[blk.kb*job.bK+blk.jb+q*width:], job.bK)
	} else {
		t.SetB(pk.b[q*blk.kc*width:], width)
	}

	switch full := row.rows == p.kern.TileRows(); {
	case full && cols == width:
		p.kern.Tile(t)
	case full && cols == p.kern.NarrowWidth():
		p.kern.Narrow(t)
	default:
		p.EdgeTile(t, pk.edge, row.rows, cols)
	}
}

// TileOfA is the A of one tile for the kernel: A(r, k) is at a[r*row + k*step].
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
type TileOfA struct {
	a         []float32
	row, step int
}

// Set gives the A of the tile to the kernel.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func (ta TileOfA) Set(t *algo.TileArgs) {
	t.SetA(ta.a, ta.row, ta.step)
}

// TileA gives the A of the tile with the rows sp for the block. The tile starts at row
// part of the packed part. With pk.direct it is A itself; a tile with fewer rows than
// the kernel is copied into pk.a.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func (job *GemmJob) TileA(pk Packed, blk Block, sp Span, part int) TileOfA {
	tr := pk.tr

	switch {
	case pk.direct && sp.end-sp.start == tr:
		return TileOfA{
			a:    job.a[sp.start*job.aRow+blk.kb*job.aK:],
			row:  job.aRow,
			step: job.aK,
		}
	case pk.direct:
		ap := pk.a[:tr*blk.kc]
		job.PackA(ap, sp.start, sp.end-sp.start, blk)

		return TileOfA{a: ap, row: 1, step: tr}
	default:
		return TileOfA{a: pk.a[part*blk.kc : (part+tr)*blk.kc], row: 1, step: tr}
	}
}

// PackPart copies the rows sp of A for the k values of the block: tile after tile, each
// as PackA. A full tile of A with the rows in memory order (aK 1) uses the PackRows
// kernel of the set (a transpose in registers with neon).
//
// Benchmark: BenchmarkMatmulForward, BenchmarkMatmulBackward.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
//   - 2026-12-19 10:31: quantized matrices, Q1_0, SWAR decoders, var blocks
//   - 2026-12-19 21:41: a benchmark for each function, convention check
func (p Pool) PackPart(job *GemmJob, ap []float32, sp Span, blk Block) {
	tr := p.kern.TileRows()

	for i := sp.start; i < sp.end; i += tr {
		var (
			n    = (i - sp.start) * blk.kc
			rows = min(tr, sp.end-i)
		)

		if rows == tr && job.aK == 1 {
			a := job.a[i*job.aRow+blk.kb:]
			p.kern.PackRows(ap[n:n+tr*blk.kc], a, job.aRow, blk.kc)

			continue
		}

		job.PackA(ap[n:n+tr*blk.kc], i, rows, blk)
	}
}

// PackA copies the rows i..i+rows-1 of A for the k values of the block: ap[k*tr + r];
// the rows after the end of C are zero.
//
// Benchmark: BenchmarkMatmulForward, BenchmarkMatmulBackward.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
//   - 2026-12-19 10:31: quantized matrices, Q1_0, SWAR decoders, var blocks
//   - 2026-12-19 21:41: a benchmark for each function, convention check
func (job *GemmJob) PackA(ap []float32, i, rows int, blk Block) {
	tr := len(ap) / blk.kc

	switch {
	case job.aRow == 1:
		for kk := range blk.kc {
			var (
				src = i + (blk.kb+kk)*job.aK
				dst = ap[kk*tr : (kk+1)*tr]
			)
			CopyRow(dst[:rows], job.a[src:src+rows])
			clear(dst[rows:])
		}
	case job.aK == 1:
		job.PackRows(ap, i, rows, blk)
	default:
		job.PackAStrided(ap, i, rows, blk)
	}
}

// PackRows is PackA for A with rows in memory order (aK = 1): it reads each row in order
// and writes it with a stride of the tile rows. PackPart uses it for the tiles at the
// end of C (fewer rows than a tile).
//
// Benchmark: BenchmarkMatmulForward, BenchmarkMatmulBackward.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
//   - 2026-12-19 21:41: a benchmark for each function, convention check
func (job *GemmJob) PackRows(ap []float32, i, rows int, blk Block) {
	tr := len(ap) / blk.kc

	for r := range tr {
		if r >= rows {
			for kk := range blk.kc {
				ap[kk*tr+r] = 0
			}

			continue
		}

		start := (i+r)*job.aRow + blk.kb
		for kk, v := range job.a[start : start+blk.kc] {
			ap[kk*tr+r] = v
		}
	}
}

// PackAStrided is PackA for any strides of A.
//
// Benchmark: BenchmarkGemm.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
//   - 2026-12-19 10:31: quantized matrices, Q1_0, SWAR decoders, var blocks
//   - 2026-12-19 21:41: a benchmark for each function, convention check
func (job *GemmJob) PackAStrided(ap []float32, i, rows int, blk Block) {
	tr := len(ap) / blk.kc

	for kk := range blk.kc {
		var (
			dst = ap[kk*tr : (kk+1)*tr]
			src = i*job.aRow + (blk.kb+kk)*job.aK
		)

		for r := range rows {
			dst[r] = job.a[src+r*job.aRow]
		}

		clear(dst[rows:])
	}
}

// EdgeTile does a tile at the edge of C (rows x cols, less than a full tile) with the
// kernel of the set (the narrow kernel if the columns fit): it copies the part of C into
// the tile buf, runs the kernel and copies the part back. Packed A and B are zero after
// the end of C, so the other values of buf are not used.
//
// Benchmark: BenchmarkMatmulForward, BenchmarkMatmulBackward.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
//   - 2026-12-19 10:31: quantized matrices, Q1_0, SWAR decoders, var blocks
//   - 2026-12-19 21:41: a benchmark for each function, convention check
func (p Pool) EdgeTile(t *algo.TileArgs, buf []float32, rows, cols int) {
	var (
		width = p.kern.TileWidth()
		tile  = p.kern.Tile
	)

	if cols <= p.kern.NarrowWidth() {
		width = p.kern.NarrowWidth()
		tile = p.kern.Narrow
	}

	c, stride := t.C()
	buf = buf[:p.kern.TileRows()*width]

	clear(buf)

	for r := range rows {
		copy(buf[r*width:r*width+cols], c[r*stride:r*stride+cols])
	}

	t.SetC(buf, width)
	tile(t)

	for r := range rows {
		copy(c[r*stride:r*stride+cols], buf[r*width:r*width+cols])
	}
}
