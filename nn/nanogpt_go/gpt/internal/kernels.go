package internal

// The layer kernels: the forward pass and the backward pass of each layer of GPT-2.
// All tensors are flat []float32 slices in row-major order, as in PyTorch.
// A backward kernel adds (+=) its gradients into the gradient slices.

import (
	"math"

	"github.com/thebagchi/jexp/nn/nanogpt_go/simd/algo"
)

// TileRows is the number of rows that a matmul kernel does in one pass.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
const (
	TileRows = algo.TileRows
)

// QkvParts is the number of vectors that c_attn makes for each token: q, k and v.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
const (
	QkvParts = 3
)

// PartK and PartV are the positions of k and v in the output of c_attn (q is 0).
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
const (
	PartK = 1
	PartV = 2
)

// MlpRatio is the width of the MLP hidden layer, as a multiple of n_embd.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
const (
	MlpRatio = 4
)

// LnEps is the epsilon of layernorm, as in nn.LayerNorm.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
const (
	LnEps = 1e-5
)

// Pool is the number of goroutines of a kernel, the kernel set and the buffers. The
// goroutines after the first one are in team; a Pool without a team uses one goroutine.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
//   - 2026-12-22 13:32: 8-bit activations with integer dot products (--int8)
type Pool struct {
	threads int
	kern    *algo.Kernels
	scratch *Scratch
	team    *Team
	intDot  bool
}

// ChunksPerThread is the number of parts of a ParallelFor range for each thread. The
// guided parts of ParallelForGuided (Team.RunGuided) are the items that are left divided
// by GuidedSplit times the threads, at least 1/GuidedMin of the items of a thread. On the
// Jetson Orin Nano (GPT-2 --int8, tokens/s) at 3 threads: Q4 154.6 -> 167.5, Q8 118.8 ->
// 125.8, Q1 152.0 -> 157.2 against 4 fixed parts for each thread; at 6 threads the same
// (the threads share the memory). Split 2, or a smallest part of 1/4 or 1/16, was slower.
// For all regions, the guided parts made the training of the README model 3% slower at
// 6 threads: only the matmul of few rows uses them.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
//   - 2026-12-24 07:15: guided parts for the matmul of few rows (ParallelForGuided)
const (
	ChunksPerThread = 4
	GuidedSplit     = 1
	GuidedMin       = 8
)

// Span is the range start..end-1 of rows (or columns) that one goroutine does.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
type Span struct {
	start, end int
}

// Dims is the shape of a batch: B rows of T tokens, C channels and NH attention heads.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
type Dims struct {
	pool Pool

	b, t, c, nh int
}

// Rows is the shape of a matrix with N rows of C values.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
type Rows struct {
	pool Pool

	n, c int
}

// MatmulDims is the shape of a matmul: N rows of C inputs give N rows of OC outputs.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
type MatmulDims struct {
	pool Pool

	n, c, oc int
}

// Affine is the weight and the bias of a layer; the bias is empty if the model has no bias.
// A quantized weight is in q (then weight is empty).
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
//   - 2026-12-19 10:31: quantized matrices, Q1_0, SWAR decoders, var blocks
type Affine struct {
	weight, bias []float32
	q            *algo.QMatrix
}

// NewAffine gives the float32 weight and the bias of a layer.
//
// Revisions:
//   - 2026-12-19 10:31: initial creation
func NewAffine(weight, bias []float32) Affine {
	return Affine{weight: weight, bias: bias, q: nil}
}

// Embedding is the token embedding (wte, float32 or quantized in q) and the position
// embedding (wpe).
//
// Revisions:
//   - 2026-12-19 10:31: initial creation
//   - 2026-12-22 22:23: KV cache for Generate
type Embedding struct {
	wte, wpe []float32
	q        *algo.QMatrix
	start    int
}

// GradIO is the gradient that comes into a layer (dout) and the gradient that the layer
// adds for its input (dinp).
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
type GradIO struct {
	dinp, dout []float32
}

// NormSaved is the input of a layernorm, and the mean and 1/std that its forward pass
// keeps for the backward pass.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
type NormSaved struct {
	inp, mean, rstd []float32
}

// AttSaved is what the attention backward pass reads: the q, k, v vectors and the
// softmax weights of the forward pass.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
type AttSaved struct {
	qkv, att []float32
}

// NewPool makes a Pool of n goroutines with the kernel set kern; the goroutines after
// the first one are in a new Team.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
//   - 2026-12-22 13:32: 8-bit activations with integer dot products (--int8)
//   - 2026-12-26 01:00: the scratch from NewScratch
func NewPool(n int, kern *algo.Kernels) Pool {
	return Pool{
		threads: n,
		kern:    kern,
		scratch: NewScratch(),
		team:    NewTeam(n - 1),
		intDot:  false,
	}
}

// ParallelFor cuts the range 0..n-1 into ChunksPerThread parts for each thread and runs
// fn on the parts: each goroutine of the Pool (the caller is one of them) takes the next
// part until none is left. A goroutine that the OS stops for a time thus does fewer
// parts, and the others do not wait for it.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func (p Pool) ParallelFor(n int, fn func(start, end int)) {
	workers := min(p.threads, n)
	if workers <= 1 || p.team == nil {
		fn(0, n)

		return
	}

	chunk := max(1, (n+workers*ChunksPerThread-1)/(workers*ChunksPerThread))
	p.team.Run(n, chunk, fn)
}

// ParallelForGuided is ParallelFor with guided parts (Team.RunGuided): the items that are
// left divided by GuidedSplit times the threads, at least 1/GuidedMin of the items of a
// thread.
//
// Revisions:
//   - 2026-12-24 07:15: initial creation
func (p Pool) ParallelForGuided(n int, fn func(start, end int)) {
	workers := min(p.threads, n)
	if workers <= 1 || p.team == nil {
		fn(0, n)

		return
	}

	chunk := max(1, (n+workers*GuidedMin-1)/(workers*GuidedMin))
	p.team.RunGuided(n, chunk, workers*GuidedSplit, fn)
}

// Zeroed sets all values of x to zero with all goroutines and returns x.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func (p Pool) Zeroed(x []float32) []float32 {
	p.ParallelFor(len(x), func(s, e int) {
		clear(x[s:e])
	})

	return x
}

// RowOf gives row i of a matrix with rows of n values.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
//   - 2026-12-26 05:00: any element type (the float16 rows of the KV cache)
func RowOf[T any](x []T, i, n int) []T {
	return x[i*n : (i+1)*n : (i+1)*n]
}

// EncoderForward adds the token embedding and the position embedding:
// out[b,t,:] = wte[inp[b,t],:] + wpe[start+t,:]. A quantized wte row is decoded into out
// first.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
//   - 2026-12-19 10:31: quantized matrices, Q1_0, SWAR decoders, var blocks
//   - 2026-12-22 17:55: decode quantized rows once for prompts (NEON decode kernels)
//   - 2026-12-22 22:23: KV cache for Generate
//   - 2026-12-28 00:30: a Task in place of a closure (no garbage)
func (d Dims) EncoderForward(out []float32, e Embedding, inp []int32) {
	var (
		tp = &d.pool.scratch.tasks.encoder
		t  = tp.Get()
	)

	t.args = EncoderArgs{d: d, out: out, e: e, inp: inp}
	d.pool.ParallelFor(d.b*d.t, t.fn)
	tp.Put(t)
}

// EncoderArgs are the arguments of the Task of EncoderForward.
//
// Revisions:
//   - 2026-12-28 00:30: initial creation
type EncoderArgs struct {
	d   Dims
	out []float32
	e   Embedding
	inp []int32
}

// Part calculates the positions s..e-1 of EncoderForward.
//
// Benchmark: BenchmarkEncoderForward.
//
// Revisions:
//   - 2026-12-28 00:30: initial creation (from EncoderForward)
func (a *EncoderArgs) Part(s, end int) {
	var (
		d   = a.d
		emb = a.e
	)

	for i := s; i < end; i++ {
		var (
			o = RowOf(a.out, i, d.c)
			p = RowOf(emb.wpe, emb.start+i%d.t, d.c)[:len(o)]
		)

		if emb.q != nil {
			d.pool.kern.DecodeRow(emb.q, o, int(a.inp[i]), 0)

			for j := range o {
				o[j] += p[j]
			}

			continue
		}

		w := RowOf(emb.wte, int(a.inp[i]), d.c)[:len(o)]
		for j := range o {
			o[j] = w[j] + p[j]
		}
	}
}

// EncoderBackward adds the gradient of each position to the rows of wte and wpe that
// the position used.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
//   - 2026-12-19 10:31: quantized matrices, Q1_0, SWAR decoders, var blocks
func (d Dims) EncoderBackward(dwte, dwpe, dout []float32, inp []int32) {
	for i := range d.b * d.t {
		var (
			g = RowOf(dout, i, d.c)
			w = RowOf(dwte, int(inp[i]), d.c)[:len(g)]
			p = RowOf(dwpe, i%d.t, d.c)[:len(g)]
		)

		for j, v := range g {
			w[j] += v
			p[j] += v
		}
	}
}

// SumLanes is the number of partial maxima in RowMax: the CPU compares into independent
// values at the same time.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
const (
	SumLanes = 4
)

// LayernormForward normalizes each row of sv.inp to mean 0 and variance 1, then applies
// the weight and the bias (the NormForward kernel of the set). It writes the mean and
// 1/std of each row into sv.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
//   - 2026-12-28 00:30: a Task in place of a closure (no garbage)
func (r Rows) LayernormForward(out []float32, sv NormSaved, p Affine) {
	var (
		tp = &r.pool.scratch.tasks.norm
		t  = tp.Get()
	)

	t.args = NormRowsArgs{r: r, out: out, sv: sv, p: p}
	r.pool.ParallelFor(r.n, t.fn)
	tp.Put(t)
}

// NormRowsArgs are the arguments of the Task of LayernormForward.
//
// Revisions:
//   - 2026-12-28 00:30: initial creation
type NormRowsArgs struct {
	r   Rows
	out []float32
	sv  NormSaved
	p   Affine
}

// Part normalizes the rows s..e-1 (LayernormForward), with algo.NormArgs from the scratch.
//
// Benchmark: BenchmarkLayernormForward.
//
// Revisions:
//   - 2026-12-28 00:30: initial creation (from LayernormForward)
func (a *NormRowsArgs) Part(s, e int) {
	var (
		r       = a.r
		pool    = &r.pool.scratch.tasks.normArg
		n, ok   = pool.Get().(*algo.NormArgs)
		sv, out = a.sv, a.out
	)

	if !ok {
		n = new(algo.NormArgs)
	}

	for i := s; i < e; i++ {
		n.SetRow(RowOf(sv.inp, i, r.c), a.p.weight)
		n.SetForward(RowOf(out, i, r.c), a.p.bias, LnEps)
		r.pool.kern.NormForward(n)
		sv.mean[i], sv.rstd[i] = n.Stats()
	}

	pool.Put(n)
}

// LayernormBackward adds the gradients of LayernormForward: g.dinp for the input, dp for
// the weight and the bias. One parallel region does both: the rows are cut into parts,
// each part adds the weight and bias gradients of its rows into its own two rows of a
// buffer (Scratch.NormSums), and the caller adds these rows to dp at the end.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
//   - 2026-12-19 10:31: quantized matrices, Q1_0, SWAR decoders, var blocks
func (r Rows) LayernormBackward(g GradIO, dp, p Affine, sv NormSaved) {
	var (
		parts = min(r.n, r.pool.threads*ChunksPerThread)
		sums  = r.pool.scratch.NormSums(NormSumRows * parts * r.c)
	)

	r.pool.ParallelFor(parts, func(s, e int) {
		for b := s; b < e; b++ {
			dw, db := r.NormPart(sums, b)
			a := new(algo.NormArgs)

			clear(dw)
			clear(db)

			for i := b * r.n / parts; i < (b+1)*r.n/parts; i++ {
				a.SetRow(RowOf(sv.inp, i, r.c), p.weight)
				a.SetBackward(RowOf(g.dinp, i, r.c), RowOf(g.dout, i, r.c), dw, db)
				a.SetStats(sv.mean[i], sv.rstd[i])
				r.pool.kern.NormBackward(a)
			}
		}
	})

	for b := range parts {
		dw, db := r.NormPart(sums, b)

		for j, v := range dw {
			dp.weight[j] += v
		}

		if len(dp.bias) > 0 {
			for j, v := range db {
				dp.bias[j] += v
			}
		}
	}
}

// NormSumRows is the number of rows of each part in the partial sums of
// LayernormBackward: the weight gradient and the bias gradient.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
const (
	NormSumRows = 2
)

// NormPart gives the two rows of part b in the partial sums of LayernormBackward: the
// weight gradient and the bias gradient.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func (r Rows) NormPart(sums []float32, b int) ([]float32, []float32) {
	at := NormSumRows * b * r.c

	return sums[at : at+r.c], sums[at+r.c : at+NormSumRows*r.c]
}

// ColumnsArgs are the arguments of the Task of ForwardAdd with few rows: x holds the 8-bit
// blocks of inp for the integer dot products, or is empty.
//
// Revisions:
//   - 2026-12-28 00:30: initial creation
type ColumnsArgs struct {
	d             MatmulDims
	out, inp, res []float32
	p             Affine
	x             algo.QVector
}

// Part calculates the groups s..e-1 of TileRows output columns of ForwardAdd and adds
// res to them.
//
// Benchmark: BenchmarkQuantForward.
//
// Revisions:
//   - 2026-12-28 00:30: initial creation (from ForwardAdd)
func (a *ColumnsArgs) Part(s, e int) {
	var (
		d  = a.d
		sp = Span{s * TileRows, min(e*TileRows, d.oc)}
	)

	if a.x.Len() > 0 {
		d.ForwardColumnsInt(sp, a.out, a.x, a.p)
	} else {
		d.ForwardColumns(sp, a.out, a.inp, a.p)
	}

	d.AddColumns(sp, a.out, a.res)
}

// Forward calculates out = inp x weight^T + bias, with inp (N, C), weight (OC, C),
// bias (OC) or empty, out (N, OC).
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func (d MatmulDims) Forward(out, inp []float32, p Affine) {
	d.ForwardAdd(out, inp, nil, p)
}

// ForwardAdd calculates out = res + inp x weight^T + bias, as Forward; res (N, OC) is
// the residual stream, or empty.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
//   - 2026-12-19 10:31: quantized matrices, Q1_0, SWAR decoders, var blocks
//   - 2026-12-22 13:32: 8-bit activations with integer dot products (--int8)
//   - 2026-12-24 07:15: guided parts for the matmul of few rows (ParallelForGuided)
//   - 2026-12-28 00:30: a Task in place of a closure (no garbage)
func (d MatmulDims) ForwardAdd(out, inp, res []float32, p Affine) {
	// few rows (sampling, one token): each goroutine owns a range of output columns
	if d.n < TileRows*d.pool.threads {
		var (
			tp = &d.pool.scratch.tasks.columns
			t  = tp.Get()
		)

		t.args = ColumnsArgs{
			d: d, out: out, inp: inp, res: res, p: p, x: d.IntInput(inp, p),
		}
		d.pool.ParallelForGuided((d.oc+TileRows-1)/TileRows, t.fn)
		tp.Put(t)

		return
	}
	// many rows: the blocked product with the start value res + bias
	d.pool.Gemm(&GemmJob{
		c: out[:d.n*d.oc], cStride: d.oc, a: inp, aRow: d.c, aK: 1,
		b: p.weight, bK: 1, bJ: d.c, rows: d.n, cols: d.oc, k: d.c,
		init: GemmInit{res: res, bias: p.bias, set: true}, bq: p.q,
	})
}

// AddColumns adds the columns sp of res to out, for all rows (nothing if res is empty).
//
// Benchmark: BenchmarkMatmulForward.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
//   - 2026-12-19 21:41: a benchmark for each function, convention check
func (d MatmulDims) AddColumns(sp Span, out, res []float32) {
	if len(res) == 0 {
		return
	}

	for i := range d.n {
		row := out[i*d.oc+sp.start : i*d.oc+sp.end]
		for j, v := range res[i*d.oc+sp.start : i*d.oc+sp.end] {
			row[j] += v
		}
	}
}

// DotTile holds the 4 sums of a dot4, the arguments of the quantized dot4 kernel, the 4
// weight rows of the dot4 as float32 values (Rows, nil for the quantized kernel) and the
// memory for decoded rows (Decoded); one tile for each call of ForwardColumns, so that
// the kernel arguments are one heap object for the call and not one for each dot4.
//
// Revisions:
//   - 2026-12-19 10:31: initial creation
//   - 2026-12-22 17:55: decode quantized rows once for prompts (NEON decode kernels)
type DotTile struct {
	Sums    [TileRows]float32
	Q       algo.QDotArgs
	Rows    []float32
	Decoded []float32
}

// DecodeRows and DecodeRowsQ1 are the smallest numbers of input rows for which
// ForwardColumns decodes the 4 rows of a quantized weight one time into float32 values
// (then the float32 dot4 kernel for each input row): Q8 and Q4, and Q1. With fewer input
// rows the quantized dot4 kernel is faster: it decodes the weights in registers again for
// each input row. Measured on the Jetson Orin Nano with the NEON decode kernels.
//
// Revisions:
//   - 2026-12-22 17:55: initial creation
const (
	DecodeRows   = 2
	DecodeRowsQ1 = 4
)

// IntInput gives the input rows as 8-bit blocks for the integer dot products, or an
// empty QVector for the float32 products. The blocks are made here, one time for all the
// parts of the columns, when the integer dot products are on (Pool) and the weight is Q8
// or Q4.
//
// Revisions:
//   - 2026-12-22 13:32: initial creation
//   - 2026-12-23 19:48: GELU and the Q8 blocks of c_proj in the parts of c_fc
//   - 2026-12-25 00:30: the EncodeBlocks kernel of the pool (NEON Q8 blocks)
func (d MatmulDims) IntInput(inp []float32, p Affine) algo.QVector {
	if !d.pool.intDot || p.q == nil || !p.q.Kind().IntDot() {
		return algo.QVector{}
	}

	var (
		s  = d.pool.scratch
		in = inp[:d.n*d.c]
	)

	// ForwardGelu made the blocks of in: they are used one time
	if len(in) > 0 && len(s.aheadOf) == len(in) && &s.aheadOf[0] == &in[0] {
		s.acts, s.ahead = s.ahead, s.acts
	} else {
		s.acts.Set(d.pool.kern, in)
	}

	s.aheadOf = nil

	return s.acts
}

// ForwardGelu calculates out = inp x weight^T + bias (Forward) and gelu = GELU(out)
// (GeluForward). With few rows the parts of the product (multiples of QBlock8 columns)
// calculate the GELU of their columns, and with the integer dot products also the 8-bit
// blocks of gelu for the next product (IntInput): no region for the GELU, and no
// conversion of gelu on one goroutine. The next product (c_proj of the MLP) has the kind
// of this one.
//
// Benchmark: BenchmarkQuantForward.
//
// Revisions:
//   - 2026-12-23 19:48: initial creation
//   - 2026-12-24 07:15: guided parts for the matmul of few rows (ParallelForGuided)
//   - 2026-12-25 00:30: the EncodeBlocks kernel of the pool (NEON Q8 blocks)
//   - 2026-12-28 00:30: a Task in place of a closure (no garbage)
func (d MatmulDims) ForwardGelu(out, gelu, inp []float32, p Affine) {
	if d.n >= TileRows*d.pool.threads || d.oc%algo.QBlock8 != 0 {
		d.Forward(out, inp, p)
		d.pool.GeluForward(gelu, out)

		return
	}

	var (
		s  = d.pool.scratch
		tp = &s.tasks.gelu
		t  = tp.Get()
		x  = d.IntInput(inp, p)
	)

	if x.Len() > 0 {
		s.ahead.SetLen(d.n * d.oc)
	}

	t.args = GeluArgs{d: d, out: out, gelu: gelu, inp: inp, p: p, x: x}
	d.pool.ParallelForGuided(d.oc/algo.QBlock8, t.fn)
	tp.Put(t)

	if x.Len() > 0 {
		s.aheadOf = gelu[:d.n*d.oc]
	}
}

// GeluArgs are the arguments of the Task of ForwardGelu: x holds the 8-bit blocks of inp
// for the integer dot products, or is empty (then the parts make no blocks of gelu).
//
// Revisions:
//   - 2026-12-28 00:30: initial creation
type GeluArgs struct {
	d              MatmulDims
	out, gelu, inp []float32
	p              Affine
	x              algo.QVector
}

// Part calculates the blocks b..e-1 of QBlock8 output columns of ForwardGelu, their GELU
// and, with the integer dot products, their 8-bit blocks for the next product.
//
// Benchmark: BenchmarkQuantForward.
//
// Revisions:
//   - 2026-12-28 00:30: initial creation (from ForwardGelu)
func (a *GeluArgs) Part(b, e int) {
	var (
		d     = a.d
		sp    = Span{b * algo.QBlock8, e * algo.QBlock8}
		ahead = a.x.Len() > 0
	)

	if ahead {
		d.ForwardColumnsInt(sp, a.out, a.x, a.p)
	} else {
		d.ForwardColumns(sp, a.out, a.inp, a.p)
	}

	for i := range d.n {
		var (
			r = a.out[i*d.oc+sp.start : i*d.oc+sp.end]
			g = a.gelu[i*d.oc+sp.start : i*d.oc+sp.end]
		)

		d.pool.kern.GeluForward(g, r)

		if ahead {
			d.pool.scratch.ahead.SetPart(d.pool.kern, g, i*d.oc+sp.start)
		}
	}
}

// Tile gives a DotTile of an earlier call, or a new one. Give it back with PutTile.
//
// Revisions:
//   - 2026-12-22 13:32: initial creation
func (s *Scratch) Tile() *DotTile {
	t, ok := s.tiles.Get().(*DotTile)
	if !ok {
		t = new(DotTile)
	}

	return t
}

// PutTile keeps t for the next call.
//
// Revisions:
//   - 2026-12-22 13:32: initial creation
func (s *Scratch) PutTile(t *DotTile) {
	s.tiles.Put(t)
}

// ForwardColumns calculates the output columns in sp for all rows.
//
// Benchmark: BenchmarkMatmulForward.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
//   - 2026-12-19 10:31: quantized matrices, Q1_0, SWAR decoders, var blocks
//   - 2026-12-19 21:41: a benchmark for each function, convention check
//   - 2026-12-22 13:32: 8-bit activations with integer dot products (--int8)
//   - 2026-12-22 17:55: decode quantized rows once for prompts (NEON decode kernels)
func (d MatmulDims) ForwardColumns(sp Span, out, inp []float32, p Affine) {
	t := d.pool.scratch.Tile()
	defer d.pool.scratch.PutTile(t)

	o := sp.start
	for ; o+TileRows <= sp.end; o += TileRows {
		// the 4 weight rows o..o+3 stay in the cache for all input rows
		d.SetRows(p, o, t)

		for i := range d.n {
			d.Dot4(p, o, RowOf(inp, i, d.c), t)
			row := out[i*d.oc+o : i*d.oc+o+TileRows]

			for k, v := range t.Sums {
				if len(p.bias) > 0 {
					v += p.bias[o+k]
				}

				row[k] = v
			}
		}
	}

	for ; o < sp.end; o++ {
		for i := range d.n {
			out[i*d.oc+o] = d.Dot(i, o, inp, p)
		}
	}
}

// ForwardColumnsInt is ForwardColumns with the integer dot products: x holds the input
// rows as 8-bit blocks (IntInput), p.q is Q8 or Q4.
//
// Benchmark: BenchmarkQuantForward.
//
// Revisions:
//   - 2026-12-22 13:32: initial creation
//   - 2026-12-23 17:46: integer dot4 writes the sums into the output
func (d MatmulDims) ForwardColumnsInt(sp Span, out []float32, x algo.QVector, p Affine) {
	t := d.pool.scratch.Tile()
	defer d.pool.scratch.PutTile(t)

	o := sp.start
	if o+TileRows <= sp.end {
		p.q.Dot4IntArgs(&t.Q, o, x.Part(0, d.c), &t.Sums)
	}

	// the kernel writes the 4 sums into out: a copy through t.Sums waits for the end of
	// the kernel, and the next kernel call does not start before the copy
	for ; o+TileRows <= sp.end; o += TileRows {
		if o > sp.start {
			t.Q.NextRows()
		}

		for i := range d.n {
			t.Q.SetIntX(x.Part(i*d.c, (i+1)*d.c), (*[TileRows]float32)(out[i*d.oc+o:]))
			d.pool.kern.Dot4Int(&t.Q)
		}
	}

	// t goes back to the scratch: no pointer into out stays in it
	t.Q = algo.QDotArgs{}

	for ; o < sp.end; o++ {
		for i := range d.n {
			out[i*d.oc+o] = p.q.DotRowInt(o, x.Part(i*d.c, (i+1)*d.c))
		}
	}

	if len(p.bias) > 0 {
		for i := range d.n {
			AddBias(out[i*d.oc+sp.start:i*d.oc+sp.end], p.bias[sp.start:sp.end])
		}
	}
}

// AddBias adds bias to row; len(bias) must be len(row).
//
// No benchmark: BenchmarkQuantForward measures it with ForwardColumnsInt.
//
// Revisions:
//   - 2026-12-23 17:46: initial creation
func AddBias(row, bias []float32) {
	bias = bias[:len(row)]
	for k := range row {
		row[k] += bias[k]
	}
}

// SetRows sets t.Rows to the weight rows o..o+3 as float32 values: the rows of a float32
// weight, or, with at least DecodeRows input rows (DecodeRowsQ1 for Q1), the rows of a
// quantized weight decoded into t.Decoded. With fewer input rows t.Rows is nil for a
// quantized weight.
//
// Benchmark: BenchmarkQuantForward.
//
// Revisions:
//   - 2026-12-22 17:55: initial creation
func (d MatmulDims) SetRows(p Affine, o int, t *DotTile) {
	switch {
	case p.q == nil:
		t.Rows = p.weight[o*d.c:]
	case d.n >= DecodeRows && (d.n >= DecodeRowsQ1 || p.q.Kind() != algo.QKindQ1):
		t.Rows = Grow(&t.Decoded, TileRows*d.c)
		for k := range TileRows {
			d.pool.kern.DecodeRow(p.q, t.Rows[k*d.c:(k+1)*d.c], o+k, 0)
		}
	default:
		t.Rows = nil
	}
}

// Dot4 sets t.Sums to the output columns o..o+3 of the input row x: the dot4 kernel of the
// set with the rows t.Rows (SetRows), or the quantized dot4 kernel if t.Rows is nil.
//
// Revisions:
//   - 2026-12-19 10:31: initial creation
//   - 2026-12-22 17:55: decode quantized rows once for prompts (NEON decode kernels)
func (d MatmulDims) Dot4(p Affine, o int, x []float32, t *DotTile) {
	if t.Rows == nil {
		p.q.Dot4QArgs(&t.Q, o, x, &t.Sums)
		d.pool.kern.Dot4Q(&t.Q)

		return
	}

	d.pool.kern.Dot4(t.Rows, d.c, x, &t.Sums)
}

// Dot calculates one output value of the matmul: row i, column o.
//
// Benchmark: BenchmarkMatmulForward.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
//   - 2026-12-19 10:31: quantized matrices, Q1_0, SWAR decoders, var blocks
//   - 2026-12-19 21:41: a benchmark for each function, convention check
func (d MatmulDims) Dot(i, o int, inp []float32, p Affine) float32 {
	x := RowOf(inp, i, d.c)

	var sum float32
	if len(p.bias) > 0 {
		sum = p.bias[o]
	}

	if p.q != nil {
		return sum + p.q.DotRow(o, x)
	}

	w := RowOf(p.weight, o, d.c)[:len(x)]
	for j, v := range x {
		sum += v * w[j]
	}

	return sum
}

// Backward calculates the gradients of out = inp . weight^T + bias: it sets dinp =
// dout . weight, and adds dweight += dout^T . inp, dbias += the sum of the dout rows
// (see gemm.go and BiasGrad).
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
//   - 2026-12-19 10:31: quantized matrices, Q1_0, SWAR decoders, var blocks
//   - 2026-12-24 07:15: the bias gradient with the Axpy4 kernel (BiasGrad)
func (d MatmulDims) Backward(g GradIO, dp Affine, inp, weight []float32) {
	d.pool.Gemm(&GemmJob{
		c: g.dinp, cStride: d.c, a: g.dout, aRow: d.oc, aK: 1,
		b: weight, bK: d.c, bJ: 1, rows: d.n, cols: d.c, k: d.oc,
		init: GemmInit{res: nil, bias: nil, set: true}, bq: nil,
	})
	d.pool.Gemm(&GemmJob{
		c: dp.weight, cStride: d.c, a: g.dout, aRow: 1, aK: d.oc,
		b: inp, bK: d.c, bJ: 1, rows: d.oc, cols: d.c, k: d.n,
		init: GemmInit{res: nil, bias: nil, set: false}, bq: nil,
	})

	if len(dp.bias) > 0 {
		d.pool.ParallelFor(d.oc, func(s, e int) {
			d.BiasGrad(dp.bias[s:e], g.dout[s:])
		})
	}
}

// BiasGrad adds the sum of the d.n rows of dout (d.oc apart) to db: 4 rows in each Axpy4
// call, with the weights 1 of the scratch (a local array escapes to the heap through the
// func value Axpy4), the last d.n % 4 rows in Go.
//
// Benchmark: BenchmarkMatmulBackward.
//
// Revisions:
//   - 2026-12-24 07:15: initial creation
//   - 2026-12-26 01:00: the weights 1 of the scratch, no heap object in each call
func (d MatmulDims) BiasGrad(db, dout []float32) {
	n4 := d.n &^ (TileRows - 1)

	for i := 0; i < n4; i += TileRows {
		d.pool.kern.Axpy4(db, dout[i*d.oc:], d.oc, &d.pool.scratch.ones)
	}

	for i := n4; i < d.n; i++ {
		for o, v := range dout[i*d.oc : i*d.oc+len(db)] {
			db[o] += v
		}
	}
}

// HeadAt gives the index of the first value of head h of batch row b in a tensor of
// (B, T, stride) values: q, k or v (part 0, PartK or PartV) of qkv with stride 3C, or
// part 0 of a tensor with stride C.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func (d Dims) HeadAt(b, h, part, stride int) int {
	return b*d.t*stride + part*d.c + h*(d.c/d.nh)
}

// Scale is 1/sqrt(head size), the factor of the attention scores.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func (d Dims) Scale() float32 {
	return float32(1.0 / math.Sqrt(float64(d.c/d.nh)))
}

// AttnBlock is the number of rows in one block of the attention products. Because of
// the causal mask, the block of the rows r0..r1-1 needs only the tokens 0..r1-1.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
const (
	AttnBlock = 64
)

// AttnWork is the state of one attention goroutine: a Pool of one goroutine for the
// products of a head (with its own scratch buffers), the arguments of the current
// product, the gradient of the softmax weights of a head, the weights of one row with the
// KV cache, and the 4 sums of a dot4 or the 4 weights of an axpy4 (in w, so that they are
// not a heap object for each call). The Pool scratch keeps it for the next call.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
//   - 2026-12-22 22:23: KV cache for Generate
//   - 2026-12-23 17:08: the cached attention without the packing of the blocked product
//   - 2026-12-27 06:00: q as Q8 blocks and the dot4 arguments of a Q8 KV cache
type AttnWork struct {
	d     Dims
	pool  Pool
	job   *GemmJob
	datt  []float32
	row   []float32
	sums  [TileRows]float32
	qv    algo.QVector
	qargs algo.QDotArgs
}

// AttnHead are the start indices of the vectors of one head: q, k and v in qkv (and in
// its gradient), o in out (and in its gradient); a is the start of the T x T weights in
// att.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
type AttnHead struct {
	q, k, v, o, a int
}

// GetAttnWork gives an AttnWork for the shape d.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
//   - 2026-12-22 13:32: 8-bit activations with integer dot products (--int8)
//   - 2026-12-22 22:23: KV cache for Generate
//   - 2026-12-23 17:08: the cached attention without the packing of the blocked product
//   - 2026-12-26 01:00: the scratch from NewScratch
func GetAttnWork(d Dims) *AttnWork {
	w, ok := d.pool.scratch.AttnWork()
	if !ok {
		w = &AttnWork{
			d: d,
			pool: Pool{
				threads: 1,
				kern:    d.pool.kern,
				scratch: NewScratch(),
				team:    nil,
				intDot:  false,
			},
			job:   new(GemmJob),
			datt:  nil,
			row:   nil,
			sums:  [TileRows]float32{},
			qv:    algo.QVector{},
			qargs: algo.QDotArgs{},
		}
	}

	w.d, w.pool.kern = d, d.pool.kern

	return w
}

// AttnWork gives an AttnWork of an earlier call, if there is one.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func (s *Scratch) AttnWork() (*AttnWork, bool) {
	if s == nil {
		return nil, false
	}

	w, ok := s.attn.Get().(*AttnWork)

	return w, ok
}

// PutAttnWork keeps w for the next attention call.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func (s *Scratch) PutAttnWork(w *AttnWork) {
	if s != nil {
		s.attn.Put(w)
	}
}

// HeadOf gives the start indices of head h of batch row b.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func (d Dims) HeadOf(b, h int) AttnHead {
	s3 := QkvParts * d.c

	return AttnHead{
		q: d.HeadAt(b, h, 0, s3),
		k: d.HeadAt(b, h, PartK, s3),
		v: d.HeadAt(b, h, PartV, s3),
		o: d.HeadAt(b, h, 0, d.c),
		a: (b*d.nh + h) * d.t * d.t,
	}
}

// Product does the product job on the goroutine of w (job is copied into w.job, so
// that it is not a new heap object for each product).
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func (w *AttnWork) Product(job GemmJob) {
	*w.job = job
	w.pool.Gemm(w.job)
}

// AttentionForward calculates causal self-attention: qkv (B, T, 3C) holds q, k and v,
// out is (B, T, C), att (B, NH, T, T) keeps the softmax weights for the backward pass.
// Each goroutine does whole heads, with the blocked product (gemm.go) on one goroutine.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func (d Dims) AttentionForward(out, att, qkv []float32) {
	d.pool.ParallelFor(d.b*d.nh, func(s, e int) {
		w := GetAttnWork(d)

		for bh := s; bh < e; bh++ {
			w.HeadForward(d.HeadOf(bh/d.nh, bh%d.nh), out, att, qkv)
		}

		d.pool.scratch.PutAttnWork(w)
	})
}

// HeadForward calculates the attention of one head, block after block of AttnBlock
// rows: the scores S = Q . K^T * scale, the weights P = softmax(S) with the causal
// mask, and out = P . V.
//
// Benchmark: BenchmarkAttentionForward.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
//   - 2026-12-19 10:31: quantized matrices, Q1_0, SWAR decoders, var blocks
//   - 2026-12-19 21:41: a benchmark for each function, convention check
func (w *AttnWork) HeadForward(hd AttnHead, out, att, qkv []float32) {
	d := w.d
	hs, s3, sc := d.c/d.nh, QkvParts*d.c, d.Scale()
	a := att[hd.a : hd.a+d.t*d.t]

	for r0 := 0; r0 < d.t; r0 += AttnBlock {
		var (
			r1 = min(r0+AttnBlock, d.t)
			n  = r1 - r0
		)
		w.Product(GemmJob{
			c: a[r0*d.t:], cStride: d.t, a: qkv[hd.q+r0*s3:], aRow: s3, aK: 1,
			b: qkv[hd.k:], bK: 1, bJ: s3, rows: n, cols: r1, k: hs,
			init: GemmInit{res: nil, bias: nil, set: true}, bq: nil,
		})

		for i := r0; i < r1; i++ {
			w.pool.SoftmaxCausal(RowOf(a, i, d.t), i, sc)
		}

		w.Product(GemmJob{
			c: out[hd.o+r0*d.c:], cStride: d.c, a: a[r0*d.t:], aRow: d.t, aK: 1,
			b: qkv[hd.v:], bK: s3, bJ: 1, rows: n, cols: hs, k: r1,
			init: GemmInit{res: nil, bias: nil, set: true}, bq: nil,
		})
	}
}

// SoftmaxCausal changes the scores a[0..t], times scale, into weights that add up to 1;
// the tokens after t (the causal mask) get the weight 0. The exp and the sum are the
// ExpSum kernel of the set.
//
// Benchmark: BenchmarkAttentionForward.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
//   - 2026-12-19 10:31: quantized matrices, Q1_0, SWAR decoders, var blocks
//   - 2026-12-19 21:41: a benchmark for each function, convention check
func (p Pool) SoftmaxCausal(a []float32, t int, scale float32) {
	var (
		row = a[:t+1]
		inv = 1 / p.kern.ExpSum(row, RowMax(row), scale)
	)

	for j := range row {
		row[j] *= inv
	}

	clear(a[t+1:])
}

// RowMax gives the largest value of x (not empty).
//
// Benchmark: BenchmarkAttentionForward.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
//   - 2026-12-19 21:41: a benchmark for each function, convention check
func RowMax(x []float32) float32 {
	m0, m1, m2, m3 := x[0], x[0], x[0], x[0]

	n4 := len(x) &^ (SumLanes - 1)
	for j := 0; j < n4; j += SumLanes {
		v := (*[SumLanes]float32)(x[j:])
		m0 = max(m0, v[0])
		m1 = max(m1, v[1])
		m2 = max(m2, v[2])
		m3 = max(m3, v[3])
	}

	maxv := max(m0, m1, m2, m3)
	for _, v := range x[n4:] {
		maxv = max(maxv, v)
	}

	return maxv
}

// AttentionBackward calculates the gradients of AttentionForward: g.dout is the gradient
// of out (B, T, C), g.dinp (written, not added to) is the gradient of qkv (B, T, 3C).
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func (d Dims) AttentionBackward(g GradIO, qkv, att []float32) {
	sv := AttSaved{qkv: qkv, att: att}

	d.pool.ParallelFor(d.b*d.nh, func(s, e int) {
		w := GetAttnWork(d)
		w.datt = Grow(&w.datt, d.t*d.t)

		for bh := s; bh < e; bh++ {
			hd := d.HeadOf(bh/d.nh, bh%d.nh)
			w.ScoreGrads(hd, g, sv)
			w.HeadGrads(hd, g, sv)
		}

		d.pool.scratch.PutAttnWork(w)
	})
}

// ScoreGrads writes the gradient of the scores of one head into w.datt: dP = dout . V^T,
// then dS = P * (dP - sum of P * dP over the row) * scale, 0 after the token of the row.
//
// Benchmark: BenchmarkAttentionBackward.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
//   - 2026-12-19 10:31: quantized matrices, Q1_0, SWAR decoders, var blocks
//   - 2026-12-19 21:41: a benchmark for each function, convention check
//   - 2026-12-24 07:15: the SoftmaxGrad kernel for the rows of dS
func (w *AttnWork) ScoreGrads(hd AttnHead, g GradIO, sv AttSaved) {
	d := w.d
	s3, sc := QkvParts*d.c, d.Scale()
	a, ds := sv.att[hd.a:hd.a+d.t*d.t], w.datt

	for r0 := 0; r0 < d.t; r0 += AttnBlock {
		var (
			r1 = min(r0+AttnBlock, d.t)
			n  = r1 - r0
		)
		w.Product(GemmJob{
			c: ds[r0*d.t:], cStride: d.t, a: g.dout[hd.o+r0*d.c:], aRow: d.c, aK: 1,
			b: sv.qkv[hd.v:], bK: 1, bJ: s3, rows: n, cols: r1, k: d.c / d.nh,
			init: GemmInit{res: nil, bias: nil, set: true}, bq: nil,
		})

		for i := r0; i < r1; i++ {
			dp := RowOf(ds, i, d.t)
			w.pool.kern.SoftmaxGrad(dp[:i+1], RowOf(a, i, d.t), sc)
			clear(dp[i+1:])
		}
	}
}

// HeadGrads writes the gradients of q, k and v of one head, with dS in w.datt:
// dV = P^T . dout, dK = dS^T . Q, dQ = dS . K. Row i of P and dS is 0 after token i,
// so the block of tokens r0..r1-1 of dV and dK needs only the rows r0..T-1.
//
// Benchmark: BenchmarkAttentionBackward.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
//   - 2026-12-19 10:31: quantized matrices, Q1_0, SWAR decoders, var blocks
//   - 2026-12-19 21:41: a benchmark for each function, convention check
func (w *AttnWork) HeadGrads(hd AttnHead, g GradIO, sv AttSaved) {
	d := w.d
	hs, s3, t := d.c/d.nh, QkvParts*d.c, d.t
	a, ds := sv.att[hd.a:hd.a+t*t], w.datt

	for r0 := 0; r0 < t; r0 += AttnBlock {
		var (
			r1 = min(r0+AttnBlock, t)
			n  = r1 - r0
		)
		w.Product(GemmJob{
			c: g.dinp[hd.v+r0*s3:], cStride: s3, a: a[r0*t+r0:], aRow: 1, aK: t,
			b: g.dout[hd.o+r0*d.c:], bK: d.c, bJ: 1, rows: n, cols: hs, k: t - r0,
			init: GemmInit{res: nil, bias: nil, set: true}, bq: nil,
		})
		w.Product(GemmJob{
			c: g.dinp[hd.k+r0*s3:], cStride: s3, a: ds[r0*t+r0:], aRow: 1, aK: t,
			b: sv.qkv[hd.q+r0*s3:], bK: s3, bJ: 1, rows: n, cols: hs, k: t - r0,
			init: GemmInit{res: nil, bias: nil, set: true}, bq: nil,
		})
		w.Product(GemmJob{
			c: g.dinp[hd.q+r0*s3:], cStride: s3, a: ds[r0*t:], aRow: t, aK: 1,
			b: sv.qkv[hd.k:], bK: s3, bJ: 1, rows: n, cols: hs, k: r1,
			init: GemmInit{res: nil, bias: nil, set: true}, bq: nil,
		})
	}
}

// AdamW does the AdamW step of the tensor in a, in parts on the goroutines of the pool.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func (p Pool) AdamW(a *algo.AdamArgs) {
	p.ParallelFor(a.Len(), func(s, e int) {
		part := a.Part(s, e)
		p.kern.AdamW(&part)
	})
}

// GeluForward applies the exact GELU, x * Phi(x), as nn.GELU() in PyTorch.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func (p Pool) GeluForward(out, inp []float32) {
	p.ParallelFor(len(inp), func(s, e int) {
		p.kern.GeluForward(out[s:e], inp[s:e])
	})
}

// GeluBackward writes the gradient of GeluForward: d/dx (x * Phi(x)) = Phi(x) + x *
// phi(x), times dout.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func (p Pool) GeluBackward(dinp, inp, dout []float32) {
	p.ParallelFor(len(inp), func(s, e int) {
		p.kern.GeluBackward(dinp[s:e], inp[s:e], dout[s:e])
	})
}

// CrossEntropyForward changes each row of logits (N rows of C = vocab_size values) into
// probabilities (softmax), and calculates the loss -log(p[target]) of each row.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func (r Rows) CrossEntropyForward(probs, losses, logits []float32, targets []int32) {
	r.pool.ParallelFor(r.n, func(s, e int) {
		for i := s; i < e; i++ {
			losses[i] = r.SoftmaxLoss(i, probs, logits, int(targets[i]))
		}
	})
}

// CrossEntropyLoss writes the loss of each row for its target; it keeps no
// probabilities (eval mode). It changes the rows of logits (RowLoss).
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
//   - 2026-12-24 07:15: RowMax and the ExpSum kernel in the cross-entropy loss
func (r Rows) CrossEntropyLoss(losses, logits []float32, targets []int32) {
	r.pool.ParallelFor(r.n, func(s, e int) {
		for i := s; i < e; i++ {
			losses[i] = r.pool.RowLoss(RowOf(logits, i, r.c), int(targets[i]))
		}
	})
}

// RowLoss gives the cross-entropy loss of one row of logits for the target:
// log(sum(exp(l))) - l[target], with the largest value taken out first (RowMax). The
// ExpSum kernel writes exp(l - max) into l: the row is not kept. The sum is a float32 sum
// in the lanes of the kernel.
//
// Benchmark: BenchmarkCrossEntropy.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
//   - 2026-12-19 21:41: a benchmark for each function, convention check
//   - 2026-12-24 07:15: RowMax and the ExpSum kernel in the cross-entropy loss
func (p Pool) RowLoss(l []float32, target int) float32 {
	var (
		lt   = l[target]
		maxv = RowMax(l)
		sum  = p.kern.ExpSum(l, maxv, 1)
	)

	return float32(math.Log(float64(sum)) - float64(lt-maxv))
}

// SoftmaxLoss writes the probabilities of row i and returns its loss for the target.
//
// Benchmark: BenchmarkCrossEntropy.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
//   - 2026-12-19 10:31: quantized matrices, Q1_0, SWAR decoders, var blocks
//   - 2026-12-19 21:41: a benchmark for each function, convention check
//   - 2026-12-24 07:15: RowMax and the ExpSum kernel in the cross-entropy loss
func (r Rows) SoftmaxLoss(i int, probs, logits []float32, target int) float32 {
	var (
		l    = RowOf(logits, i, r.c)
		p    = RowOf(probs, i, r.c)[:len(l)]
		maxv = RowMax(l)
	)

	copy(p, l)

	var (
		sum = r.pool.kern.ExpSum(p, maxv, 1)
		inv = 1 / sum
	)

	for j := range p {
		p[j] *= inv
	}

	return float32(math.Log(float64(sum)) - float64(l[target]-maxv))
}

// CrossEntropyBackward writes the gradient of (scale * the sum of the losses) for the
// logits: scale * (p - onehot(target)).
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
//   - 2026-12-19 10:31: quantized matrices, Q1_0, SWAR decoders, var blocks
func (r Rows) CrossEntropyBackward(dlogits, probs []float32, targets []int32, scale float32) {
	r.pool.ParallelFor(r.n, func(s, e int) {
		for i := s; i < e; i++ {
			var (
				d = RowOf(dlogits, i, r.c)
				p = RowOf(probs, i, r.c)[:len(d)]
			)

			for j := range d {
				d[j] = p[j] * scale
			}

			d[targets[i]] -= scale
		}
	})
}
