// Package internal is the code of package algo.
//
// The kernels of nanoGPT: the inner loops of the matmul (about 80% of the time of an
// iteration), the GELU and the AdamW step, and the text loops of the tokenizers, in
// kernel sets. Each platform file gives its
// sets, best first (SimdKernels):
//
//	simd_amd64.go / simd_amd64.s   avx2 (AVX2 and FMA, if CPUID says yes), avx512
//	                               (AVX-512 with VNNI, if CPUID says yes), sse (always)
//	simd_arm64.go / simd_arm64.s   neon (always on arm64)
//	simd_other.go                  none (other platforms, or the purego build tag)
//
// The pure-Go set "go" is always there. The assembly functions do the blocks of 8 floats;
// the Go wrappers check the slice bounds before the call and do the last n%8 floats
// with the pure-Go code.
package internal

import (
	"errors"
	"fmt"
	"strings"
)

// TileRows is the number of rows that a matmul kernel does in one pass.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
const (
	TileRows = 4
)

// SimdBlock is the number of floats that one loop step of the assembly code uses.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
const (
	SimdBlock = 8
)

// KernelsGo is the name of the pure-Go kernel set.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
const (
	KernelsGo = "go"
)

// TileWidthGo and TileWidthWide are the column counts of the tile kernels: go and
// sse use 8; avx2 and avx512 (2 registers of 8) use 16. neon has its own tile of 8 rows
// and 12 columns (TileRowsNEON, TileWidthNEON).
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
//   - 2026-12-29 21:00: neon uses TileWidthNEON (12), not 16; avx512 uses 16
const (
	TileWidthGo   = 8
	TileWidthWide = 16
)

// ErrKernels is the error for a kernel set name that this CPU or build does not have.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
var (
	ErrKernels = errors.New("kernel set not available")
)

// Kernels is a set of the inner loops of the matmul. Each function uses 4 rows with
// stride floats between them; n is the length of the vector argument (w, dst or x).
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
//   - 2026-12-19 10:31: quantized matrices, Q1_0, SWAR decoders, var blocks
//   - 2026-12-22 13:32: 8-bit activations with integer dot products (--int8)
//   - 2026-12-22 14:10: integer dot products for Q1_0, and an --int8 table
//   - 2026-12-22 17:55: decode quantized rows once for prompts (NEON decode kernels)
//   - 2026-12-23 22:08: packed Q4 rows for the integer dot products
//   - 2026-12-26 05:00: float16 rows for the KV cache
//   - 2026-12-27 00:30: the float16 kernels of all rows of a head
//   - 2026-12-30 18:31: the float16 and bfloat16 decoders of files
//   - 2026-12-30 18:52: the float32 decoder and the transpose of files
//   - 2026-12-30 21:30: the float32 encoder of files
//   - 2027-01-01 21:59: the Q4 and Q1 rows of the KV cache
//   - 2027-01-01 23:36: the Q4 encoder of the KV cache
//   - 2027-01-01 23:41: the Q1 encoder of the KV cache
type Kernels struct {
	name string
	// dot4 sets sums[k] = x[k*stride : k*stride+n] . w (forward pass).
	dot4 func(x []float32, stride int, w []float32, sums *[TileRows]float32)
	// axpy4 adds sum over k of c[k] * w[k*stride : k*stride+n] to dst (input gradient).
	axpy4 func(dst, w []float32, stride int, c *[TileRows]float32)
	// ger4 adds c[k] * x to g[k*stride : k*stride+n] (weight gradient).
	ger4 func(g []float32, stride int, x []float32, c *[TileRows]float32)
	// tile adds A . B to tileRows rows and tileWidth columns of C (see tile.go).
	tile      func(t *TileArgs)
	tileRows  int
	tileWidth int
	// narrow is tile for narrowWidth columns (at most tileWidth): the gemm uses it for
	// the panel at the edge of C. Sets with no narrow kernel give tile again.
	narrow      func(t *TileArgs)
	narrowWidth int
	// readsA tells if tile reads A where it is, with any row stride and any k stride.
	readsA bool
	// packRows copies tileRows rows of A into the packed layout of tile (see PackRows).
	packRows func(ap, a []float32, row, k int)
	// packPanel and packColumns copy tileWidth columns of B into a packed panel of tile,
	// from B with the columns of a row next to each other (PackPanel) or with the k
	// values of a column next to each other (PackColumns).
	packPanel   func(panel, b []float32, stride, k int)
	packColumns func(panel, b []float32, col, k int)
	// directB tells if the gemm lets tile read B in place when the columns of a row of B
	// are next to each other: faster with avx2 (no copy), slower with neon (the packed
	// panel is one stream for the loads).
	directB bool
	// geluForward and geluBackward are the GELU of a part of the activations and its
	// gradient (written into dinp).
	geluForward  func(out, inp []float32)
	geluBackward func(dinp, inp, dout []float32)
	// adamW is the AdamW step of a part of the parameters.
	adamW func(a *AdamArgs)
	// encodeBlocks writes the Q8 blocks of a QVector (see EncodeBlocksGo).
	encodeBlocks func(q []byte, scales []float32, sums []int32, x []float32)
	// expSum is the exp and the sum of a softmax row (see ExpSumGo).
	expSum func(x []float32, m, scale float32) float32
	// expScores is the float64 exp and the sum of the scores of all tokens (see
	// ExpScoresGo).
	expScores func(p []float64, l []float32, temp, top float64) float64
	// softmaxGrad is the gradient of the scores of a softmax row (see SoftmaxGradGo).
	softmaxGrad func(dp, p []float32, scale float32)
	// normForward and normBackward are the layernorm of one row and its gradients.
	normForward  func(a *NormArgs)
	normBackward func(a *NormArgs)
	// classify and minIndex are the text kernels of the tokenizers (see text.go).
	classify func(masks []ByteMasks, text string)
	minIndex func(x []int32) int
	// dot4q8, dot4q4 and dot4q1 are dot4 with the rows of a quantized matrix (quant.go).
	dot4q8 func(a *QDotArgs)
	dot4q4 func(a *QDotArgs)
	dot4q1 func(a *QDotArgs)
	// dot4i8, dot4i4 and dot4i1 are the integer dot4 kernels of Q8, Q4 and Q1 rows
	// (qvector.go).
	dot4i8 func(a *QDotArgs)
	dot4i4 func(a *QDotArgs)
	dot4i1 func(a *QDotArgs)
	// dot4p4 and dot4p8 are the integer dot4 kernels of the packed Q4 and Q8 rows
	// (QMatrix.PackInt).
	dot4p4 func(a *QDotArgs)
	dot4p8 func(a *QDotArgs)
	// decode8, decode4 and decode1 write the values of Q8, Q4 and Q1 blocks as float32
	// (QMatrix.DecodeRow).
	decode8 func(y []float32, q []byte, scales []float32)
	decode4 func(y []float32, q []byte, scales []float32)
	decode1 func(y []float32, q []byte, scales []float32)
	// dotrh and axpyrh are the dot products and the weighted sum of all float16 rows of
	// one head of the KV cache (half.go); encodeh writes float16 values. halfRows tells if
	// the KV cache keeps float16 rows with this set (HalfRows).
	dotrh    func(scores []float32, x []uint16, stride int, q []float32)
	axpyrh   func(o []float32, x []uint16, stride int, p []float32)
	encodeh  func(dst []uint16, src []float32)
	halfRows bool
	// decodeh and decodeb write the float32 values of float16 and bfloat16 values of a
	// file (half.go).
	decodeh func(dst []float32, src []byte)
	decodeb func(dst []float32, src []byte)
	// decodef writes the float32 values of little-endian bytes (half.go); encodef writes
	// the little-endian bytes of float32 values.
	decodef func(dst []float32, src []byte)
	encodef func(dst []byte, src []float32)
	// transpose writes the transpose of a float32 matrix (transpose.go).
	transpose func(dst, src []float32, rows, cols int)
	// axpyrq8, axpyrq4 and axpyrq1 are the weighted sums of the Q8, Q4 and Q1 rows of one
	// head of the KV cache (kvq8.go, kvq.go); dot4r1 is the integer dot4 kernel of its Q1
	// rows (a scale for each 64 values; the Q8 and Q4 rows use dot4i8 and dot4i4).
	axpyrq8 func(o []float32, r QRows, p []float32)
	axpyrq4 func(o []float32, r QRows, p []float32)
	axpyrq1 func(o []float32, r QRows, p []float32)
	dot4r1  func(a *QDotArgs)
	// encrq4 writes a Q4 row of the KV cache: q the n/2 bytes, scales the n/32 scales of
	// the n values of x (EncodeRowQ4Go).
	encrq4 func(q []byte, scales, x []float32)
	// encrq1 writes a Q1 row of the KV cache: q the n/8 bytes, scales the n/64 scales
	// (EncodeRowQ1Go).
	encrq1 func(q []byte, scales, x []float32)
	// narrowU16 writes int32 values as uint16 values and checks their range (narrow.go).
	narrowU16 func(dst []byte, src []int32) bool
}

// KernelNames gives the names of the kernel sets of this CPU and build, best first.
//
// No benchmark: a loop over the kernel sets, not over data.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
//   - 2026-12-19 21:41: a benchmark for each function, convention check
func KernelNames() []string {
	all := AllKernels()

	names := make([]string, 0, len(all))
	for _, k := range all {
		names = append(names, k.name)
	}

	return names
}

// Name gives the name of the kernel set.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func (k *Kernels) Name() string {
	return k.name
}

// HalfRows tells if the KV cache keeps float16 rows with this set: true for the SIMD
// sets, where the attention of a new token is faster with half the bytes to read; false
// for go, where the conversion in Go costs more than the bytes save (Jetson Orin Nano,
// q4_0 --int8, 880 tokens of context: 33.6 tokens/s with float32, 28.9 with float16).
//
// Example:
//
//	if k.HalfRows() {
//		k.EncodeHalf(row, kv)
//	}
//
// Revisions:
//   - 2026-12-26 05:00: initial creation
func (k *Kernels) HalfRows() bool {
	return k.halfRows
}

// Dot4 sets sums[k] = x[k*stride : k*stride+n] . w for k = 0..3, with n = len(w). x has at
// least 3*stride+n values, else it panics.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
//   - 2026-12-28 16:00: the preconditions
func (k *Kernels) Dot4(x []float32, stride int, w []float32, sums *[TileRows]float32) {
	k.dot4(x, stride, w, sums)
}

// Axpy4 adds sum over k = 0..3 of c[k] * w[k*stride : k*stride+n] to dst, with n =
// len(dst). w has at least 3*stride+n values, else it panics.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
//   - 2026-12-28 16:00: the preconditions
func (k *Kernels) Axpy4(dst, w []float32, stride int, c *[TileRows]float32) {
	k.axpy4(dst, w, stride, c)
}

// Dot4Q does the quantized dot4 of a (see QMatrix.Dot4QArgs): sums[k] = row r+k of m . x
// for k = 0..3.
//
// Revisions:
//   - 2026-12-19 10:31: initial creation
func (k *Kernels) Dot4Q(a *QDotArgs) {
	switch a.kind {
	case QKindQ8:
		k.dot4q8(a)
	case QKindQ4:
		k.dot4q4(a)
	case QKindQ1:
		k.dot4q1(a)
	}
}

// Dot4Int does the integer dot4 of a (see QMatrix.Dot4IntArgs): sums[k] = row r+k of m . x
// for k = 0..3, with x as Q8 blocks.
//
// Revisions:
//   - 2026-12-22 13:32: initial creation
//   - 2026-12-22 14:10: integer dot products for Q1_0, and an --int8 table
//   - 2026-12-23 22:08: packed Q4 rows for the integer dot products
//   - 2026-12-24 07:15: packed Q8 rows for the integer dot products
func (k *Kernels) Dot4Int(a *QDotArgs) {
	switch a.kind {
	case QKindQ8:
		if a.packed {
			k.dot4p8(a)
		} else {
			k.dot4i8(a)
		}
	case QKindQ4:
		if a.packed {
			k.dot4p4(a)
		} else {
			k.dot4i4(a)
		}
	case QKindQ1:
		k.dot4i1(a)
	}
}

// DecodeRow writes the values n0..n0+len(dst)-1 of row r of m into dst, as
// QMatrix.DecodeRow, with the decode kernel of the set. n0 and len(dst) must be multiples
// of the block length.
//
// Revisions:
//   - 2026-12-22 17:55: initial creation
func (k *Kernels) DecodeRow(m *QMatrix, dst []float32, r, n0 int) {
	block, bytes := m.kind.QInfo()

	var (
		first = (r*m.cols + n0) / block
		nb    = len(dst) / block
		q     = m.q[first*bytes : (first+nb)*bytes]
		s     = m.scales[first : first+nb]
	)

	switch m.kind {
	case QKindQ8:
		k.decode8(dst, q, s)
	case QKindQ4:
		k.decode4(dst, q, s)
	case QKindQ1:
		k.decode1(dst, q, s)
	}
}

// Ger4 adds c[k] * x to g[k*stride : k*stride+n] for k = 0..3, with n = len(x). g has at
// least 3*stride+n values, else it panics.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
//   - 2026-12-28 16:00: the preconditions
func (k *Kernels) Ger4(g []float32, stride int, x []float32, c *[TileRows]float32) {
	k.ger4(g, stride, x, c)
}

// Tile adds A . B to TileRows() rows and TileWidth() columns of C.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func (k *Kernels) Tile(t *TileArgs) {
	k.tile(t)
}

// TileRows gives the number of rows of the tile kernel.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func (k *Kernels) TileRows() int {
	return k.tileRows
}

// TileWidth gives the number of columns of the tile kernel.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func (k *Kernels) TileWidth() int {
	return k.tileWidth
}

// Narrow adds A . B to TileRows() rows and NarrowWidth() columns of C.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func (k *Kernels) Narrow(t *TileArgs) {
	k.narrow(t)
}

// NarrowWidth gives the number of columns of the narrow tile kernel.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func (k *Kernels) NarrowWidth() int {
	return k.narrowWidth
}

// ReadsA tells if Tile reads A(r, k) at a[r*row + k*step] for any row and k stride, so
// that A needs no copy for the tile kernel (see tile.go).
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
//   - 2026-12-25 21:00: a bool for each set (neon: the gemm always packs A)
func (k *Kernels) ReadsA() bool {
	return k.readsA
}

// PackRows copies TileRows() rows of A, n values each, into the packed layout of Tile:
// ap[kk*TileRows() + r] = a[r*row + kk]. ap has TileRows()*n values and a at least
// (TileRows()-1)*row + n, else it panics; n = 0 does nothing.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
//   - 2026-12-28 16:00: the preconditions
func (k *Kernels) PackRows(ap, a []float32, row, n int) {
	k.packRows(ap, a, row, n)
}

// PackPanel copies TileWidth() columns of B, n rows, into the packed layout of Tile:
// panel[kk*TileWidth() + j] = b[kk*stride + j]. panel has TileWidth()*n values and b at
// least (n-1)*stride + TileWidth(), else it panics; n = 0 does nothing.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
//   - 2026-12-28 16:00: the preconditions
func (k *Kernels) PackPanel(panel, b []float32, stride, n int) {
	k.packPanel(panel, b, stride, n)
}

// PackColumns copies TileWidth() columns of B, n values each, into the packed layout of
// Tile: panel[kk*TileWidth() + j] = b[j*col + kk]. panel has TileWidth()*n values and b at
// least (TileWidth()-1)*col + n, else it panics; n = 0 does nothing.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
//   - 2026-12-28 16:00: the preconditions
func (k *Kernels) PackColumns(panel, b []float32, col, n int) {
	k.packColumns(panel, b, col, n)
}

// ReadsB tells if Tile should read B in place (not packed) when the columns of a row of
// B are next to each other. All tile kernels can; this tells if it is faster.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func (k *Kernels) ReadsB() bool {
	return k.directB
}

// GeluForward sets out[i] = GELU(inp[i]). out has at least len(inp) values, else it panics.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
//   - 2026-12-28 16:00: the preconditions
func (k *Kernels) GeluForward(out, inp []float32) {
	k.geluForward(out, inp)
}

// GeluBackward writes the gradient of the GELU into dinp: dinp[i] = (Phi(x) + x*phi(x)) *
// dout[i] with x = inp[i]. dinp and dout have at least len(inp) values, else it panics.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
//   - 2026-12-28 16:00: the preconditions
func (k *Kernels) GeluBackward(dinp, inp, dout []float32) {
	k.geluBackward(dinp, inp, dout)
}

// AdamW does the AdamW step of the parameters in a.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func (k *Kernels) AdamW(a *AdamArgs) {
	k.adamW(a)
}

// EncodeBlocks writes the len(scales) Q8 blocks of x into q, scales and sums: the q, the
// scale (EncodeQ8) and the sum of the int8 values (SumQ8) of each block of QBlock8
// values, with the same bits in all kernel sets.
//
// Revisions:
//   - 2026-12-25 00:30: initial creation
func (k *Kernels) EncodeBlocks(q []byte, scales []float32, sums []int32, x []float32) {
	k.encodeBlocks(q, scales, sums, x)
}

// ExpSum sets x[j] = e^(scale*(x[j] - m)) and gives the sum of the new x. It is made for
// a softmax row: m at least the largest x[j] and scale > 0; it does not check them (other
// values can give +Inf).
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
//   - 2026-12-28 16:00: the preconditions
func (k *Kernels) ExpSum(x []float32, m, scale float32) float32 {
	return k.expSum(x, m, scale)
}

// ExpScores sets p[j] = e^(v - top) with v = float64(l[j]) / temp (0 for v = -Inf) and
// gives the sum of p in the order of j: the probabilities of all tokens of Sampler.Draw,
// before the division by the sum, with the bits of math.Exp. l has at least len(p) values,
// else it panics; temp > 0 and top at least the largest v are not checked (other values
// can give +Inf or NaN).
//
// Revisions:
//   - 2026-12-24 12:30: initial creation
//   - 2026-12-28 16:00: the preconditions
func (k *Kernels) ExpScores(p []float64, l []float32, temp, top float64) float64 {
	return k.expScores(p, l, temp, top)
}

// SoftmaxGrad sets dp[j] = p[j] * (dp[j] - dot) * scale, with dot the sum of p[j] * dp[j]:
// the gradient of the scores of a softmax row (weights p) from the gradient dp of the
// weights. len(p) must be at least len(dp).
//
// Revisions:
//   - 2026-12-24 07:15: initial creation
func (k *Kernels) SoftmaxGrad(dp, p []float32, scale float32) {
	k.softmaxGrad(dp, p, scale)
}

// NormForward normalizes a row (NormArgs) and applies the weight and the bias.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func (k *Kernels) NormForward(a *NormArgs) {
	k.normForward(a)
}

// NormBackward adds the gradients of NormForward for a row (NormArgs).
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func (k *Kernels) NormBackward(a *NormArgs) {
	k.normBackward(a)
}

// Classify sets masks[b] to the classes of the bytes b*TextBlock to (b+1)*TextBlock-1 of
// text. The text must have TextBlock bytes for each mask.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func (k *Kernels) Classify(masks []ByteMasks, text string) {
	k.classify(masks, text)
}

// MinIndex gives the position of the lowest value of x: the first one, if some are equal.
// x must not be empty.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func (k *Kernels) MinIndex(x []int32) int {
	return k.minIndex(x)
}

// AllKernels gives the kernel sets of this CPU and build, best first; the last one is go.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func AllKernels() []*Kernels {
	return append(SimdKernels(), GoKernels())
}

// FindKernels gives the kernel set with this name; "" gives the best set.
//
// No benchmark: a loop over the kernel sets, not over data.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
//   - 2026-12-19 21:41: a benchmark for each function, convention check
func FindKernels(name string) (*Kernels, error) {
	all := AllKernels()
	if name == "" {
		return all[0], nil
	}

	for _, k := range all {
		if k.name == name {
			return k, nil
		}
	}

	return nil, fmt.Errorf("%w: %q (this machine has: %s)", ErrKernels, name,
		strings.Join(KernelNames(), ", "))
}

// GoKernels gives the pure-Go kernel set.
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
//   - 2026-12-25 00:30: the EncodeBlocks kernel (QVector.SetPart)
//   - 2026-12-25 21:00: readsA as a bool
//   - 2026-12-26 05:00: the float16 kernels of the KV cache (Go)
//   - 2026-12-27 00:30: the float16 kernels of all rows of a head
//   - 2026-12-30 18:31: the float16 and bfloat16 decoders of files
//   - 2026-12-30 18:32: the NarrowU16 kernel of the token files
//   - 2026-12-30 18:52: the float32 decoder and the transpose of files
//   - 2026-12-30 21:30: the float32 encoder of files
//   - 2027-01-01 21:59: the Q4 and Q1 rows of the KV cache
//   - 2027-01-01 22:35: the bias variants of Q4 and Q1
//   - 2027-01-01 23:36: the Q4 encoder of the KV cache
//   - 2027-01-01 23:41: the Q1 encoder of the KV cache
func GoKernels() *Kernels {
	return &Kernels{
		name:         KernelsGo,
		dot4:         Dot4Go,
		axpy4:        Axpy4Go,
		ger4:         Ger4Go,
		tile:         TileGoFull,
		tileRows:     TileRows,
		tileWidth:    TileWidthGo,
		narrow:       TileGoFull,
		narrowWidth:  TileWidthGo,
		readsA:       true,
		packRows:     PackRowsGo,
		packPanel:    PackPanelGo,
		packColumns:  PackRowsGo,
		directB:      true,
		geluForward:  GeluForwardGo,
		geluBackward: GeluBackwardGo,
		adamW:        AdamWGo,
		encodeBlocks: EncodeBlocksGo,
		expSum:       ExpSumGo,
		expScores:    ExpScoresGo,
		softmaxGrad:  SoftmaxGradGo,
		normForward:  NormForwardGo,
		normBackward: NormBackwardGo,
		classify:     ClassifyGo,
		minIndex:     MinIndexGo,
		dot4q8:       Dot4Q8Go,
		dot4q4:       Dot4Q4Go,
		dot4q1:       Dot4Q1Go,
		dot4i8:       Dot4IntQ8Go,
		dot4i4:       Dot4IntQ4Go,
		dot4i1:       Dot4IntQ1Go,
		dot4p4:       Dot4IntQ4PackedGo,
		dot4p8:       Dot4IntQ8PackedGo,
		decode8:      DecodeQ8Go,
		decode4:      DecodeQ4Go,
		decode1:      DecodeQ1Go,
		dotrh:        DotRowsHalfGo,
		axpyrh:       AxpyRowsHalfGo,
		encodeh:      EncodeHalfGo,
		halfRows:     false,
		decodeh:      DecodeHalfGo,
		decodeb:      DecodeBF16Go,
		decodef:      DecodeFloat32Go,
		encodef:      EncodeFloat32Go,
		transpose:    TransposeGo,
		axpyrq8:      AxpyRowsQ8Go,
		axpyrq4:      AxpyRowsQ4BiasGo,
		axpyrq1:      AxpyRowsQ1BiasGo,
		dot4r1:       Dot4RowsQ1Go,
		encrq4:       EncodeRowQ4Go,
		encrq1:       EncodeRowQ1Go,
		narrowU16:    NarrowU16Go,
	}
}

// Dot4Go is dot4 in pure Go.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func Dot4Go(x []float32, stride int, w []float32, sums *[TileRows]float32) {
	*sums = [TileRows]float32{}
	Dot4Add(x, stride, w, sums)
}

// Dot4Add adds x row k . w to sums[k]. The SIMD wrappers use it for the last n%8
// floats, with x and w sliced from the first float that the assembly code did not use.
//
// Benchmark: BenchmarkDot4Q (f32).
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
//   - 2026-12-19 21:41: a benchmark for each function, convention check
func Dot4Add(x []float32, stride int, w []float32, sums *[TileRows]float32) {
	n := len(w)
	x0, x1 := x[:n], x[stride:stride+n]
	x2, x3 := x[2*stride:2*stride+n], x[3*stride:3*stride+n]
	s0, s1, s2, s3 := sums[0], sums[1], sums[2], sums[3]

	for j, wv := range w {
		s0 += x0[j] * wv
		s1 += x1[j] * wv
		s2 += x2[j] * wv
		s3 += x3[j] * wv
	}

	*sums = [TileRows]float32{s0, s1, s2, s3}
}

// Axpy4Go is axpy4 in pure Go.
//
// Benchmark: BenchmarkAxpy4.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
//   - 2026-12-19 21:41: a benchmark for each function, convention check
func Axpy4Go(dst, w []float32, stride int, c *[TileRows]float32) {
	n := len(dst)
	w0, w1 := w[:n], w[stride:stride+n]
	w2, w3 := w[2*stride:2*stride+n], w[3*stride:3*stride+n]
	c0, c1, c2, c3 := c[0], c[1], c[2], c[3]

	for j := range dst {
		dst[j] += c0*w0[j] + c1*w1[j] + c2*w2[j] + c3*w3[j]
	}
}

// Ger4Go is ger4 in pure Go.
//
// Benchmark: BenchmarkGer4.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
//   - 2026-12-19 21:41: a benchmark for each function, convention check
func Ger4Go(g []float32, stride int, x []float32, c *[TileRows]float32) {
	n := len(x)
	g0, g1 := g[:n], g[stride:stride+n]
	g2, g3 := g[2*stride:2*stride+n], g[3*stride:3*stride+n]
	c0, c1, c2, c3 := c[0], c[1], c[2], c[3]

	for j, v := range x {
		g0[j] += c0 * v
		g1[j] += c1 * v
		g2[j] += c2 * v
		g3[j] += c3 * v
	}
}

// CheckRows panics if the 4 rows of n floats with the stride are not all in x; the
// assembly code reads them without bounds checks.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func CheckRows(x []float32, stride, n int) {
	if n > 0 {
		_ = x[(TileRows-1)*stride+n-1]
	}
}
