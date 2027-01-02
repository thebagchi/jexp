// Package algo has the optimized algorithms of package simd: kernels written with the
// macros of simd/arch, with a pure-Go set for every platform. A kernel set has the inner
// loops of a matmul (dot4, axpy4, ger4, tile), the GELU and the AdamW step of nanoGPT, and
// the text loops of package tokenizer.
package algo

import "github.com/thebagchi/jexp/nn/nanogpt_go/simd/algo/internal"

// TileRows is the number of rows that the dot4, axpy4 and ger4 kernels use.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
const (
	TileRows = internal.TileRows
)

// QBlock8 is the number of values of a block of a QVector (and of a Q8 row): QVector.SetPart
// sets whole blocks.
//
// Revisions:
//   - 2026-12-23 19:48: initial creation
const (
	QBlock8 = internal.QBlock8
)

// TextBlock is the number of bytes of text of one ByteMasks value.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
const (
	TextBlock = internal.TextBlock
)

// The masks of ByteMasks: ASCII letters, digits and white space, the space character, and
// the bytes that are not ASCII.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
const (
	MaskLetter = internal.MaskLetter
	MaskNumber = internal.MaskNumber
	MaskSpace  = internal.MaskSpace
	MaskBlank  = internal.MaskBlank
	MaskHigh   = internal.MaskHigh
)

// The names of the kernel sets: KernelsGo is the pure-Go set.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
const (
	KernelsGo = internal.KernelsGo
)

// ErrKernels is the error for a kernel set name that this CPU or build does not have;
// ErrQuant for a quantized matrix or Q8 rows with sizes or data that do not fit (also
// NewQRows and QMatrix.SubRows).
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
//   - 2026-12-19 10:31: quantized matrices, Q1_0, SWAR decoders, var blocks
//   - 2026-12-28 16:00: also NewQRows and SubRows
var (
	ErrKernels = internal.ErrKernels
	ErrQuant   = internal.ErrQuant
)

// The kinds of quantized matrices: the blocks of ggml Q8_0 (32 int8 values), Q4_0 (32
// 4-bit values) and Q1_0 (128 sign bits), each with a float32 scale.
//
// Revisions:
//   - 2026-12-19 10:31: initial creation
const (
	QKindQ8 = internal.QKindQ8
	QKindQ4 = internal.QKindQ4
	QKindQ1 = internal.QKindQ1
)

// Kernels is a set of kernels.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
type Kernels = internal.Kernels

// TileArgs are the arguments of the tile kernel of a set.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
type TileArgs = internal.TileArgs

// NormArgs are the arguments of the layernorm kernels of a set.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
type NormArgs = internal.NormArgs

// AdamArgs are the arguments of the AdamW kernel of a set.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
type AdamArgs = internal.AdamArgs

// QKind is the kind of a quantized matrix.
//
// Revisions:
//   - 2026-12-19 10:31: initial creation
type QKind = internal.QKind

// QMatrix is a quantized weight matrix: blocks of small integers and a float32 scale for
// each block (see Kernels.Dot4Q).
//
// Revisions:
//   - 2026-12-19 10:31: initial creation
type QMatrix = internal.QMatrix

// QDotArgs are the arguments of a quantized dot4 kernel (QMatrix.Dot4QArgs sets them). Make
// them once and use them again for each call: they are a heap object.
//
// Revisions:
//   - 2026-12-19 10:31: initial creation
type QDotArgs = internal.QDotArgs

// QVector is a vector as 8-bit blocks, for the integer dot products of Q8, Q4 and Q1
// rows (QMatrix.Dot4IntArgs, Kernels.Dot4Int). The zero value is empty; Set gives it values.
//
// Revisions:
//   - 2026-12-22 13:32: initial creation
//   - 2026-12-22 14:10: integer dot products for Q1_0, and an --int8 table
type QVector = internal.QVector

// QRows are rows of quantized blocks one after the other (the keys or the values of one
// head of a quantized KV cache): Q8, Q4 or Q1 (QRowBlock, QRowBytes), for Kernels.DotRowsQ,
// Kernels.AxpyRowsQ and Kernels.EncodeRowQ.
//
// Revisions:
//   - 2026-12-27 06:00: initial creation
//   - 2027-01-01 21:03: the kinds Q4 and Q1
type QRows = internal.QRows

// ByteMasks are the classes of TextBlock bytes of a text, one bit for each byte.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
type ByteMasks = internal.ByteMasks

// KernelNames gives the names of the kernel sets of this CPU and build, best first.
//
// Example:
//
//	fmt.Println(algo.KernelNames()) // [avx2 sse go] on an amd64 CPU with AVX2
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func KernelNames() []string {
	return internal.KernelNames()
}

// AllKernels gives the kernel sets of this CPU and build, best first; the last is go.
//
// Example:
//
//	ranks := []int32{7, 3, 9, 3}
//	for _, k := range algo.AllKernels() {
//		fmt.Println(k.Name(), k.MinIndex(ranks)) // 1 for each set
//	}
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func AllKernels() []*Kernels {
	return internal.AllKernels()
}

// FindKernels gives the kernel set with this name; "" gives the best set.
//
// Example:
//
//	k, err := algo.FindKernels("") // the best set
//	if err != nil {
//		return err
//	}
//
//	x := []float32{-1, 0, 1}
//	k.GeluForward(x, x)
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func FindKernels(name string) (*Kernels, error) {
	return internal.FindKernels(name)
}

// GoKernels gives the pure-Go kernel set.
//
// Example:
//
//	x := []float32{-1, 0, 1}
//	algo.GoKernels().GeluForward(x, x)
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func GoKernels() *Kernels {
	return internal.GoKernels()
}

// Expf gives e^x as float32, with a relative error below 2 ulp.
//
// Example:
//
//	fmt.Println(algo.Expf(1)) // 2.7182817
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func Expf(x float32) float32 {
	return internal.Expf(x)
}

// NormCDF gives the normal distribution function Phi(x) as float32.
//
// Example:
//
//	fmt.Println(algo.NormCDF(0)) // 0.5
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func NormCDF(x float32) float32 {
	return internal.NormCDF(x)
}

// Quantize encodes a matrix of rows x cols float32 values (one row after the other) in
// blocks of the kind; cols must be a multiple of the block (32, or 128 for Q1).
//
// Example:
//
//	w := make([]float32, 4*64) // 4 rows of 64 weights
//	m, err := algo.Quantize(algo.QKindQ8, w, 4, 64)
//	if err != nil {
//		return err
//	}
//
//	var (
//		a    algo.QDotArgs
//		sums [algo.TileRows]float32
//	)
//
//	m.Dot4QArgs(&a, 0, make([]float32, 64), &sums) // rows 0..3
//	algo.GoKernels().Dot4Q(&a)
//
// Revisions:
//   - 2026-12-19 10:31: initial creation
func Quantize(kind QKind, x []float32, rows, cols int) (*QMatrix, error) {
	return internal.Quantize(kind, x, rows, cols)
}

// EncodeQ8 writes the 32 bytes of a Q8 block of 32 values into q and gives its scale.
//
// Example:
//
//	x := make([]float32, 32)
//	x[0], x[1] = 127, -2
//
//	q := make([]byte, 32)
//	d := algo.EncodeQ8(x, q)
//
//	fmt.Println(d, int8(q[0]), int8(q[1])) // 1 127 -2
//
// Revisions:
//   - 2026-12-21 21:09: initial creation
func EncodeQ8(x []float32, q []byte) float32 {
	return internal.EncodeQ8(x, q)
}

// EncodeQ4 writes the 16 bytes of a Q4 block of 32 values into q and gives its scale. The
// first 16 values are in the low 4 bits, as q + 8.
//
// Example:
//
//	x := make([]float32, 32)
//	x[0] = -8
//
//	q := make([]byte, 16)
//	d := algo.EncodeQ4(x, q)
//
//	fmt.Println(d, q[0]) // 1 128: 0 for -8, and 8<<4 for x[16] = 0
//
// Revisions:
//   - 2026-12-21 21:09: initial creation
func EncodeQ4(x []float32, q []byte) float32 {
	return internal.EncodeQ4(x, q)
}

// EncodeQ1 writes the 16 bytes of a Q1 block of 128 values into q and gives its scale, the
// mean size of the values. A bit is 1 for a value that is not negative.
//
// Example:
//
//	x := make([]float32, 128)
//	for i := range x {
//		x[i] = -0.5
//	}
//
//	x[1] = 0.5
//
//	q := make([]byte, 16)
//	d := algo.EncodeQ1(x, q)
//
//	fmt.Println(d, q[0]) // 0.5 2
//
// Revisions:
//   - 2026-12-21 21:09: initial creation
func EncodeQ1(x []float32, q []byte) float32 {
	return internal.EncodeQ1(x, q)
}

// DecodeQ1 writes the 128 values of a Q1 block into y: d for a 1 bit in q, else -d.
//
// Example:
//
//	q := make([]byte, 16)
//	q[0] = 2
//
//	y := make([]float32, 128)
//	algo.DecodeQ1(y, q, 0.5)
//
//	fmt.Println(y[0], y[1]) // -0.5 0.5
//
// Revisions:
//   - 2026-12-21 21:09: initial creation
func DecodeQ1(y []float32, q []byte, d float32) {
	internal.DecodeQ1(y, q, d)
}

// NewQMatrix makes a quantized matrix with rows of cols values from its parts: q (the
// blocks of each row one after the other) and one scale for each block. The number of
// rows is len(scales) / (cols / block).
//
// Example:
//
//	// 2 rows of 32 Q8 values: 32 bytes and one scale for each row
//	m, err := algo.NewQMatrix(algo.QKindQ8, 32, make([]byte, 64), []float32{1, 1})
//	if err != nil {
//		return err
//	}
//
//	fmt.Println(m.Rows(), m.Cols(), m.Bytes()) // 2 32 72
//
// Revisions:
//   - 2026-12-19 10:31: initial creation
func NewQMatrix(kind QKind, cols int, q []byte, scales []float32) (*QMatrix, error) {
	return internal.NewQMatrix(kind, cols, q, scales)
}

// ParseQKind gives the kind with this name: "q8_0", "q4_0" or "q1_0" (any case).
//
// Example:
//
//	kind, err := algo.ParseQKind("q4_0")
//	if err != nil {
//		return err
//	}
//
//	fmt.Println(kind) // Q4_0
//
// Revisions:
//   - 2026-12-19 10:31: initial creation
func ParseQKind(name string) (QKind, error) {
	return internal.ParseQKind(name)
}

// HalfFloat changes the float16 bits h into a float32 (exact for all values).
//
// Example:
//
//	fmt.Println(algo.HalfFloat(0x3c00)) // 1
//
// Revisions:
//   - 2026-12-26 05:00: initial creation
func HalfFloat(h uint16) float32 {
	return internal.HalfFloat(h)
}

// FloatHalf changes a float32 into the bits of the nearest float16 (ties to even).
//
// Example:
//
//	fmt.Printf("%#04x\n", algo.FloatHalf(1)) // 0x3c00
//
// Revisions:
//   - 2026-12-26 05:00: initial creation
func FloatHalf(f float32) uint16 {
	return internal.FloatHalf(f)
}

// NewQRows gives the len(q)/n rows of n values in q and scales: row j at q[j*n:], its
// scales at scales[j*n/QBlock8:]. It gives ErrQuant if n is not a multiple of QBlock8 (1 or
// more) or if scales is too short.
//
// Example:
//
//	keys, err := algo.NewQRows(kq, ks, 64)
//	if err != nil {
//		return err
//	}
//
// Revisions:
//   - 2026-12-27 06:00: initial creation
//   - 2026-12-28 16:00: ErrQuant, not a panic
func NewQRows(q []byte, scales []float32, n int) (QRows, error) {
	return internal.NewQRows(q, scales, n)
}

// NewQRowsOf gives the rows of n values of the kind (QKindQ8, QKindQ4 or QKindQ1) in q and
// scales: as many rows as q has (QRowBytes for each row, n/QRowBlock scales). It gives
// ErrQuant for another kind, if n is not a multiple of QRowBlock (1 or more), or if scales
// is too short.
//
// Example:
//
//	keys, err := algo.NewQRowsOf(algo.QKindQ4, kq, ks, 64)
//	if err != nil {
//		return err
//	}
//
// Revisions:
//   - 2027-01-01 21:03: initial creation
func NewQRowsOf(kind QKind, q []byte, scales []float32, n int) (QRows, error) {
	return internal.NewQRowsOf(kind, q, scales, n)
}

// QRowBlock gives the number of values of one scale in QRows of the kind: 32 for Q8 and
// Q4, 64 for Q1, 0 for another kind.
//
// Example:
//
//	scales := make([]float32, rows*n/algo.QRowBlock(algo.QKindQ1))
//
// Revisions:
//   - 2027-01-01 21:03: initial creation
func QRowBlock(kind QKind) int {
	return internal.QRowBlock(kind)
}

// QRowBytes gives the bytes of n values of the kind in QRows: n for Q8, n/2 for Q4, n/8 for
// Q1.
//
// Example:
//
//	q := make([]byte, algo.QRowBytes(algo.QKindQ4, rows*n))
//
// Revisions:
//   - 2027-01-01 21:03: initial creation
func QRowBytes(kind QKind, n int) int {
	return internal.QRowBytes(kind, n)
}
