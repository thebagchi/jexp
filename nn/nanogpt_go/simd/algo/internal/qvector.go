package internal

// Integer dot products, as llama.cpp: the activations become Q8 blocks of 32 values too
// (QVector), and a block of a row gives the int32 sum of 32 products of two int8 values.
// The row sum is the sum over the blocks of d_w * d_x * the int32 sum. The result is not
// the product with the float32 activations: the 8 bits of x give an error of up to
// d_x / 2 for each value. The kernels go through x in parts of 32 values (one scale of
// x): for Q8 and Q4 a part is one block of the row; a Q1 block of 128 values has 4 parts
// with the same d_w, and in a part each value is +x or -x (the sign bit).

import (
	"fmt"
	"slices"
)

// QVector is a vector of float32 values as Q8 blocks of QBlock8 values: q has one int8 for
// each value, scales one float32 for each block. The zero value is an empty vector; Set
// gives it values.
type QVector struct {
	q      []byte
	scales []float32
}

// Set encodes x as the vector (EncodeQ8 for each block); len(x) must be a multiple of
// QBlock8. It uses the memory of the vector again when it is large enough.
func (v *QVector) Set(x []float32) {
	v.SetLen(len(x))
	v.SetPart(x, 0)
}

// SetLen makes v a vector of n values, a multiple of QBlock8; SetPart gives them their
// values. It uses the memory of the vector again when it is large enough.
func (v *QVector) SetLen(n int) {
	if n%QBlock8 != 0 || n < 0 {
		panic(fmt.Sprintf("a vector of %d values in blocks of %d", n, QBlock8))
	}

	nb := n / QBlock8
	v.q = slices.Grow(v.q[:0], n)[:n]
	v.scales = slices.Grow(v.scales[:0], nb)[:nb]
}

// SetPart encodes x as the values start..start+len(x)-1 of v (EncodeQ8 for each block);
// start and len(x) must be multiples of QBlock8. Goroutines can set parts that do not
// overlap at the same time.
//
// Benchmark: BenchmarkQVector.
func (v *QVector) SetPart(x []float32, start int) {
	end := start + len(x)
	if start%QBlock8 != 0 || len(x)%QBlock8 != 0 || start < 0 || end > len(v.q) {
		panic(fmt.Sprintf("values %d..%d of a vector of %d", start, end-1, len(v.q)))
	}

	var (
		q      = v.q[start:end]
		scales = v.scales[start/QBlock8 : end/QBlock8]
	)

	for b := range scales {
		scales[b] = EncodeQ8(x[b*QBlock8:(b+1)*QBlock8], q[b*QBlock8:(b+1)*QBlock8])
	}
}

// Len gives the number of values.
func (v *QVector) Len() int {
	return len(v.q)
}

// Part gives the values start..end-1 as a vector; start and end must be multiples of
// QBlock8. It shares the memory of v.
func (v *QVector) Part(start, end int) QVector {
	if start%QBlock8 != 0 || end%QBlock8 != 0 || start < 0 || end < start || end > len(v.q) {
		panic(fmt.Sprintf("values %d..%d of a vector of %d", start, end-1, len(v.q)))
	}

	return QVector{
		q:      v.q[start:end:end],
		scales: v.scales[start/QBlock8 : end/QBlock8 : end/QBlock8],
	}
}

// IntDot tells if the kernel sets have integer dot products for the rows of this kind.
func (k QKind) IntDot() bool {
	return k == QKindQ8 || k == QKindQ4 || k == QKindQ1
}

// IntBytes gives the bytes of a row for one part of 32 values (QBlock8) of x: 32 for Q8,
// 16 for Q4, 4 for Q1.
func (k QKind) IntBytes() int {
	block, bytes := k.QInfo()

	return bytes * QBlock8 / block
}

// Dot4IntArgs sets a to the arguments of an integer dot4 kernel for the rows r..r+3, the
// vector x and sums; it panics if the kind has no integer kernel, or if the rows or x do
// not fit.
func (m *QMatrix) Dot4IntArgs(a *QDotArgs, r int, x QVector, sums *[TileRows]float32) {
	block, _ := m.kind.QInfo()
	nb, rb := m.cols/block, m.RowBytes()

	if !m.kind.IntDot() || r < 0 || r+TileRows > m.rows || len(x.q) != m.cols {
		panic(fmt.Sprintf("integer dot4 of %v rows %d..%d of %d, x %d of %d", m.kind, r,
			r+TileRows-1, m.rows, len(x.q), m.cols))
	}

	*a = QDotArgs{
		q:        m.q[r*rb : (r+TileRows)*rb : len(m.q)],
		rowBytes: rb,
		scales:   m.scales[r*nb : (r+TileRows)*nb : len(m.scales)],
		x:        nil,
		sums:     sums,
		kind:     m.kind,
		xq:       x.q,
		xs:       x.scales,
	}
}

// NextRows moves a (Dot4IntArgs) from the rows r..r+3 to the rows r+4..r+7 of the same
// matrix, without the work of Dot4IntArgs; it panics if the matrix has no rows r+4..r+7.
func (a *QDotArgs) NextRows() {
	var (
		nq = len(a.q)
		ns = len(a.scales)
	)

	a.q = a.q[nq : 2*nq]
	a.scales = a.scales[ns : 2*ns]
}

// SetIntX sets the vector x and the sums of a (Dot4IntArgs) for the next kernel call; it
// panics if x does not have the length of the earlier x.
func (a *QDotArgs) SetIntX(x QVector, sums *[TileRows]float32) {
	if len(x.q) != len(a.xq) || len(x.scales) != len(a.xs) {
		panic(fmt.Sprintf("integer dot4 x %d, not %d", len(x.q), len(a.xq)))
	}

	a.xq, a.xs, a.sums = x.q, x.scales, sums
}

// DotRowInt gives row r . x with the integer dot products, in pure Go.
//
// Benchmark: BenchmarkDotRow.
func (m *QMatrix) DotRowInt(r int, x QVector) float32 {
	var (
		block, _ = m.kind.QInfo()
		rb       = m.RowBytes()
		n        = m.kind.IntBytes()
		scales   = m.scales[r*(m.cols/block):]
		sum      float32
	)

	for b, dx := range x.scales {
		sum += scales[b*QBlock8/block] * dx * float32(IntDotPart(
			m.kind,
			m.q[r*rb+b*n:r*rb+(b+1)*n],
			x.q[b*QBlock8:(b+1)*QBlock8],
		))
	}

	return sum
}

// IntDotPart gives the sum of the products of the values of one part of a row (the bytes
// q, IntBytes) with the 32 int8 values xq.
func IntDotPart(kind QKind, q, xq []byte) int32 {
	switch kind {
	case QKindQ4:
		return IntDotQ4(q, xq)
	case QKindQ1:
		return IntDotQ1(q, xq)
	case QKindQ8:
	}

	return IntDotQ8(q, xq)
}

// IntDotQ8 is IntDotPart for a Q8 block.
//
// Benchmark: BenchmarkDot4Q.
func IntDotQ8(q, xq []byte) int32 {
	var s int32

	xq = xq[:len(q)]

	for j, v := range q {
		s += int32(int8(v)) * int32(int8(xq[j])) //nolint:gosec // the bits of an int8
	}

	return s
}

// IntDotQ4 is IntDotPart for a Q4 block: value j has the low 4 bits of byte j, value
// j+16 the high 4 bits, both minus 8.
//
// Benchmark: BenchmarkDot4Q.
func IntDotQ4(q, xq []byte) int32 {
	var (
		s    int32
		half = len(q)
	)

	xq = xq[:2*half]

	for j, v := range q {
		var (
			lo = int32(v&NibbleMask) - Q4Zero
			hi = int32(v>>NibbleBits) - Q4Zero
		)

		s += lo*int32(int8(xq[j])) + hi*int32(int8(xq[half+j])) //nolint:gosec // int8 bits
	}

	return s
}

// IntDotQ1 is IntDotPart for a part of a Q1 block: value j is +x where bit j%8 of byte
// j/8 is 1, else -x (no branch: x XOR m - m with m = 0 or -1).
//
// Benchmark: BenchmarkDot4Q.
func IntDotQ1(q, xq []byte) int32 {
	var s int32

	xq = xq[:len(q)*BitsPerByte]

	for j, v := range xq {
		var (
			x = int32(int8(v)) //nolint:gosec // the bits of an int8
			m = int32(q[j/BitsPerByte]>>(j%BitsPerByte)&1) - 1
		)

		s += x ^ m - m
	}

	return s
}

// Dot4IntGo does the integer dot4 of a in pure Go for the kind of block (Q8, Q4 or Q1).
//
// Benchmark: BenchmarkDot4Q.
func Dot4IntGo(kind QKind, a *QDotArgs) {
	var (
		block, _ = kind.QInfo()
		n        = kind.IntBytes()
		nb       = len(a.xq) / block
	)

	for k := range TileRows {
		var sum float32

		for b, dx := range a.xs {
			at := k*a.rowBytes + b*n
			sum += a.scales[k*nb+b*QBlock8/block] * dx * float32(IntDotPart(
				kind,
				a.q[at:at+n],
				a.xq[b*QBlock8:(b+1)*QBlock8],
			))
		}

		a.sums[k] = sum
	}
}

// Dot4IntQ8Go is the integer Q8 dot4 kernel of the go set.
func Dot4IntQ8Go(a *QDotArgs) {
	Dot4IntGo(QKindQ8, a)
}

// Dot4IntQ4Go is the integer Q4 dot4 kernel of the go set.
func Dot4IntQ4Go(a *QDotArgs) {
	Dot4IntGo(QKindQ4, a)
}

// Dot4IntQ1Go is the integer Q1 dot4 kernel of the go set.
func Dot4IntQ1Go(a *QDotArgs) {
	Dot4IntGo(QKindQ1, a)
}
