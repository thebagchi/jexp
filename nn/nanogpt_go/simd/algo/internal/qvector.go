package internal

// Integer dot products, as llama.cpp: the activations become Q8 blocks of 32 values too
// (QVector), and a block of a row gives the int32 sum of 32 products of two int8 values.
// The row sum is the sum over the blocks of d_w * d_x * the int32 sum. The result is not
// the product with the float32 activations: the 8 bits of x give an error of up to
// d_x / 2 for each value. Only Q8 and Q4 rows have these kernels (IntDot).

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
//
// Benchmark: BenchmarkQVector.
func (v *QVector) Set(x []float32) {
	if len(x)%QBlock8 != 0 {
		panic(fmt.Sprintf("a vector of %d values in blocks of %d", len(x), QBlock8))
	}

	nb := len(x) / QBlock8
	v.q = slices.Grow(v.q[:0], len(x))[:len(x)]
	v.scales = slices.Grow(v.scales[:0], nb)[:nb]

	for b := range nb {
		v.scales[b] = EncodeQ8(x[b*QBlock8:(b+1)*QBlock8], v.q[b*QBlock8:(b+1)*QBlock8])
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
	return k == QKindQ8 || k == QKindQ4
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
		q:        m.q[r*rb : (r+TileRows)*rb],
		rowBytes: rb,
		scales:   m.scales[r*nb : (r+TileRows)*nb],
		x:        nil,
		sums:     sums,
		kind:     m.kind,
		xq:       x.q,
		xs:       x.scales,
	}
}

// DotRowInt gives row r . x with the integer dot products, in pure Go.
//
// Benchmark: BenchmarkDotRow.
func (m *QMatrix) DotRowInt(r int, x QVector) float32 {
	var (
		block, bytes = m.kind.QInfo()
		nb           = m.cols / block
		sum          float32
	)

	for b := range nb {
		at := r*nb + b
		sum += m.scales[at] * x.scales[b] * float32(IntDotBlock(
			m.kind,
			m.q[at*bytes:(at+1)*bytes],
			x.q[b*block:(b+1)*block],
		))
	}

	return sum
}

// IntDotBlock gives the sum of the products of the int8 values of one block (the bytes q,
// Q8 or Q4) with the int8 values xq.
func IntDotBlock(kind QKind, q, xq []byte) int32 {
	if kind == QKindQ4 {
		return IntDotQ4(q, xq)
	}

	return IntDotQ8(q, xq)
}

// IntDotQ8 is IntDotBlock for a Q8 block.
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

// IntDotQ4 is IntDotBlock for a Q4 block: value j has the low 4 bits of byte j, value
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

// Dot4IntGo does the integer dot4 of a in pure Go for the kind of block (Q8 or Q4).
//
// Benchmark: BenchmarkDot4Q.
func Dot4IntGo(kind QKind, a *QDotArgs) {
	var (
		block, bytes = kind.QInfo()
		nb           = len(a.xq) / block
	)

	for k := range TileRows {
		var sum float32

		for b := range nb {
			at := k*a.rowBytes + b*bytes
			sum += a.scales[k*nb+b] * a.xs[b] * float32(IntDotBlock(
				kind,
				a.q[at:at+bytes],
				a.xq[b*block:(b+1)*block],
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
