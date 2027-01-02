package internal

// The quantized rows of the KV cache: the keys and the values of one head, one row of n
// values for each position, the rows one after the other (row j at q[j*RowBytes:], its
// scales at scales[j*n/block:]). The kinds: Q8 (int8 values, a scale for each 32), Q4 (the
// Q4_0 blocks of 32 values) and Q1 (one bit for each value, a scale for each QRowBlock1
// values: a GPT-2 head is 64 values, less than a Q1_0 block of the matrices). The scores
// q . k use the integer dot products with q as Q8 blocks (QVector): dot4i8 for Q8, dot4i4
// for Q4, IntDotQ1 for Q1; the sum of the values changes the values into float32 (axpyrq8,
// axpyrq4, axpyrq1).

import (
	"fmt"
)

// QChunkNEON is the number of values of o in the registers of the neon kernel of
// AxpyRowsQ8 (one GPT-2 head, 2 blocks).
//
// Revisions:
//   - 2026-12-27 06:00: initial creation
const (
	QChunkNEON = 64
)

// QRowBlock1 is the number of values of one scale of a Q1 row of QRows: 64 bits, one GPT-2
// head.
//
// Revisions:
//   - 2027-01-01 21:03: initial creation
const (
	QRowBlock1 = 64
)

// QRows are rows of quantized values one after the other: n values in each row (a multiple
// of QRowBlock of the kind), the q of row j at q[j*rb:], its nb scales at scales[j*nb:].
//
// Revisions:
//   - 2026-12-27 06:00: initial creation
//   - 2027-01-01 21:03: the kind (Q8, Q4, Q1), rb and nb
type QRows struct {
	q      []byte
	scales []float32
	n      int
	kind   QKind
	rb, nb int
}

// QRowBlock gives the number of values of one scale in a row of QRows of the kind: 32 for
// Q8 and Q4, QRowBlock1 for Q1, 0 for no kind.
//
// Revisions:
//   - 2027-01-01 21:03: initial creation
func QRowBlock(kind QKind) int {
	switch kind {
	case QKindQ8, QKindQ4:
		return QBlock8
	case QKindQ1:
		return QRowBlock1
	}

	return 0
}

// QRowBytes gives the bytes of q for n values of the kind in QRows: n for Q8, n/2 for Q4,
// n/8 for Q1.
//
// Revisions:
//   - 2027-01-01 21:03: initial creation
func QRowBytes(kind QKind, n int) int {
	switch kind {
	case QKindQ4:
		return n / NibblesPerByte
	case QKindQ1:
		return n / BitsPerByte
	case QKindQ8:
	}

	return n
}

// NewQRows gives the len(q)/n rows of n Q8 values in q and scales (NewQRowsOf).
//
// Example:
//
//	rows, err := NewQRows(kq[h*size*hs:(h+1)*size*hs], ks[h*size*hs/QBlock8:], hs)
//
// Revisions:
//   - 2026-12-27 06:00: initial creation
//   - 2026-12-28 16:00: ErrQuant, not a panic
//   - 2027-01-01 21:03: the rows of NewQRowsOf
func NewQRows(q []byte, scales []float32, n int) (QRows, error) {
	return NewQRowsOf(QKindQ8, q, scales, n)
}

// NewQRowsOf gives the rows of n values of the kind in q and scales: as many rows as q has
// (QRowBytes). It gives ErrQuant for a kind without rows, if n is not a multiple of
// QRowBlock (1 or more), or if scales has less than one scale for each block of these rows.
//
// Example:
//
//	rows, err := NewQRowsOf(QKindQ4, kq, ks, 64)
//
// Revisions:
//   - 2027-01-01 21:03: initial creation (from NewQRows)
func NewQRowsOf(kind QKind, q []byte, scales []float32, n int) (QRows, error) {
	block := QRowBlock(kind)
	if block == 0 || n <= 0 || n%block != 0 {
		return QRows{}, fmt.Errorf("%w: %v rows of %d values", ErrQuant, kind, n)
	}

	var (
		rb, nb = QRowBytes(kind, n), n / block
		rows   = len(q) / rb
	)

	if len(scales) < rows*nb {
		return QRows{}, fmt.Errorf("%w: %d scales for %d %v rows of %d values", ErrQuant,
			len(scales), rows, kind, n)
	}

	r := QRows{q: q[:rows*rb], scales: scales[:rows*nb], n: n, kind: kind, rb: rb, nb: nb}

	return r, nil
}

// Rows gives the number of rows.
//
// Revisions:
//   - 2026-12-27 06:00: initial creation
//   - 2027-01-01 21:03: the bytes of a row (rb)
func (r QRows) Rows() int {
	return len(r.q) / r.rb
}

// Kind gives the kind of the rows.
//
// Revisions:
//   - 2027-01-01 21:03: initial creation
func (r QRows) Kind() QKind {
	return r.kind
}

// Part gives the rows start..end-1; the caller checks 0 <= start <= end <= Rows (else it
// panics). It shares the memory of r.
//
// Revisions:
//   - 2026-12-27 06:00: initial creation
//   - 2026-12-28 16:00: the precondition
//   - 2027-01-01 21:03: the bytes and the scales of a row (rb, nb)
func (r QRows) Part(start, end int) QRows {
	r.q, r.scales = r.q[start*r.rb:end*r.rb], r.scales[start*r.nb:end*r.nb]

	return r
}

// DotRowsQ8 sets scores[j] to row j . x for each j < len(scores), with the integer dot
// products of Q8 rows (DotRowsQ of Q8 rows).
//
// Example:
//
//	qv.Set(k, q)
//	k.DotRowsQ8(&args, scores, keys, qv)
//
// Benchmark: BenchmarkDotRowsQ8.
//
// Revisions:
//   - 2026-12-27 06:00: initial creation
//   - 2027-01-01 21:03: DotRowsQ for Q8 rows (it panics for another kind)
func (k *Kernels) DotRowsQ8(a *QDotArgs, scores []float32, r QRows, x QVector) {
	if r.kind != QKindQ8 {
		panic(fmt.Sprintf("DotRowsQ8 of %v rows", r.kind))
	}

	k.DotRowsQ(a, scores, r, x)
}

// DotRowQ8 gives row 0 of r . x for Q8 rows (DotRowQ).
//
// Benchmark: BenchmarkDotRowsQ8 (go).
//
// Revisions:
//   - 2026-12-27 06:00: initial creation
//   - 2027-01-01 21:03: DotRowQ
func DotRowQ8(r QRows, x QVector) float32 {
	return DotRowQ(r, x)
}

// AxpyRowsQ8 adds p[j] * row j to o for each j < len(p); len(o) is the number of values of
// a row. It panics for rows of another kind (AxpyRowsQ).
//
// Example:
//
//	k.AxpyRowsQ8(o, values, weights)
//
// Revisions:
//   - 2026-12-27 06:00: initial creation
//   - 2027-01-01 21:03: a panic for rows of another kind
func (k *Kernels) AxpyRowsQ8(o []float32, r QRows, p []float32) {
	if r.kind != QKindQ8 || len(o) != r.n || len(p) > r.Rows() {
		panic(fmt.Sprintf("%v rows of %d values, o of %d, %d of %d rows", r.kind, r.n,
			len(o), len(p), r.Rows()))
	}

	k.axpyrq8(o, r, p)
}

// AxpyRowsQ8Go is axpyrq8 in pure Go: for each row and block the factor p[j] * scale, then
// the values of the block.
//
// Benchmark: BenchmarkAxpyRowsQ8 (go).
//
// Revisions:
//   - 2026-12-27 06:00: initial creation
func AxpyRowsQ8Go(o []float32, r QRows, p []float32) {
	nb := r.n / QBlock8

	for j, c := range p {
		row := r.q[j*r.n : (j+1)*r.n]

		for b := range nb {
			var (
				f = c * r.scales[j*nb+b]
				q = row[b*QBlock8 : (b+1)*QBlock8]
				y = o[b*QBlock8 : (b+1)*QBlock8]
			)

			for t, v := range q {
				y[t] += f * float32(int8(v)) //nolint:gosec // the bits of an int8
			}
		}
	}
}

// CheckQRows tells if r has rows for an assembly kernel (at least one); it panics if
// there are fewer than rows. The assembly code reads them without bounds checks.
//
// No benchmark: two bounds checks.
//
// Revisions:
//   - 2026-12-27 06:00: initial creation
//   - 2027-01-01 21:03: the bytes and the scales of a row (rb, nb)
func CheckQRows(r QRows, rows int) bool {
	if rows == 0 {
		return false
	}

	var (
		_ = r.q[rows*r.rb-1]
		_ = r.scales[rows*r.nb-1]
	)

	return true
}
