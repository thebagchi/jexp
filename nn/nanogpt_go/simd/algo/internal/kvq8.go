package internal

// The Q8 rows of the KV cache: the keys and the values of one head, one row of n values
// for each position, the rows one after the other (row j at q[j*n:], its scales at
// scales[j*n/QBlock8:]). The scores q . k use the integer dot products of Q8 rows
// (dot4i8) with q as Q8 blocks (QVector); the sum of the values changes the int8 values
// into float32 (axpyrq8).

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

// QRows are rows of Q8 blocks one after the other: n values in each row (a multiple of
// QBlock8), the q of row j at q[j*n:], its scales at scales[j*n/QBlock8:].
//
// Revisions:
//   - 2026-12-27 06:00: initial creation
type QRows struct {
	q      []byte
	scales []float32
	n      int
}

// NewQRows gives the len(q)/n rows of n values in q and scales. It gives ErrQuant if n is
// not a multiple of QBlock8 (1 or more), or if scales has less than one scale for each
// block of these rows.
//
// Example:
//
//	rows, err := NewQRows(kq[h*size*hs:(h+1)*size*hs], ks[h*size*hs/QBlock8:], hs)
//
// Revisions:
//   - 2026-12-27 06:00: initial creation
//   - 2026-12-28 16:00: ErrQuant, not a panic
func NewQRows(q []byte, scales []float32, n int) (QRows, error) {
	if n <= 0 || n%QBlock8 != 0 {
		return QRows{}, fmt.Errorf("%w: Q8 rows of %d values", ErrQuant, n)
	}

	rows := len(q) / n
	if len(scales) < rows*n/QBlock8 {
		return QRows{}, fmt.Errorf("%w: %d scales for %d Q8 rows of %d values", ErrQuant,
			len(scales), rows, n)
	}

	return QRows{q: q[:rows*n], scales: scales[:rows*n/QBlock8], n: n}, nil
}

// Rows gives the number of rows.
//
// Revisions:
//   - 2026-12-27 06:00: initial creation
func (r QRows) Rows() int {
	return len(r.q) / r.n
}

// Part gives the rows start..end-1; the caller checks 0 <= start <= end <= Rows (else it
// panics). It shares the memory of r.
//
// Revisions:
//   - 2026-12-27 06:00: initial creation
//   - 2026-12-28 16:00: the precondition
func (r QRows) Part(start, end int) QRows {
	nb := r.n / QBlock8

	return QRows{q: r.q[start*r.n : end*r.n], scales: r.scales[start*nb : end*nb], n: r.n}
}

// DotRowsQ8 sets scores[j] to row j . x for each j < len(scores), with the integer dot
// products of Q8 rows: dot4i8 for each 4 rows (a is the argument of each call; the caller
// keeps it, see QDotArgs), Go for the last 1..3 rows. x has n values.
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
func (k *Kernels) DotRowsQ8(a *QDotArgs, scores []float32, r QRows, x QVector) {
	var (
		nb = r.n / QBlock8
		j  = 0
	)

	if len(x.q) != r.n || len(scores) > r.Rows() {
		panic(fmt.Sprintf("Q8 rows of %d values, x of %d, %d of %d rows", r.n, len(x.q),
			len(scores), r.Rows()))
	}

	for ; j+TileRows <= len(scores); j += TileRows {
		*a = QDotArgs{
			q:        r.q[j*r.n : (j+TileRows)*r.n],
			rowBytes: r.n,
			scales:   r.scales[j*nb : (j+TileRows)*nb],
			x:        nil,
			sums:     (*[TileRows]float32)(scores[j:]),
			kind:     QKindQ8,
			xq:       x.q,
			xs:       x.scales,
			packed:   false,
			xsums:    x.sums,
		}
		k.dot4i8(a)
	}

	for ; j < len(scores); j++ {
		scores[j] = DotRowQ8(r.Part(j, j+1), x)
	}
}

// DotRowQ8 gives row 0 of r . x, with the order of the sums of Dot4IntGo.
//
// Benchmark: BenchmarkDotRowsQ8 (go).
//
// Revisions:
//   - 2026-12-27 06:00: initial creation
func DotRowQ8(r QRows, x QVector) float32 {
	var sum float32

	for b, dx := range x.scales {
		var (
			rq = r.q[b*QBlock8 : (b+1)*QBlock8]
			xq = x.q[b*QBlock8 : (b+1)*QBlock8]
		)

		sum += r.scales[b] * dx * float32(IntDotPart(QKindQ8, rq, xq))
	}

	return sum
}

// AxpyRowsQ8 adds p[j] * row j to o for each j < len(p); len(o) is the number of values of
// a row.
//
// Example:
//
//	k.AxpyRowsQ8(o, values, weights)
//
// Revisions:
//   - 2026-12-27 06:00: initial creation
func (k *Kernels) AxpyRowsQ8(o []float32, r QRows, p []float32) {
	if len(o) != r.n || len(p) > r.Rows() {
		panic(fmt.Sprintf("Q8 rows of %d values, o of %d, %d of %d rows", r.n, len(o),
			len(p), r.Rows()))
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
func CheckQRows(r QRows, rows int) bool {
	if rows == 0 {
		return false
	}

	var (
		_ = r.q[rows*r.n-1]
		_ = r.scales[rows*r.n/QBlock8-1]
	)

	return true
}
