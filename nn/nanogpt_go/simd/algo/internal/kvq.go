package internal

// The kernels of all kinds of QRows (kvq8.go): the scores (DotRowsQ), the sum of the values
// (AxpyRowsQ) and the store of a row (EncodeRowQ). All use the kernels of the set: Q8 rows
// dot4i8, axpyrq8 and encodeBlocks, Q4 rows dot4i4 (the Q4_0 kernel of the matrices) and
// axpyrq4, Q1 rows dot4r1 and axpyrq1 (a scale for each 64 values); the Q4 and Q1 rows are
// written in Go (EncodeQ4, EncodeQ1).

import (
	"encoding/binary"
	"fmt"
)

// DotRowsQ sets scores[j] to row j . x for each j < len(scores), with the integer dot
// products of the kind of the rows: the dot4 kernel of the set for each 4 rows (RowsDot; a
// is the argument of each call, the caller keeps it, see QDotArgs), DotRowQ for the last
// 1..3 rows and for a kind without a dot4 kernel. x has n values.
//
// Example:
//
//	qv.Set(k, q)
//	k.DotRowsQ(&args, scores, keys, qv)
//
// Benchmark: BenchmarkDotRowsQ.
//
// Revisions:
//   - 2026-12-27 06:00: initial creation (DotRowsQ8)
//   - 2027-01-01 21:03: all kinds of QRows (DotRowsQ)
func (k *Kernels) DotRowsQ(a *QDotArgs, scores []float32, r QRows, x QVector) {
	if len(x.q) != r.n || len(scores) > r.Rows() {
		panic(fmt.Sprintf("%v rows of %d values, x of %d, %d of %d rows", r.kind, r.n,
			len(x.q), len(scores), r.Rows()))
	}

	j := 0

	if dot := k.RowsDot(r.kind); dot != nil {
		for ; j+TileRows <= len(scores); j += TileRows {
			*a = QDotArgs{
				q:        r.q[j*r.rb : (j+TileRows)*r.rb],
				rowBytes: r.rb,
				scales:   r.scales[j*r.nb : (j+TileRows)*r.nb],
				x:        nil,
				sums:     (*[TileRows]float32)(scores[j:]),
				kind:     r.kind,
				xq:       x.q,
				xs:       x.scales,
				packed:   false,
				xsums:    x.sums,
			}
			dot(a)
		}
	}

	for ; j < len(scores); j++ {
		scores[j] = DotRowQ(r.Part(j, j+1), x)
	}
}

// RowsDot gives the dot4 kernel of the set for 4 rows of the kind of QRows: dot4i8 for Q8,
// dot4i4 for Q4 (the blocks of both have one scale for each 32 values, as x), dot4r1 for Q1
// (a scale for each 64 values; the Q1 kernels of the matrices need blocks of 128 values).
//
// No benchmark: a switch.
//
// Revisions:
//   - 2027-01-01 21:03: initial creation
//   - 2027-01-01 21:59: dot4r1 for Q1
func (k *Kernels) RowsDot(kind QKind) func(a *QDotArgs) {
	switch kind {
	case QKindQ8:
		return k.dot4i8
	case QKindQ4:
		return k.dot4i4
	case QKindQ1:
		return k.dot4r1
	}

	return nil
}

// DotRowQ gives row 0 of r . x, with the order of the sums of Dot4IntGo: for each block of
// 32 values of x, the scale of the row times the scale of x times the integer dot product
// of the block (IntDotPart).
//
// Benchmark: BenchmarkDotRowsQ (go).
//
// Revisions:
//   - 2026-12-27 06:00: initial creation (DotRowQ8)
//   - 2027-01-01 21:03: all kinds of QRows (DotRowQ)
func DotRowQ(r QRows, x QVector) float32 {
	var (
		sum   float32
		block = QRowBlock(r.kind)
		n     = QRowBytes(r.kind, QBlock8)
	)

	for b, dx := range x.scales {
		var (
			rq = r.q[b*n : (b+1)*n]
			xq = x.q[b*QBlock8 : (b+1)*QBlock8]
		)

		sum += r.scales[b*QBlock8/block] * dx * float32(IntDotPart(r.kind, rq, xq))
	}

	return sum
}

// Dot4RowsQ1Go is the integer dot4 kernel of the go set for the Q1 rows of the KV cache
// (dot4r1): Dot4IntBlocksGo with a scale for each QRowBlock1 values.
//
// Benchmark: BenchmarkDotRowsQ (q1, go).
//
// Revisions:
//   - 2027-01-01 21:59: initial creation
func Dot4RowsQ1Go(a *QDotArgs) {
	Dot4IntBlocksGo(QKindQ1, QRowBlock1, a)
}

// AxpyRowsQ adds p[j] * row j to o for each j < len(p), with the kernel of the set for the
// kind of the rows: axpyrq8, axpyrq4 or axpyrq1. len(o) is the number of values of a row.
//
// Example:
//
//	k.AxpyRowsQ(o, values, weights)
//
// Benchmark: BenchmarkAxpyRowsQ.
//
// Revisions:
//   - 2027-01-01 21:03: initial creation
//   - 2027-01-01 21:59: the kernels of the set for Q4 and Q1
func (k *Kernels) AxpyRowsQ(o []float32, r QRows, p []float32) {
	if len(o) != r.n || len(p) > r.Rows() {
		panic(fmt.Sprintf("%v rows of %d values, o of %d, %d of %d rows", r.kind, r.n,
			len(o), len(p), r.Rows()))
	}

	switch r.kind {
	case QKindQ4:
		k.axpyrq4(o, r, p)
	case QKindQ1:
		k.axpyrq1(o, r, p)
	case QKindQ8:
		k.axpyrq8(o, r, p)
	}
}

// AxpyRowsQ4Go is the plain variant of axpyrq4 of the go set (AxpyVariants): for each row
// and block the factor p[j] * scale, then the 16 bytes of the block (value t in the low 4
// bits of byte t, value t+16 in the high 4 bits, both minus Q4Zero). The go set uses
// AxpyRowsQ4BiasGo (55.1 -> 49.5 us on the Jetson Orin Nano).
//
// Benchmark: BenchmarkAxpyVariants (q4/go).
//
// Revisions:
//   - 2027-01-01 21:03: initial creation
//   - 2027-01-01 22:35: a variant (the go set uses AxpyRowsQ4BiasGo)
func AxpyRowsQ4Go(o []float32, r QRows, p []float32) {
	const half = QBlock4 / NibblesPerByte

	for j, c := range p {
		row := r.q[j*r.rb : (j+1)*r.rb]

		for b := range r.nb {
			var (
				f      = c * r.scales[j*r.nb+b]
				q      = row[b*half : (b+1)*half]
				y      = o[b*QBlock4 : (b+1)*QBlock4]
				lo, hi = y[:half], y[half:QBlock4]
			)

			for t, v := range q {
				lo[t] += f * float32(int(v&NibbleMask)-Q4Zero)
				hi[t] += f * float32(int(v>>NibbleBits)-Q4Zero)
			}
		}
	}
}

// AxpyRowsQ1Go is axpyrq1 of the go set: for each row and block of QRowBlock1
// values the factor f = p[j] * scale, then +f for each bit 1 and -f for each bit 0 (value
// t is bit t%8 of byte t/8), without a branch. The go set uses AxpyRowsQ1BiasGo (92.9 ->
// 91.1 us on the Jetson Orin Nano).
//
// Benchmark: BenchmarkAxpyVariants (q1/go).
//
// Revisions:
//   - 2027-01-01 21:03: initial creation
//   - 2027-01-01 22:35: a variant (the go set uses AxpyRowsQ1BiasGo)
func AxpyRowsQ1Go(o []float32, r QRows, p []float32) {
	const bytes = QRowBlock1 / BitsPerByte

	for j, c := range p {
		row := r.q[j*r.rb : (j+1)*r.rb]

		for b := range r.nb {
			var (
				f  = c * r.scales[j*r.nb+b]
				fs = [2]float32{-f, f}
				q  = row[b*bytes : (b+1)*bytes]
				y  = o[b*QRowBlock1 : (b+1)*QRowBlock1]
			)

			for t := range y {
				y[t] += fs[q[t/BitsPerByte]>>(t%BitsPerByte)&1]
			}
		}
	}
}

// AxpyRowsQ4TableGo is a variant of axpyrq4 of the go set (AxpyVariants): AxpyRowsQ4Go with
// the 16 products f * (v - Q4Zero) of each block in a table (16 multiplications in place
// of 32, the same bits). Slower than AxpyRowsQ4Go on the Jetson Orin Nano (55 -> 81 us).
//
// Benchmark: BenchmarkAxpyVariants (q4/table/go).
//
// Revisions:
//   - 2027-01-01 22:22: initial creation (a variant)
func AxpyRowsQ4TableGo(o []float32, r QRows, p []float32) {
	const half = QBlock4 / NibblesPerByte

	var table [1 << NibbleBits]float32

	for j, c := range p {
		row := r.q[j*r.rb : (j+1)*r.rb]

		for b := range r.nb {
			var (
				f      = c * r.scales[j*r.nb+b]
				q      = row[b*half : (b+1)*half]
				y      = o[b*QBlock4 : (b+1)*QBlock4]
				lo, hi = y[:half], y[half:QBlock4]
			)

			for v := range table {
				table[v] = f * float32(v-Q4Zero)
			}

			for t, v := range q {
				lo[t] += table[v&NibbleMask]
				hi[t] += table[v>>NibbleBits]
			}
		}
	}
}

// AxpyRowsQ4BiasGo is axpyrq4 of the go set, the bias variant (AxpyVariants): for each
// block, o += f * u for the unsigned 4-bit values u of each row, then o += -8 * the sum of
// the factors f of the rows (Q4Zero; the product is exact). The order of the sums of the
// bias kernels of the other sets (QO4B_ROW, kvq8.h); float32 rounds f, as the kernels do.
//
// Benchmark: BenchmarkAxpyVariants (q4/bias/go).
//
// Revisions:
//   - 2027-01-01 22:22: initial creation
//   - 2027-01-01 22:34: f rounded
//   - 2027-01-01 22:35: axpyrq4 of the go set
func AxpyRowsQ4BiasGo(o []float32, r QRows, p []float32) {
	const half = QBlock4 / NibblesPerByte

	for b := range r.nb {
		var (
			y      = o[b*QBlock4 : (b+1)*QBlock4]
			lo, hi = y[:half], y[half:QBlock4]
			sum    float32
		)

		for j, c := range p {
			var (
				f  = float32(c * r.scales[j*r.nb+b])
				at = j*r.rb + b*half
			)

			sum += f

			for t, v := range r.q[at : at+half] {
				lo[t] += f * float32(v&NibbleMask)
				hi[t] += f * float32(v>>NibbleBits)
			}
		}

		for t := range y {
			y[t] += sum * -Q4Zero
		}
	}
}

// AxpyRowsQ1BiasGo is axpyrq1 of the go set, the bias variant (AxpyVariants): for each
// block, o += 2f where the bit is 1 (+0 where it is 0) for each row, then o -= the sum of
// the factors f of the rows. The same bits as the bias kernels of the other sets
// (QO1B_ROW, kvq8.h): float32 rounds f, else Go on arm64 fuses sum += c * scale (FMADD).
//
// Benchmark: BenchmarkAxpyVariants (q1/bias/go).
//
// Revisions:
//   - 2027-01-01 22:22: initial creation
//   - 2027-01-01 22:34: f rounded (the same bits as q1/bias/neon)
//   - 2027-01-01 22:35: axpyrq1 of the go set
func AxpyRowsQ1BiasGo(o []float32, r QRows, p []float32) {
	const bytes = QRowBlock1 / BitsPerByte

	for b := range r.nb {
		var (
			y   = o[b*QRowBlock1 : (b+1)*QRowBlock1]
			sum float32
		)

		for j, c := range p {
			var (
				f  = float32(c * r.scales[j*r.nb+b])
				fs = [2]float32{0, f + f}
				q  = r.q[j*r.rb+b*bytes : j*r.rb+(b+1)*bytes]
			)

			sum += f

			for t := range y {
				y[t] += fs[q[t/BitsPerByte]>>(t%BitsPerByte)&1]
			}
		}

		for t := range y {
			y[t] -= sum
		}
	}
}

// SameQ1Go and SameQ1BiasGo are the names of the go variants of Q1 (AxpyVariant.same): the
// variants of the other sets with the same bits name them.
//
// Revisions:
//   - 2027-01-01 22:38: initial creation
const (
	SameQ1Go     = "q1/go"
	SameQ1BiasGo = "q1/bias/go"
)

// AxpyVariant is one algorithm (a variant) of a values kernel of the KV cache, for the
// tests and the benchmarks of all variants (AxpyVariants): name is kind/algorithm/set, the
// rows must have a multiple of chunk values, same is the name of the go variant that gives
// the same bits ("" if FMA can change the last bit).
//
// Revisions:
//   - 2027-01-01 22:22: initial creation
type AxpyVariant struct {
	name  string
	kind  QKind
	chunk int
	same  string
	fn    func(o []float32, r QRows, p []float32)
}

// AsmAxpy gives the function of AxpyVariant for an assembly values kernel: it checks the
// rows (CheckQRows) and gives len(o) = n.
//
// No benchmark: a closure.
//
// Revisions:
//   - 2027-01-01 22:22: initial creation
func AsmAxpy(asm func(o []float32, q []byte, scales, p []float32)) func([]float32, QRows,
	[]float32) {
	return func(o []float32, r QRows, p []float32) {
		if CheckQRows(r, len(p)) {
			asm(o[:r.n], r.q, r.scales, p)
		}
	}
}

// AxpyVariants gives all variants of the values kernels: the go set (GoAxpyVariants) and
// the sets of this CPU (SimdAxpyVariants). The kernel sets use the fastest (axpyrq8,
// axpyrq4, axpyrq1).
//
// No benchmark: a list.
//
// Revisions:
//   - 2027-01-01 22:22: initial creation
func AxpyVariants() []AxpyVariant {
	return append(GoAxpyVariants(), SimdAxpyVariants()...)
}

// GoAxpyVariants gives the variants of the go set.
//
// No benchmark: a list.
//
// Revisions:
//   - 2027-01-01 22:22: initial creation
func GoAxpyVariants() []AxpyVariant {
	return []AxpyVariant{
		{"q8/go", QKindQ8, QBlock8, "", AxpyRowsQ8Go},
		{"q4/go", QKindQ4, QBlock4, "", AxpyRowsQ4Go},
		{"q4/table/go", QKindQ4, QBlock4, "", AxpyRowsQ4TableGo},
		{"q4/bias/go", QKindQ4, QBlock4, "", AxpyRowsQ4BiasGo},
		{SameQ1Go, QKindQ1, QRowBlock1, SameQ1Go, AxpyRowsQ1Go},
		{SameQ1BiasGo, QKindQ1, QRowBlock1, SameQ1BiasGo, AxpyRowsQ1BiasGo},
	}
}

// EncodeRowQ writes the n values of x as row j of r: EncodeBlocks of the set for Q8 (sums is
// the room for its block sums, n/32), EncodeQ4 for each block of a Q4 row, EncodeQ1 for
// each block of QRowBlock1 values of a Q1 row (the scale is the mean of |x|).
//
// Example:
//
//	k.EncodeRowQ(keys, h*size+j, key[h*hs:(h+1)*hs], sums)
//
// Benchmark: BenchmarkEncodeRowQ.
//
// Revisions:
//   - 2027-01-01 21:03: initial creation
func (k *Kernels) EncodeRowQ(r QRows, j int, x []float32, sums []int32) {
	var (
		q = r.q[j*r.rb : (j+1)*r.rb]
		s = r.scales[j*r.nb : (j+1)*r.nb]
	)

	x = x[:r.n]

	switch r.kind {
	case QKindQ4:
		k.encrq4(q, s, x)
	case QKindQ1:
		k.encrq1(q, s, x)
	case QKindQ8:
		k.EncodeBlocks(q, s, sums, x)
	}
}

// EncodeRowQ4Go is encrq4 of the go set: EncodeQ4 for each block of a Q4 row (q the
// len(scales)*16 bytes, x the len(scales)*32 values).
//
// Benchmark: BenchmarkEncodeRowQ (Q4, go).
//
// Revisions:
//   - 2027-01-01 23:36: initial creation
func EncodeRowQ4Go(q []byte, scales, x []float32) {
	const half = QBlock4 / NibblesPerByte

	for b := range scales {
		scales[b] = EncodeQ4(x[b*QBlock4:(b+1)*QBlock4], q[b*half:(b+1)*half])
	}
}

// AsmEncodeQ4 gives encrq4 for an assembly Q4 encoder (NAME_QENC4, kvq8_amd64.h, and
// EncodeRowQ4NEONAsm): the kernel gives the number of blocks that it wrote before a block
// for EncodeQ4 (a tie of +m and -m, or a NaN), EncodeQ4 writes that block, and the kernel
// goes on after it. The bits are those of EncodeRowQ4Go.
//
// No benchmark: a closure (BenchmarkEncodeRowQ).
//
// Revisions:
//   - 2027-01-01 23:36: initial creation
func AsmEncodeQ4(asm func(q []byte, scales, x []float32) int) func(q []byte, scales,
	x []float32) {
	const half = QBlock4 / NibblesPerByte

	return func(q []byte, scales, x []float32) {
		var (
			nb = len(scales)
			qb = q[:nb*half]
			xb = x[:nb*QBlock4]
		)

		for b := 0; b < nb; b++ {
			b += asm(qb[b*half:], scales[b:], xb[b*QBlock4:])

			if b < nb {
				at := b * QBlock4
				scales[b] = EncodeQ4(xb[at:at+QBlock4], qb[b*half:(b+1)*half])
			}
		}
	}
}

// QE1Sums is the number of the partial sums of |x| of EncodeQ1Lanes: the lanes of avx512,
// 2 registers of avx2, 4 of sse and neon.
//
// Revisions:
//   - 2027-01-01 23:41: initial creation
const (
	QE1Sums = 16
)

// EncodeQ1Lanes writes the 64 sign bits of one Q1 block of the KV cache (1 where x >= 0,
// as EncodeQ1) and gives its scale, the mean of |x|, with the order of the sums of the SIMD
// encoders (QE1_STEP, kvq8.h): sum i of |x| of the values i, i+16, i+32, i+48, then the
// sums i and i+8, i+4, i+2, i+1 (the halves, as F_HSUM). EncodeQ1 adds the 64 values one
// after the other (the Q1_0 matrices); the scales can differ in the last bits. Q1Abs,
// Q1Bits and Q1FusedBits have one form for each GOARCH (kvq1_amd64.go, kvq1_other.go),
// with the same bits. The 16 sums are variables, not an array, so that they stay in
// registers.
//
// Benchmark: BenchmarkEncodeRowQ (Q1, go).
//
// Revisions:
//   - 2027-01-01 23:41: initial creation
//   - 2027-01-02 06:51: 16 sum variables, Q1Abs, Q1Bits and Q1FusedBits for each GOARCH
func EncodeQ1Lanes(x []float32, q []byte) float32 {
	var (
		s0, s1, s2, s3, s4, s5, s6, s7       float32
		s8, s9, s10, s11, s12, s13, s14, s15 float32
		w                                    uint64
	)

	x = x[:QRowBlock1]

	for c := 0; c < QRowBlock1; c += QE1Sums {
		p := x[c : c+QE1Sums : c+QE1Sums]
		s0 += Q1Abs(p[0])
		s1 += Q1Abs(p[1])
		s2 += Q1Abs(p[2])
		s3 += Q1Abs(p[3])
		s4 += Q1Abs(p[4])
		s5 += Q1Abs(p[5])
		s6 += Q1Abs(p[6])
		s7 += Q1Abs(p[7])
		s8 += Q1Abs(p[8])
		s9 += Q1Abs(p[9])
		s10 += Q1Abs(p[10])
		s11 += Q1Abs(p[11])
		s12 += Q1Abs(p[12])
		s13 += Q1Abs(p[13])
		s14 += Q1Abs(p[14])
		s15 += Q1Abs(p[15])

		if Q1FusedBits {
			w |= Q1Bits(p) << c
		}
	}

	s0, s1, s2, s3 = s0+s8, s1+s9, s2+s10, s3+s11
	s4, s5, s6, s7 = s4+s12, s5+s13, s6+s14, s7+s15
	s0, s1, s2, s3 = s0+s4, s1+s5, s2+s6, s3+s7
	s0, s1 = s0+s2, s1+s3
	s0 += s1

	if !Q1FusedBits {
		w = Q1Bits(x)
	}

	binary.LittleEndian.PutUint64(q, w)

	return s0 / QRowBlock1
}

// EncodeRowQ1Go is encrq1 of the go set: EncodeQ1Lanes for each block of a Q1 row (q the
// len(scales)*8 bytes, x the len(scales)*64 values).
//
// Benchmark: BenchmarkEncodeRowQ (Q1, go).
//
// Revisions:
//   - 2027-01-01 23:41: initial creation
func EncodeRowQ1Go(q []byte, scales, x []float32) {
	const bytes = QRowBlock1 / BitsPerByte

	for b := range scales {
		scales[b] = EncodeQ1Lanes(x[b*QRowBlock1:(b+1)*QRowBlock1], q[b*bytes:(b+1)*bytes])
	}
}

// AsmEncodeQ1 gives encrq1 for an assembly Q1 encoder (NAME_QENC1, kvq8_amd64.h, and
// EncodeRowQ1NEONAsm): it checks the bounds. The bits are those of EncodeRowQ1Go.
//
// No benchmark: a closure (BenchmarkEncodeRowQ).
//
// Revisions:
//   - 2027-01-01 23:41: initial creation
func AsmEncodeQ1(asm func(q []byte, scales, x []float32)) func(q []byte, scales,
	x []float32) {
	return func(q []byte, scales, x []float32) {
		nb := len(scales)
		asm(q[:nb*QRowBlock1/BitsPerByte], scales, x[:nb*QRowBlock1])
	}
}
