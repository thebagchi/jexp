package internal

// Integer dot products, as llama.cpp: the activations become Q8 blocks of 32 values too
// (QVector), and a block of a row gives the int32 sum of 32 products of two int8 values.
// The row sum is the sum over the blocks of d_w * d_x * the int32 sum. The result is not
// the product with the float32 activations: the 8 bits of x give an error of up to
// d_x / 2 for each value. The kernels go through x in parts of 32 values (one scale of
// x): for Q8 and Q4 a part is one block of the row; a Q1 block of 128 values has 4 parts
// with the same d_w, and in a part each value is +x or -x (the sign bit).

import (
	"encoding/binary"
	"fmt"
	"math/bits"
	"slices"
)

// QVector is a vector of float32 values as Q8 blocks of QBlock8 values: q has one int8 for
// each value, scales one float32 for each block, sums the sum of the int8 values of each
// block (SumQ8). The zero value is an empty vector; Set gives it values.
//
// Revisions:
//   - 2026-12-22 13:32: initial creation
//   - 2026-12-24 01:41: the sums of the blocks of x for the Q1 integer kernel
type QVector struct {
	q      []byte
	scales []float32
	sums   []int32
}

// The SWAR constants of SumQ8: ByteLanes has 0x00ff in each 16-bit lane, LaneOnes 1 in each
// 16-bit lane; LaneSumShift moves the sum of the 4 lanes to the low bits; ByteBias is the
// bias of an int8 XOR HighBits (0..255 for -128..127).
//
// Revisions:
//   - 2026-12-24 01:41: initial creation
const (
	ByteLanes    = 0x00ff00ff00ff00ff
	LaneOnes     = 0x0001000100010001
	LaneSumShift = 48
	ByteBias     = 128
)

// The SWAR constants of the integer dot products of the go set (the lanes of a uint64):
//   - ByteRep has 1 in each byte, BitSelect bit j in byte j: (b * ByteRep) & BitSelect
//     has bit j of the byte b in byte j; Low7Bits has 0x7f in each byte. ByteSumShift
//     moves the sum of the 8 bytes (after a multiplication by ByteRep) to the low bits.
//   - LaneBits is the width of a 16-bit lane; WordLanes has 0xffff in the low half of each
//     32-bit lane; NibbleLanes has 0x000f and LaneSigns 0x0080 in each 16-bit lane.
//   - A product of two uint64 with 4 values in 16-bit lanes (one in the reverse order)
//     has the sum of the 4 products in lane 3. LaneRound (2^47) rounds the lower lanes
//     away, and 2^63 adds LaneBias to lane 3, so that the sum is unsigned there.
//   - Q4Groups is the number of groups of 4 values in a half of a Q4 block (16 values).
//
// Revisions:
//   - 2026-12-25 12:30: initial creation
const (
	ByteRep      = 0x0101010101010101
	BitSelect    = 0x8040201008040201
	Low7Bits     = 0x7f7f7f7f7f7f7f7f
	ByteSumShift = 56
	LaneBits     = 16
	WordLanes    = 0x0000ffff0000ffff
	NibbleLanes  = 0x000f000f000f000f
	LaneSigns    = 0x0080008000800080
	LaneRound    = 1<<63 | 1<<47
	LaneBias     = 1 << 15
	Q4Groups     = QBlock4 / NibblesPerByte / QDotBytes
)

// Q4XLanes are the 32 int8 values of a block of x in 16-bit lanes, for the SWAR products of
// Q4 (Dot): group g (4 values, in the reverse order, as signed lanes) of the block in
// lane word g. The 4 rows of a dot4 kernel use the same lanes.
//
// Revisions:
//   - 2026-12-25 12:30: initial creation
type Q4XLanes [QBlock4 / QDotBytes]uint64

// Set sets the lanes from the first QBlock4 bytes of xq.
//
// Example:
//
//	var x Q4XLanes
//	x.Set(xq[b*QBlock4:]) // block b of a QVector
//	s := x.Dot(row)       // IntDotQ4(row, xq[b*QBlock4:])
//
// Benchmark: BenchmarkDot4Q.
//
// Revisions:
//   - 2026-12-25 12:30: initial creation
func (l *Q4XLanes) Set(xq []byte) {
	le := binary.LittleEndian

	xq = xq[:QBlock4]

	for g := range l {
		l[g] = LaneSigned(Spread16(bits.ReverseBytes32(le.Uint32(xq[g*QDotBytes:]))))
	}
}

// Dot is IntDotQ4 of the 16 bytes of a Q4 block q with the block of x of the lanes: for
// each 4 bytes of q one multiplication for the low 4 bits and one for the high 4 bits.
// Two sums of 4 products each keep lane 3 in 16 bits for all bytes of q and x.
//
// Example:
//
//	var x Q4XLanes
//	x.Set(xq)
//	s := x.Dot(q) // the same as IntDotQ4(q, xq)
//
// Benchmark: BenchmarkDot4Q.
//
// Revisions:
//   - 2026-12-25 12:30: initial creation
func (l *Q4XLanes) Dot(q []byte) int32 {
	var (
		le  = binary.LittleEndian
		sum [2]uint64
	)

	q = q[:QBlock4/NibblesPerByte]

	for i := range Q4Groups {
		var (
			n  = Spread16(le.Uint32(q[i*QDotBytes:]))
			lo = n&NibbleLanes - Q4Zero*LaneOnes
			hi = n>>NibbleBits&NibbleLanes - Q4Zero*LaneOnes
		)

		sum[i/2] += lo*l[i] + hi*l[Q4Groups+i]
	}

	return LaneSum(sum[0]) + LaneSum(sum[1])
}

// Spread16 gives the 4 bytes of w in the 16-bit lanes of a uint64 (byte i in lane i).
//
// Example:
//
//	v := Spread16(0x04030201) // 0x0004000300020001
//
// Revisions:
//   - 2026-12-25 12:30: initial creation
func Spread16(w uint32) uint64 {
	v := uint64(w)
	v = (v | v<<LaneBits) & WordLanes

	return (v | v<<BitsPerByte) & ByteLanes
}

// LaneSigned makes the bytes in the 16-bit lanes of v signed: a lane of 128..255 becomes
// -128..-1 (as a part of the sum of the lanes times 2^16i).
//
// Example:
//
//	v := LaneSigned(0x00ff) // -1 in lane 0
//
// Revisions:
//   - 2026-12-25 12:30: initial creation
func LaneSigned(v uint64) uint64 {
	return v - (v&LaneSigns)<<1
}

// LaneSum gives lane 3 of a sum of SWAR products (Q4XLanes.Dot): the sum must be in
// -LaneBias..LaneBias-1, and the lower lanes in -2^47..2^47-1.
//
// Example:
//
//	s := LaneSum(uint64(5) << LaneSumShift) // 5
//
// Revisions:
//   - 2026-12-25 12:30: initial creation
func LaneSum(v uint64) int32 {
	return int32((v+LaneRound)>>LaneSumShift) - LaneBias
}

// Set encodes x as the vector with the EncodeBlocks kernel of k; len(x) must be a multiple
// of QBlock8. It uses the memory of the vector again when it is large enough.
//
// Revisions:
//   - 2026-12-22 13:32: initial creation
//   - 2026-12-23 19:48: GELU and the Q8 blocks of c_proj in the parts of c_fc
//   - 2026-12-25 00:30: the EncodeBlocks kernel of a kernel set (NEON)
func (v *QVector) Set(k *Kernels, x []float32) {
	v.SetLen(len(x))
	v.SetPart(k, x, 0)
}

// SetLen makes v a vector of n values, a multiple of QBlock8; SetPart gives them their
// values. It uses the memory of the vector again when it is large enough.
//
// Revisions:
//   - 2026-12-23 19:48: initial creation
//   - 2026-12-24 01:41: the sums of the blocks of x for the Q1 integer kernel
func (v *QVector) SetLen(n int) {
	if n%QBlock8 != 0 || n < 0 {
		panic(fmt.Sprintf("a vector of %d values in blocks of %d", n, QBlock8))
	}

	nb := n / QBlock8
	v.q = slices.Grow(v.q[:0], n)[:n]
	v.scales = slices.Grow(v.scales[:0], nb)[:nb]
	v.sums = slices.Grow(v.sums[:0], nb)[:nb]
}

// SetPart encodes x as the values start..start+len(x)-1 of v with the EncodeBlocks kernel
// of k; start and len(x) must be multiples of QBlock8. Goroutines can set parts that do
// not overlap at the same time.
//
// No benchmark: one call of the kernel (BenchmarkEncodeBlocks).
//
// Revisions:
//   - 2026-12-23 19:48: initial creation
//   - 2026-12-24 01:41: the sums of the blocks of x for the Q1 integer kernel
//   - 2026-12-25 00:30: the EncodeBlocks kernel of a kernel set (NEON)
func (v *QVector) SetPart(k *Kernels, x []float32, start int) {
	end := start + len(x)
	if start%QBlock8 != 0 || len(x)%QBlock8 != 0 || start < 0 || end > len(v.q) {
		panic(fmt.Sprintf("values %d..%d of a vector of %d", start, end-1, len(v.q)))
	}

	k.EncodeBlocks(v.q[start:end], v.scales[start/QBlock8:end/QBlock8],
		v.sums[start/QBlock8:end/QBlock8], x)
}

// EncodeBlocksGo writes the Q8 blocks of x into q, scales and sums: EncodeQ8 and SumQ8 for
// each of the len(scales) blocks of QBlock8 values.
//
// Benchmark: BenchmarkEncodeBlocks.
//
// Revisions:
//   - 2026-12-25 00:30: initial creation (the loop of QVector.SetPart)
func EncodeBlocksGo(q []byte, scales []float32, sums []int32, x []float32) {
	for b := range scales {
		block := q[b*QBlock8 : (b+1)*QBlock8]
		scales[b] = EncodeQ8(x[b*QBlock8:(b+1)*QBlock8], block)
		sums[b] = SumQ8(block)
	}
}

// SumQ8 gives the sum of the QBlock8 int8 values of a Q8 block q. SWAR: each byte XOR 0x80
// is the value plus 128 (0..255), the 16-bit lanes of a uint64 add the bytes of 4 words
// (at most 2040 each), and a multiplication by LaneOnes adds the 4 lanes.
//
// Example:
//
//	q := make([]byte, QBlock8)
//	q[0], q[1] = 5, 0xfd // 5 and -3
//	s := SumQ8(q)        // 2
//
// Benchmark: BenchmarkSumQ8.
//
// Revisions:
//   - 2026-12-24 01:41: initial creation
func SumQ8(q []byte) int32 {
	var (
		le    = binary.LittleEndian
		lanes uint64
	)

	q = q[:QBlock8]

	for k := 0; k < QBlock8; k += Lanes8 {
		w := le.Uint64(q[k:]) ^ HighBits
		lanes += w&ByteLanes + w>>BitsPerByte&ByteLanes
	}

	return int32(lanes*LaneOnes>>LaneSumShift) - ByteBias*QBlock8
}

// Len gives the number of values.
//
// Revisions:
//   - 2026-12-22 13:32: initial creation
func (v *QVector) Len() int {
	return len(v.q)
}

// Part gives the values start..end-1 as a vector; start and end must be multiples of
// QBlock8. It shares the memory of v.
//
// Revisions:
//   - 2026-12-22 13:32: initial creation
//   - 2026-12-24 01:41: the sums of the blocks of x for the Q1 integer kernel
func (v *QVector) Part(start, end int) QVector {
	if start%QBlock8 != 0 || end%QBlock8 != 0 || start < 0 || end < start || end > len(v.q) {
		panic(fmt.Sprintf("values %d..%d of a vector of %d", start, end-1, len(v.q)))
	}

	return QVector{
		q:      v.q[start:end:end],
		scales: v.scales[start/QBlock8 : end/QBlock8 : end/QBlock8],
		sums:   v.sums[start/QBlock8 : end/QBlock8 : end/QBlock8],
	}
}

// IntDot tells if the kernel sets have integer dot products for the rows of this kind.
//
// Revisions:
//   - 2026-12-22 13:32: initial creation
//   - 2026-12-22 14:10: integer dot products for Q1_0, and an --int8 table
func (k QKind) IntDot() bool {
	return k == QKindQ8 || k == QKindQ4 || k == QKindQ1
}

// IntBytes gives the bytes of a row for one part of 32 values (QBlock8) of x: 32 for Q8,
// 16 for Q4, 4 for Q1.
//
// Revisions:
//   - 2026-12-22 14:10: initial creation
func (k QKind) IntBytes() int {
	block, bytes := k.QInfo()

	return bytes * QBlock8 / block
}

// Dot4IntArgs sets a to the arguments of an integer dot4 kernel for the rows r..r+3, the
// vector x and sums; it panics if the kind has no integer kernel, or if the rows or x do
// not fit.
//
// Revisions:
//   - 2026-12-22 13:32: initial creation
//   - 2026-12-23 17:46: integer dot4 writes the sums into the output
//   - 2026-12-23 22:08: packed Q4 rows for the integer dot products
//   - 2026-12-24 01:41: the sums of the blocks of x for the Q1 integer kernel
func (m *QMatrix) Dot4IntArgs(a *QDotArgs, r int, x QVector, sums *[TileRows]float32) {
	block, _ := m.kind.QInfo()
	nb, rb := m.cols/block, m.RowBytes()

	if !m.kind.IntDot() || r < 0 || r+TileRows > m.rows || len(x.q) != m.cols {
		panic(fmt.Sprintf("integer dot4 of %v rows %d..%d of %d, x %d of %d", m.kind, r,
			r+TileRows-1, m.rows, len(x.q), m.cols))
	}

	q, scales, packed := m.q, m.scales, m.pq != nil && r%TileRows == 0
	if packed {
		q, scales = m.pq, m.ps
	}

	*a = QDotArgs{
		q:        q[r*rb : (r+TileRows)*rb : len(q)],
		rowBytes: rb,
		scales:   scales[r*nb : (r+TileRows)*nb : len(scales)],
		x:        nil,
		sums:     sums,
		kind:     m.kind,
		xq:       x.q,
		xs:       x.scales,
		packed:   packed,
		xsums:    x.sums,
	}
}

// The packed Q4 layout (PackInt), as the Q4_0 repack of llama.cpp (block_q4_0x4): for each
// TileRows rows and each block, QPackBytes bytes; part k (QPackPart bytes: QDotBytes bytes
// of each row in turn) has the bytes QDotBytes*k.. of the 4 rows. Each byte is XOR
// QPackXor: then b << 4 and b & 0xf0 as int8 are the values -8..7 of the low and the high
// 4 bits times QPackScale. The 4 scales of the block are next to each other and divided by
// QPackScale. The packed Q8 layout is the same with Q8PackBytes bytes for each block (8
// parts), without XOR, and with the scales as in the matrix.
//
// Revisions:
//   - 2026-12-23 22:08: initial creation
//   - 2026-12-24 07:15: packed Q8 rows for the integer dot products
const (
	QDotBytes   = 4
	QPackPart   = TileRows * QDotBytes
	QPackBytes  = TileRows * QBlock4 / 2
	Q8PackBytes = TileRows * QBlock8
	QPackXor    = 0x88888888
	QPackScale  = 16
)

// PackInt makes the packed copy of a Q4 or Q8 matrix for the integer dot4 kernels
// (Dot4IntArgs). With it one SDOT by lane gives the 4 rows in the 4 lanes, and the 4
// scales are one vector: the kernel has no lane loads, no ADDP of the 4 rows, and for Q4
// no -8 for each value. The Q4 int sums are QPackScale times larger and the scales
// QPackScale times smaller, thus the sums are the same bit for bit. The last
// Rows() % TileRows rows have no packed copy. PackInt does nothing for Q1, or if the copy
// is there.
//
// Benchmark: BenchmarkPackInt.
//
// Revisions:
//   - 2026-12-23 22:08: initial creation
//   - 2026-12-24 07:15: packed Q8 rows for the integer dot products
func (m *QMatrix) PackInt() {
	if (m.kind != QKindQ4 && m.kind != QKindQ8) || m.pq != nil {
		return
	}

	var (
		block, bb = m.kind.QInfo()
		nb        = m.cols / block
		rb        = m.RowBytes()
		groups    = m.rows / TileRows
		le        = binary.LittleEndian
		xor, div  = uint32(QPackXor), float32(QPackScale)
	)

	if m.kind == QKindQ8 {
		xor, div = 0, 1
	}

	m.pq = make([]byte, groups*TileRows*rb)
	m.ps = make([]float32, groups*TileRows*nb)

	for g := range groups {
		for b := range nb {
			for r := range TileRows {
				var (
					row = g*TileRows + r
					out = m.pq[(g*nb+b)*TileRows*bb+r*QDotBytes:]
					src = m.q[row*rb+b*bb:]
				)

				m.ps[(g*nb+b)*TileRows+r] = m.scales[row*nb+b] / div

				for k := range bb / QDotBytes {
					v := le.Uint32(src[k*QDotBytes:]) ^ xor
					le.PutUint32(out[k*QPackPart:], v)
				}
			}
		}
	}
}

// UnpackInt frees the packed copy of PackInt.
//
// Revisions:
//   - 2026-12-23 22:08: initial creation
func (m *QMatrix) UnpackInt() {
	m.pq, m.ps = nil, nil
}

// NextRows moves a (Dot4IntArgs) from the rows r..r+3 to the rows r+4..r+7 of the same
// matrix, without the work of Dot4IntArgs; it panics if the matrix has no rows r+4..r+7.
//
// Revisions:
//   - 2026-12-23 17:46: initial creation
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
//
// Revisions:
//   - 2026-12-23 17:46: initial creation
//   - 2026-12-24 01:41: the sums of the blocks of x for the Q1 integer kernel
func (a *QDotArgs) SetIntX(x QVector, sums *[TileRows]float32) {
	if len(x.q) != len(a.xq) || len(x.scales) != len(a.xs) {
		panic(fmt.Sprintf("integer dot4 x %d, not %d", len(x.q), len(a.xq)))
	}

	a.xq, a.xs, a.xsums, a.sums = x.q, x.scales, x.sums, sums
}

// DotRowInt gives row r . x with the integer dot products, in pure Go: r in 0..Rows-1 and
// x a vector of Cols values (QVector.Set), else it panics.
//
// Benchmark: BenchmarkDotRow.
//
// Revisions:
//   - 2026-12-22 13:32: initial creation
//   - 2026-12-22 14:10: integer dot products for Q1_0, and an --int8 table
//   - 2026-12-28 16:00: the preconditions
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
//
// Revisions:
//   - 2026-12-22 13:32: initial creation
//   - 2026-12-22 14:10: integer dot products for Q1_0, and an --int8 table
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
//
// Revisions:
//   - 2026-12-22 13:32: initial creation
//   - 2026-12-22 14:10: integer dot products for Q1_0, and an --int8 table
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
//
// Revisions:
//   - 2026-12-22 13:32: initial creation
//   - 2026-12-22 14:10: integer dot products for Q1_0, and an --int8 table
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

// IntDotQ1 is IntDotPart for a part of a Q1 block (4 bytes, 32 values): value j is +x where
// bit j%8 of byte j/8 is 1, else -x. SWAR with 8 bytes of x in a uint64: the bits of a
// byte of q become byte masks, u = x XOR 0x80 is x + 128 (unsigned), and the 16-bit lanes
// add the bytes u of the bits that are 1 (P + 128 times their number) and all bytes u
// (C + 128 * 32). The sum is P - (C - P) = 2P - C.
//
// Benchmark: BenchmarkDot4Q.
//
// Revisions:
//   - 2026-12-22 14:10: initial creation
//   - 2026-12-25 12:30: SWAR (byte masks and the lane sums of SumQ8)
func IntDotQ1(q, xq []byte) int32 {
	var (
		le             = binary.LittleEndian
		set, all, ones uint64
	)

	q = q[:QBlock8/BitsPerByte]
	xq = xq[:QBlock8]

	for j, b := range q {
		var (
			u = le.Uint64(xq[j*Lanes8:]) ^ HighBits
			t = uint64(b) * ByteRep & BitSelect
			f = (t&Low7Bits + Low7Bits | t) & HighBits
			m = f | (f - f>>(BitsPerByte-1))
			v = u & m
		)

		set += v&ByteLanes + v>>BitsPerByte&ByteLanes
		all += u&ByteLanes + u>>BitsPerByte&ByteLanes
		ones += m & ByteRep
	}

	var (
		p = int32(set*LaneOnes>>LaneSumShift) - ByteBias*int32(ones*ByteRep>>ByteSumShift)
		c = int32(all*LaneOnes>>LaneSumShift) - ByteBias*QBlock8
	)

	return 2*p - c
}

// Dot4IntGo does the integer dot4 of a in pure Go for the kind of block (Q8, Q4 or Q1).
//
// Benchmark: BenchmarkDot4Q.
//
// Revisions:
//   - 2026-12-22 13:32: initial creation
//   - 2026-12-22 14:10: integer dot products for Q1_0, and an --int8 table
//   - 2027-01-01 21:59: Dot4IntBlocksGo
func Dot4IntGo(kind QKind, a *QDotArgs) {
	block, _ := kind.QInfo()

	Dot4IntBlocksGo(kind, block, a)
}

// Dot4IntBlocksGo is Dot4IntGo with a scale of the rows for each block values (a multiple
// of 32): the blocks of the matrices (Dot4IntGo), or the Q1 rows of the KV cache
// (Dot4RowsQ1Go).
//
// Benchmark: BenchmarkDot4Q, BenchmarkDotRowsQ (q1, go).
//
// Revisions:
//   - 2027-01-01 21:59: initial creation (from Dot4IntGo)
func Dot4IntBlocksGo(kind QKind, block int, a *QDotArgs) {
	var (
		n  = kind.IntBytes()
		nb = len(a.xq) / block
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
//
// Revisions:
//   - 2026-12-22 13:32: initial creation
func Dot4IntQ8Go(a *QDotArgs) {
	Dot4IntGo(QKindQ8, a)
}

// Dot4IntQ4Go is the integer Q4 dot4 kernel of the go set: for each block of x the lanes
// of x (Q4XLanes) one time, then the 4 rows. The sum of each row has the same order as
// Dot4IntGo.
//
// Benchmark: BenchmarkDot4Q.
//
// Revisions:
//   - 2026-12-22 13:32: initial creation
//   - 2026-12-25 12:30: SWAR, with the lanes of x for the 4 rows
func Dot4IntQ4Go(a *QDotArgs) {
	var (
		x    Q4XLanes
		sums [TileRows]float32
		n    = QBlock4 / NibblesPerByte
		nb   = len(a.xq) / QBlock4
	)

	for b, dx := range a.xs {
		x.Set(a.xq[b*QBlock4:])

		for k := range TileRows {
			s := x.Dot(a.q[k*a.rowBytes+b*n:])
			sums[k] += a.scales[k*nb+b] * dx * float32(s)
		}
	}

	*a.sums = sums
}

// Dot4IntQ4PackedGo is the integer Q4 dot4 kernel of the go set for the packed layout
// (PackInt): the same sums as Dot4IntQ4Go.
//
// Benchmark: BenchmarkDot4Q.
//
// Revisions:
//   - 2026-12-23 22:08: initial creation
//   - 2026-12-25 12:30: SWAR, with the lanes of x for the 4 rows (Q4XLanes)
func Dot4IntQ4PackedGo(a *QDotArgs) {
	var (
		x    Q4XLanes
		sums [TileRows]float32
		le   = binary.LittleEndian
	)

	for b, dx := range a.xs {
		q := a.q[b*QPackBytes : (b+1)*QPackBytes]

		x.Set(a.xq[b*QBlock4:])

		for r := range TileRows {
			// the 16 bytes of row r as in the matrix (without XOR), then IntDotQ4
			var row [QPackBytes / TileRows]byte

			for k := range len(row) / QDotBytes {
				w := le.Uint32(q[k*QPackPart+r*QDotBytes:]) ^ QPackXor
				le.PutUint32(row[k*QDotBytes:], w)
			}

			s := x.Dot(row[:]) * QPackScale
			sums[r] += a.scales[b*TileRows+r] * dx * float32(s)
		}
	}

	*a.sums = sums
}

// Dot4IntQ8PackedGo is the integer Q8 dot4 kernel of the go set for the packed layout
// (PackInt): the same sums as Dot4IntQ8Go.
//
// Benchmark: BenchmarkDot4Q.
//
// Revisions:
//   - 2026-12-24 07:15: initial creation
func Dot4IntQ8PackedGo(a *QDotArgs) {
	var (
		sums [TileRows]float32
		le   = binary.LittleEndian
	)

	for b, dx := range a.xs {
		var (
			q  = a.q[b*Q8PackBytes : (b+1)*Q8PackBytes]
			xq = a.xq[b*QBlock8 : (b+1)*QBlock8]
		)

		for r := range TileRows {
			// the 32 bytes of row r as in the matrix, then IntDotQ8
			var row [QBlock8]byte

			for k := range len(row) / QDotBytes {
				v := le.Uint32(q[k*QPackPart+r*QDotBytes:])
				le.PutUint32(row[k*QDotBytes:], v)
			}

			s := IntDotQ8(row[:], xq)
			sums[r] += a.scales[b*TileRows+r] * dx * float32(s)
		}
	}

	*a.sums = sums
}

// Dot4IntQ1Go is the integer Q1 dot4 kernel of the go set.
//
// Revisions:
//   - 2026-12-22 14:10: initial creation
func Dot4IntQ1Go(a *QDotArgs) {
	Dot4IntGo(QKindQ1, a)
}
