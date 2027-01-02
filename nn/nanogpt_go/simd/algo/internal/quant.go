package internal

// Quantized weight matrices: QMatrix keeps each row as blocks of small integers and one
// float32 scale for each block. The block contents are the blocks of ggml (Q8_0, Q4_0,
// Q1_0), with the float16 scale changed into a float32 in a separate slice:
//
//	Q8: 32 values, 32 int8 q;               value = d * q
//	Q4: 32 values, 16 bytes; value j has the low 4 bits of byte j, value j+16 the high 4
//	    bits;                               value = d * (q - 8)
//	Q1: 128 values, 16 bytes; value j is bit j%8 of byte j/8;
//	                                        value = d if the bit is 1, else -d
//
// The products keep the activations in float32: the kernels change the weights of a block
// into float32 and multiply them with x. Thus the result is the product with the decoded
// weights (only the order of the additions is different).

import (
	"encoding/binary"
	"errors"
	"fmt"
	"math"
	"math/bits"
	"strings"
)

// The kinds of quantized matrices.
//
// Revisions:
//   - 2026-12-19 10:31: initial creation
const (
	QKindQ8 QKind = iota + 1
	QKindQ4
	QKindQ1
)

// The number of values in one block of each kind.
//
// Revisions:
//   - 2026-12-19 10:31: initial creation
const (
	QBlock8 = 32
	QBlock4 = 32
	QBlock1 = 128
)

// Q4Zero is the value of a 4-bit q that stands for 0; Q4Max is the largest 4-bit q;
// Q4Half is the rounding of EncodeQ4 (as quantize_row_q4_0_ref of ggml).
//
// Revisions:
//   - 2026-12-19 10:31: initial creation
const (
	Q4Zero = 8
	Q4Max  = 15
	Q4Half = 8.5
)

// Q8Max is the largest size of an 8-bit q.
//
// Revisions:
//   - 2026-12-19 10:31: initial creation
const (
	Q8Max = 127
)

// BytesPerFloat is the size of a float32.
//
// Revisions:
//   - 2026-12-19 10:31: initial creation
const (
	BytesPerFloat = 4
)

// The SWAR constants: Lanes8 is the number of bytes in a uint64; LowNibbles has 0x0f in
// each byte, HighBits 0x80, Eights 0x08; SignShift is the place of the sign bit of a
// float32.
//
// Revisions:
//   - 2026-12-19 10:31: initial creation
//   - 2026-12-21 21:09: convert the weights of GGUF files faster
const (
	Lanes8     = 8
	LowNibbles = 0x0f0f0f0f0f0f0f0f
	HighBits   = 0x8080808080808080
	Eights     = 0x0808080808080808
	SignShift  = 31
	AbsMask    = 1<<SignShift - 1
)

// BitsPerByte is the number of values of Q1 in one byte, NibblesPerByte of Q4; NibbleBits
// is the shift of the high 4 bits; NibbleMask the mask of the low 4 bits.
//
// Revisions:
//   - 2026-12-19 10:31: initial creation
const (
	BitsPerByte    = 8
	NibblesPerByte = 2
	NibbleBits     = 4
	NibbleMask     = 0x0f
)

// ErrQuant is the error for a quantized matrix with sizes or data that do not fit.
//
// Revisions:
//   - 2026-12-19 10:31: initial creation
var (
	ErrQuant = errors.New("quantized matrix")
)

// QKind is the kind of a quantized matrix.
//
// Revisions:
//   - 2026-12-19 10:31: initial creation
type QKind int

// QMatrix is a matrix of rows x cols weights in blocks: q has the blocks of each row one
// after the other (RowBytes bytes for each row), scales one float32 for each block.
//
// Revisions:
//   - 2026-12-19 10:31: initial creation
//   - 2026-12-23 22:08: packed Q4 rows for the integer dot products
type QMatrix struct {
	kind   QKind
	rows   int
	cols   int
	q      []byte
	scales []float32
	pq     []byte
	ps     []float32
}

// QDotArgs are the arguments of a quantized dot4 kernel: 4 rows of q (rowBytes apart) and
// of scales (len(x)/block apart), the vector x and the 4 sums. The assembly code (quant_*.s,
// qdot.h) reads the fields by name (go_asm.h). The kind selects the kernel; packed selects
// the integer kernel of the packed layout (PackInt). The integer kernels (qvector.go) read x
// as Q8 blocks from xq, xs and xsums (QVector), and not from x. The caller owns the arguments
// and uses them again for each call: a call through a func field of Kernels makes its argument
// escape, so arguments made for each call are a heap object for each call.
//
// Revisions:
//   - 2026-12-19 10:31: initial creation
//   - 2026-12-22 13:32: 8-bit activations with integer dot products (--int8)
//   - 2026-12-23 22:08: packed Q4 rows for the integer dot products
//   - 2026-12-24 01:41: the sums of the blocks of x for the Q1 integer kernel
//   - 2027-01-02 12:50: the assembly reads the fields by name (go_asm.h)
type QDotArgs struct {
	q        []byte
	rowBytes int
	scales   []float32
	x        []float32
	sums     *[TileRows]float32
	kind     QKind
	xq       []byte
	xs       []float32
	packed   bool
	xsums    []int32
}

// QInfo gives the number of values in a block and the number of bytes of q for a block.
//
// Revisions:
//   - 2026-12-19 10:31: initial creation
func (k QKind) QInfo() (int, int) {
	switch k {
	case QKindQ8:
		return QBlock8, QBlock8
	case QKindQ4:
		return QBlock4, QBlock4 / NibblesPerByte
	case QKindQ1:
		return QBlock1, QBlock1 / BitsPerByte
	default:
		return 0, 0
	}
}

// String gives the name of the kind as ggml writes it.
//
// Revisions:
//   - 2026-12-19 10:31: initial creation
func (k QKind) String() string {
	switch k {
	case QKindQ8:
		return "Q8_0"
	case QKindQ4:
		return "Q4_0"
	case QKindQ1:
		return "Q1_0"
	default:
		return fmt.Sprintf("QKind(%d)", int(k))
	}
}

// QKinds gives the kinds of quantized matrices.
//
// Revisions:
//   - 2026-12-19 10:31: initial creation
func QKinds() []QKind {
	return []QKind{QKindQ8, QKindQ4, QKindQ1}
}

// ParseQKind gives the kind with this name ("q8_0", "Q4_0", "q1_0"; the case does not
// matter).
//
// No benchmark: a loop over the 3 kinds, not over data.
//
// Revisions:
//   - 2026-12-19 10:31: initial creation
//   - 2026-12-19 21:41: a benchmark for each function, convention check
func ParseQKind(name string) (QKind, error) {
	for _, k := range QKinds() {
		if strings.EqualFold(name, k.String()) {
			return k, nil
		}
	}

	return 0, fmt.Errorf("%w: no kind %q (q8_0, q4_0 or q1_0)", ErrQuant, name)
}

// NewQMatrix makes a quantized matrix with rows of cols values from its parts: q (the
// blocks of each row one after the other) and one scale for each block. cols must be a
// multiple of the block length; the number of rows is len(scales) / (cols / block).
//
// Revisions:
//   - 2026-12-19 10:31: initial creation
//   - 2026-12-23 22:08: packed Q4 rows for the integer dot products
func NewQMatrix(kind QKind, cols int, q []byte, scales []float32) (*QMatrix, error) {
	block, bytes := kind.QInfo()

	switch {
	case block == 0:
		return nil, fmt.Errorf("%w: kind %d", ErrQuant, kind)
	case cols <= 0 || cols%block != 0:
		return nil, fmt.Errorf("%w: rows of %d values for blocks of %d", ErrQuant, cols,
			block)
	case len(scales)%(cols/block) != 0 || len(q) != len(scales)*bytes:
		return nil, fmt.Errorf(
			"%w: %d bytes and %d scales for rows of %d values",
			ErrQuant,
			len(q),
			len(scales),
			cols,
		)
	}

	rows := len(scales) / (cols / block)

	return &QMatrix{
		kind:   kind,
		rows:   rows,
		cols:   cols,
		q:      q,
		scales: scales,
		pq:     nil,
		ps:     nil,
	}, nil
}

// Quantize encodes a matrix of rows x cols float32 values (one row after the other), as
// the reference code of ggml (quantize_row_q8_0_ref, _q4_0_ref, _q1_0_ref) but with a
// float32 scale.
//
// Revisions:
//   - 2026-12-19 10:31: initial creation
func Quantize(kind QKind, x []float32, rows, cols int) (*QMatrix, error) {
	block, bytes := kind.QInfo()
	if block == 0 || cols <= 0 || cols%block != 0 || len(x) != rows*cols {
		return nil, fmt.Errorf("%w: %d values as %d x %d of %v", ErrQuant, len(x), rows,
			cols, kind)
	}

	n := len(x) / block
	q, scales := make([]byte, n*bytes), make([]float32, n)
	encode := map[QKind]func(x []float32, q []byte) float32{
		QKindQ8: EncodeQ8,
		QKindQ4: EncodeQ4,
		QKindQ1: EncodeQ1,
	}[kind]

	for b := range n {
		scales[b] = encode(x[b*block:(b+1)*block], q[b*bytes:(b+1)*bytes])
	}

	return NewQMatrix(kind, cols, q, scales)
}

// EncodeQ8 writes the q of one Q8 block and gives its scale: d = max|x| / 127. The bits of
// |x| have the order of the values, and two maxima let the CPU do two values at a time. The
// rounding is the one of math.Round: k is 2*x/d without its fraction, and the result is
// (k + 1) / 2 for k >= 0, and k / 2 rounded down for k < 0.
//
// Benchmark: BenchmarkQuantize.
//
// Revisions:
//   - 2026-12-19 10:31: initial creation
//   - 2026-12-19 21:41: a benchmark for each function, convention check
//   - 2026-12-21 21:09: convert the weights of GGUF files faster
func EncodeQ8(x []float32, q []byte) float32 {
	var even, odd uint32

	for i := 0; i+1 < len(x); i += 2 {
		even = max(even, math.Float32bits(x[i])&AbsMask)
		odd = max(odd, math.Float32bits(x[i+1])&AbsMask)
	}

	var (
		d  = math.Float32frombits(max(even, odd)) / Q8Max
		id = float32(0)
	)

	if d != 0 {
		id = 1 / d
	}

	q = q[:len(x)]

	for j, v := range x {
		var (
			r = float32(v * id)
			k = int32(r + r)
		)

		q[j] = byte((k + 1 + k>>SignShift) >> 1) //nolint:gosec // the bits of an int8
	}

	return d
}

// EncodeQ4 writes the q of one Q4 block and gives its scale: d = -m / 8 for the value m
// with the largest size.
//
// Benchmark: BenchmarkQuantize.
//
// Revisions:
//   - 2026-12-19 10:31: initial creation
//   - 2026-12-19 21:41: a benchmark for each function, convention check
//   - 2027-01-01 23:36: int32 in place of int8: the same q where x * id + 8.5 is in 0..16 (all
//     blocks but those with an Inf or |m| < 2^-125); out of that range the same q as the
//     SIMD encoders (the int8 conversion of Go is not defined there)
func EncodeQ4(x []float32, q []byte) float32 {
	var amax, top float32

	for _, v := range x {
		if a := float32(math.Abs(float64(v))); a > amax {
			amax, top = a, v
		}
	}

	var (
		d  = top / -Q4Zero
		id = float32(0)
	)

	if d != 0 {
		id = 1 / d
	}

	half := len(q)

	for j := range half {
		var (
			lo = min(Q4Max, int32(float32(x[j]*id)+Q4Half))
			hi = min(Q4Max, int32(float32(x[j+half]*id)+Q4Half))
		)

		q[j] = byte(lo) | byte(hi)<<NibbleBits //nolint:gosec // 0..15
	}

	return d
}

// EncodeQ1 writes the sign bits of one Q1 block and gives its scale: d = mean |x|. It collects
// the bits of 64 values in one uint64.
//
// Benchmark: BenchmarkQuantize.
//
// Revisions:
//   - 2026-12-19 10:31: initial creation
//   - 2026-12-19 21:41: a benchmark for each function, convention check
//   - 2026-12-21 21:09: convert the weights of GGUF files faster
func EncodeQ1(x []float32, q []byte) float32 {
	var sum float32

	for i := 0; i+Lanes8 <= len(q); i += Lanes8 {
		w := uint64(0)

		for _, v := range x[i*BitsPerByte : (i+Lanes8)*BitsPerByte] {
			sum += math.Float32frombits(math.Float32bits(v) & AbsMask)
			w >>= 1

			if v >= 0 {
				w |= 1 << (bits.UintSize - 1)
			}
		}

		binary.LittleEndian.PutUint64(q[i:], w)
	}

	return sum / float32(len(x))
}

// Kind gives the kind of the matrix.
//
// Revisions:
//   - 2026-12-19 10:31: initial creation
func (m *QMatrix) Kind() QKind {
	return m.kind
}

// Rows gives the number of rows.
//
// Revisions:
//   - 2026-12-19 10:31: initial creation
func (m *QMatrix) Rows() int {
	return m.rows
}

// Cols gives the number of values in a row.
//
// Revisions:
//   - 2026-12-19 10:31: initial creation
func (m *QMatrix) Cols() int {
	return m.cols
}

// RowBytes gives the number of bytes of q for one row.
//
// Revisions:
//   - 2026-12-19 10:31: initial creation
func (m *QMatrix) RowBytes() int {
	block, bytes := m.kind.QInfo()

	return m.cols / block * bytes
}

// Bytes gives the memory of the matrix: q and the scales, and the packed copy (PackInt).
//
// Revisions:
//   - 2026-12-19 10:31: initial creation
//   - 2026-12-23 22:08: packed Q4 rows for the integer dot products
func (m *QMatrix) Bytes() int {
	return len(m.q) + len(m.pq) + BytesPerFloat*(len(m.scales)+len(m.ps))
}

// Parts gives q and the scales; the caller must not change them.
//
// Revisions:
//   - 2026-12-19 10:31: initial creation
func (m *QMatrix) Parts() ([]byte, []float32) {
	return m.q, m.scales
}

// SubRows gives the rows r0..r1-1 as a matrix; it shares the memory of m. It gives
// ErrQuant unless 0 <= r0 <= r1 <= Rows.
//
// Revisions:
//   - 2026-12-19 10:31: initial creation
//   - 2026-12-23 22:08: packed Q4 rows for the integer dot products
//   - 2026-12-28 16:00: ErrQuant, not a panic
func (m *QMatrix) SubRows(r0, r1 int) (*QMatrix, error) {
	block, bytes := m.kind.QInfo()
	nb := m.cols / block

	if r0 < 0 || r1 < r0 || r1 > m.rows {
		return nil, fmt.Errorf("%w: rows %d..%d of %d", ErrQuant, r0, r1-1, m.rows)
	}

	sub := &QMatrix{
		kind:   m.kind,
		rows:   r1 - r0,
		cols:   m.cols,
		q:      m.q[r0*nb*bytes : r1*nb*bytes : r1*nb*bytes],
		scales: m.scales[r0*nb : r1*nb : r1*nb],
		pq:     nil,
		ps:     nil,
	}

	// the packed copy has whole groups of TileRows rows
	if m.pq != nil && r0%TileRows == 0 {
		g1 := r1 / TileRows * TileRows
		sub.pq = m.pq[r0*nb*bytes : g1*nb*bytes : g1*nb*bytes]
		sub.ps = m.ps[r0*nb : g1*nb : g1*nb]
	}

	return sub, nil
}

// DecodeRow writes the values n0..n0+len(dst)-1 of row r into dst. n0 and len(dst) must be
// multiples of the block length.
//
// Revisions:
//   - 2026-12-19 10:31: initial creation
func (m *QMatrix) DecodeRow(dst []float32, r, n0 int) {
	block, bytes := m.kind.QInfo()
	first := (r*m.cols + n0) / block

	for b := range len(dst) / block {
		q := m.q[(first+b)*bytes : (first+b+1)*bytes]
		DecodeBlock(m.kind, dst[b*block:(b+1)*block], q, m.scales[first+b])
	}
}

// DecodeCheck panics if y and q do not hold len(scales) blocks of this kind; it tells if
// there is a block (for the decode kernels).
//
// Revisions:
//   - 2026-12-22 17:55: initial creation
func DecodeCheck(kind QKind, y []float32, q []byte, scales []float32) bool {
	block, bytes := kind.QInfo()
	if block == 0 || len(y) != len(scales)*block || len(q) != len(scales)*bytes {
		panic(fmt.Sprintf(
			"decode of %d %v blocks into %d values from %d bytes",
			len(scales), kind, len(y), len(q),
		))
	}

	return len(scales) > 0
}

// DecodeBlocksGo writes the values of the blocks of q, with one scale for each block, into
// y: the decode kernels of the go set.
//
// Benchmark: BenchmarkDecodeRow.
//
// Revisions:
//   - 2026-12-22 17:55: initial creation
func DecodeBlocksGo(kind QKind, y []float32, q []byte, scales []float32) {
	DecodeCheck(kind, y, q, scales)

	block, bytes := kind.QInfo()
	for b, d := range scales {
		DecodeBlock(kind, y[b*block:(b+1)*block], q[b*bytes:(b+1)*bytes], d)
	}
}

// DecodeQ8Go is the Q8 decode kernel of the go set.
//
// Revisions:
//   - 2026-12-22 17:55: initial creation
func DecodeQ8Go(y []float32, q []byte, scales []float32) {
	DecodeBlocksGo(QKindQ8, y, q, scales)
}

// DecodeQ4Go is the Q4 decode kernel of the go set.
//
// Revisions:
//   - 2026-12-22 17:55: initial creation
func DecodeQ4Go(y []float32, q []byte, scales []float32) {
	DecodeBlocksGo(QKindQ4, y, q, scales)
}

// DecodeQ1Go is the Q1 decode kernel of the go set.
//
// Revisions:
//   - 2026-12-22 17:55: initial creation
func DecodeQ1Go(y []float32, q []byte, scales []float32) {
	DecodeBlocksGo(QKindQ1, y, q, scales)
}

// DecodeBlock writes the values of one block with the bytes q and the scale d into y.
//
// Revisions:
//   - 2026-12-19 10:31: initial creation
func DecodeBlock(kind QKind, y []float32, q []byte, d float32) {
	switch kind {
	case QKindQ8:
		DecodeQ8(y, q, d)
	case QKindQ4:
		DecodeQ4(y, q, d)
	case QKindQ1:
		DecodeQ1(y, q, d)
	}
}

// DecodeQ8 decodes a Q8 block. A byte loop: the load with sign extension is one
// instruction, so SWAR was slower here (BenchmarkDecodeRow).
//
// Benchmark: BenchmarkDecodeRow.
//
// Revisions:
//   - 2026-12-19 10:31: initial creation
//   - 2026-12-19 21:41: a benchmark for each function, convention check
func DecodeQ8(y []float32, q []byte, d float32) {
	y = y[:len(q)]

	for j, v := range q {
		y[j] = d * float32(int8(v)) //nolint:gosec // the bits of an int8
	}
}

// Q4Signed changes 8 codes c (0..15, one in each byte) into the int8 values c - 8 (SWAR:
// after the OR each byte is at least 0x80, so the subtraction takes nothing from the next
// byte; the XOR sets the top bit again).
//
// Revisions:
//   - 2026-12-19 10:31: initial creation
func Q4Signed(c uint64) uint64 {
	return ((c | HighBits) - Eights) ^ HighBits
}

// DecodeQ4 decodes a Q4 block (SWAR: the low and the high 4 bits of 8 bytes at a time).
//
// Benchmark: BenchmarkDecodeRow.
//
// Revisions:
//   - 2026-12-19 10:31: initial creation
//   - 2026-12-19 21:41: a benchmark for each function, convention check
func DecodeQ4(y []float32, q []byte, d float32) {
	half := len(q)

	for i := 0; i+Lanes8 <= half; i += Lanes8 {
		var (
			w      = binary.LittleEndian.Uint64(q[i:])
			lo, hi = Q4Signed(w & LowNibbles), Q4Signed(w >> NibbleBits & LowNibbles)
			ol     = y[i : i+Lanes8 : i+Lanes8]
			oh     = y[half+i : half+i+Lanes8 : half+i+Lanes8]
		)

		for k := range ol {
			ol[k] = d * float32(int8(lo))
			oh[k] = d * float32(int8(hi))
			lo >>= BitsPerByte
			hi >>= BitsPerByte
		}
	}
}

// DecodeQ1 decodes a Q1 block (SWAR: 64 bits from one uint64): each value is d with the
// sign bit flipped where the bit is 0, without a branch.
//
// Benchmark: BenchmarkDecodeRow.
//
// Revisions:
//   - 2026-12-19 10:31: initial creation
//   - 2026-12-19 21:41: a benchmark for each function, convention check
func DecodeQ1(y []float32, q []byte, d float32) {
	db := math.Float32bits(d)

	for i := 0; i+Lanes8 <= len(q); i += Lanes8 {
		var (
			neg = ^binary.LittleEndian.Uint64(q[i:])
			o   = y[i*BitsPerByte : (i+Lanes8)*BitsPerByte : (i+Lanes8)*BitsPerByte]
		)

		for k := range o {
			o[k] = math.Float32frombits(db ^ uint32(neg&1)<<SignShift)
			neg >>= 1
		}
	}
}

// DotBlock gives the dot product of the values of one block (the bytes q, scale 1) with x.
//
// Revisions:
//   - 2026-12-19 10:31: initial creation
func DotBlock(kind QKind, q []byte, x []float32) float32 {
	switch kind {
	case QKindQ8:
		return DotQ8(q, x)
	case QKindQ4:
		return DotQ4(q, x)
	case QKindQ1:
		return DotQ1(q, x)
	default:
		return 0
	}
}

// DotQ8 is DotBlock for a Q8 block (a byte loop, as DecodeQ8).
//
// Benchmark: BenchmarkDot4Q, BenchmarkDotRow.
//
// Revisions:
//   - 2026-12-19 10:31: initial creation
//   - 2026-12-19 21:41: a benchmark for each function, convention check
func DotQ8(q []byte, x []float32) float32 {
	var s float32

	x = x[:len(q)]

	for j, v := range q {
		s += float32(int8(v)) * x[j] //nolint:gosec // the bits of an int8
	}

	return s
}

// DotQ4 is DotBlock for a Q4 block (SWAR as DecodeQ4).
//
// Benchmark: BenchmarkDot4Q, BenchmarkDotRow.
//
// Revisions:
//   - 2026-12-19 10:31: initial creation
//   - 2026-12-19 21:41: a benchmark for each function, convention check
func DotQ4(q []byte, x []float32) float32 {
	var (
		s    float32
		half = len(q)
	)

	for i := 0; i+Lanes8 <= half; i += Lanes8 {
		var (
			w      = binary.LittleEndian.Uint64(q[i:])
			lo, hi = Q4Signed(w & LowNibbles), Q4Signed(w >> NibbleBits & LowNibbles)
			vl     = x[i : i+Lanes8 : i+Lanes8]
			vh     = x[half+i : half+i+Lanes8 : half+i+Lanes8]
		)

		for k := range vl {
			s += float32(int8(lo))*vl[k] + float32(int8(hi))*vh[k]
			lo >>= BitsPerByte
			hi >>= BitsPerByte
		}
	}

	return s
}

// DotQ1 is DotBlock for a Q1 block: the sum of x with the sign bit flipped where the bit
// is 0 (SWAR as DecodeQ1, no branch and no multiplication).
//
// Benchmark: BenchmarkDot4Q, BenchmarkDotRow.
//
// Revisions:
//   - 2026-12-19 10:31: initial creation
//   - 2026-12-19 21:41: a benchmark for each function, convention check
func DotQ1(q []byte, x []float32) float32 {
	var s float32

	for i := 0; i+Lanes8 <= len(q); i += Lanes8 {
		var (
			neg = ^binary.LittleEndian.Uint64(q[i:])
			v   = x[i*BitsPerByte : (i+Lanes8)*BitsPerByte : (i+Lanes8)*BitsPerByte]
		)

		for k := range v {
			s += math.Float32frombits(
				math.Float32bits(v[k]) ^ uint32(neg&1)<<SignShift,
			)
			neg >>= 1
		}
	}

	return s
}

// DotRow gives row r . x in pure Go; len(x) is Cols().
//
// Revisions:
//   - 2026-12-19 10:31: initial creation
func (m *QMatrix) DotRow(r int, x []float32) float32 {
	var (
		block, bytes = m.kind.QInfo()
		nb           = m.cols / block
		sum          float32
	)

	for b := range nb {
		at := r*nb + b
		sum += m.scales[at] * DotBlock(
			m.kind,
			m.q[at*bytes:(at+1)*bytes],
			x[b*block:(b+1)*block],
		)
	}

	return sum
}

// Dot4QArgs sets a to the arguments of a dot4 kernel for the rows r..r+3, x and sums; it
// panics if the rows or x do not fit.
//
// Revisions:
//   - 2026-12-19 10:31: initial creation
//   - 2026-12-22 13:32: 8-bit activations with integer dot products (--int8)
//   - 2026-12-23 22:08: packed Q4 rows for the integer dot products
//   - 2026-12-24 01:41: the sums of the blocks of x for the Q1 integer kernel
func (m *QMatrix) Dot4QArgs(a *QDotArgs, r int, x []float32, sums *[TileRows]float32) {
	block, _ := m.kind.QInfo()
	nb, rb := m.cols/block, m.RowBytes()

	if r < 0 || r+TileRows > m.rows || len(x) != m.cols {
		panic(fmt.Sprintf("dot4 of rows %d..%d of %d, x %d of %d", r, r+TileRows-1, m.rows,
			len(x), m.cols))
	}

	*a = QDotArgs{
		q:        m.q[r*rb : (r+TileRows)*rb],
		rowBytes: rb,
		scales:   m.scales[r*nb : (r+TileRows)*nb],
		x:        x,
		sums:     sums,
		kind:     m.kind,
		xq:       nil,
		xs:       nil,
		packed:   false,
		xsums:    nil,
	}
}

// Dot4QGo does the quantized dot4 of a in pure Go for the kind of block (Q8, Q4 or Q1).
//
// Benchmark: BenchmarkDot4Q.
//
// Revisions:
//   - 2026-12-19 10:31: initial creation
//   - 2026-12-19 21:41: a benchmark for each function, convention check
func Dot4QGo(kind QKind, a *QDotArgs) {
	var (
		block, bytes = kind.QInfo()
		nb           = len(a.x) / block
	)

	for k := range TileRows {
		var sum float32

		for b := range nb {
			at := k*a.rowBytes + b*bytes
			sum += a.scales[k*nb+b] * DotBlock(
				kind,
				a.q[at:at+bytes],
				a.x[b*block:(b+1)*block],
			)
		}

		a.sums[k] = sum
	}
}

// Dot4Q8Go is the Q8 dot4 kernel of the go set.
//
// Revisions:
//   - 2026-12-19 10:31: initial creation
func Dot4Q8Go(a *QDotArgs) {
	Dot4QGo(QKindQ8, a)
}

// Dot4Q4Go is the Q4 dot4 kernel of the go set.
//
// Revisions:
//   - 2026-12-19 10:31: initial creation
func Dot4Q4Go(a *QDotArgs) {
	Dot4QGo(QKindQ4, a)
}

// Dot4Q1Go is the Q1 dot4 kernel of the go set.
//
// Revisions:
//   - 2026-12-19 10:31: initial creation
func Dot4Q1Go(a *QDotArgs) {
	Dot4QGo(QKindQ1, a)
}
