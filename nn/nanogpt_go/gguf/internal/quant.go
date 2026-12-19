package internal

// The conversion of the tensor types to float32 (dequantization) and back. The block
// layouts are the layouts of ggml (ggml-common.h); the order of the values in a block is the
// order of dequantize_row_* in ggml-quants.c.

import (
	"encoding/binary"
	"fmt"
	"math"
)

// The fields of a float16: the sign bit, the exponent bits, the bits of the fraction, the
// exponent bias, and the exponent of the largest value.
const (
	HalfSign     = 0x8000
	HalfFracBits = 10
	HalfFrac     = 0x3ff
	HalfExp      = 0x1f
	HalfBias     = 15
	HalfInf      = 0x7c00
	HalfNaN      = 0x7e00
)

// The fields of a float32.
const (
	FloatFracBits = 23
	FloatFrac     = 0x7fffff
	FloatExp      = 0xff
	FloatBias     = 127
	FloatOne      = 1 << FloatFracBits
)

// HalfSubnormal is the exponent of the smallest float16 step (2^-24).
const (
	HalfSubnormal = -24
)

// HalfShift is the number of fraction bits that a float32 has more than a float16.
const (
	HalfShift = FloatFracBits - HalfFracBits
)

// BF16Shift moves a bfloat16 into the upper 16 bits of a float32.
const (
	BF16Shift = 16
)

// The offsets of the small block types: Q4Offset for Q4_0, Q5Offset for Q5_0, Q3Offset for
// the high bit of Q3_K, Q6Offset for Q6_K.
const (
	Q4Offset = 8
	Q5Offset = 16
	Q3Offset = 4
	Q6Offset = 32
)

// The bit masks of the packed values.
const (
	Mask1 = 0x01
	Mask2 = 0x03
	Mask4 = 0x0f
	Mask6 = 0x3f
	High2 = 0x30
)

// Shift values of the packed values: Nibble for 4 bits, Bit5 for the fifth bit.
const (
	Nibble = 4
	Bit5   = 4
	Bits2  = 2
)

// HalfBlock is half of a small block: the low nibbles are the first half.
const (
	HalfBlock = BlockLen / 2
)

// BitsPerByte is the number of Q1_0 values in one byte.
const (
	BitsPerByte = 8
)

// Q8Max and Q4Steps are the largest value of Q8_0 and the number of steps of Q4_0.
const (
	Q8Max   = 127
	Q4Steps = -8
	Q4Top   = 15
	Q4Round = 8.5
)

// HalfBytes is the size of a float16; Nibbles is the number of 4-bit values in a byte;
// Crumbs is the number of 2-bit values in a byte.
const (
	HalfBytes = 2
	Nibbles   = 2
	Crumbs    = 4
)

// Q5HighBytes is the size of the fifth bits of a Q5 block; KHead is the size of d and dmin
// at the start of a Q4_K and a Q5_K block.
const (
	Q5HighBytes = 4
	KHead       = 2 * HalfBytes
)

// ScaleLow is the number of bytes with the low 4 bits of the scales of Q3_K.
const (
	ScaleLow = 8
)

// The K types: SubLen16 and SubLen32 are the sizes of their sub-blocks; ScaleBytes is the
// size of the packed 6-bit scales of Q3_K, Q4_K and Q5_K.
const (
	SubLen16   = 16
	SubLen32   = 32
	ScaleBytes = 12
	ScaleHalf  = 4
	Q6Group    = 128
	Q6Half     = Q6Group / 2
)

// HalfToFloat changes a float16 into a float32.
func HalfToFloat(h uint16) float32 {
	var (
		sign = uint32(h&HalfSign) << BF16Shift
		exp  = int(h>>HalfFracBits) & HalfExp
		frac = uint32(h & HalfFrac)
	)

	switch exp {
	case 0:
		v := float32(math.Ldexp(float64(frac), HalfSubnormal))
		if sign != 0 {
			v = -v
		}

		return v
	case HalfExp:
		return math.Float32frombits(sign | FloatExp<<FloatFracBits | frac<<HalfShift)
	default:
		e := uint32(exp - HalfBias + FloatBias)

		return math.Float32frombits(sign | e<<FloatFracBits | frac<<HalfShift)
	}
}

// FloatToHalf changes a float32 into the nearest float16 (ties to even), as the hardware
// conversion of ggml.
func FloatToHalf(f float32) uint16 {
	var (
		b    = math.Float32bits(f)
		sign = uint16(b>>BF16Shift) & HalfSign
		exp  = int(b>>FloatFracBits) & FloatExp
		frac = b & FloatFrac
	)

	if exp == FloatExp {
		if frac != 0 {
			return sign | HalfNaN
		}

		return sign | HalfInf
	}

	e := exp - FloatBias + HalfBias
	if e >= HalfExp {
		return sign | HalfInf
	}

	if e <= 0 {
		return sign | SubnormalHalf(frac|FloatOne, e)
	}

	top := uint32(e)<<HalfFracBits | frac>>HalfShift

	return sign | RoundHalf(top, frac, HalfShift)
}

// SubnormalHalf gives the float16 bits of a value with the float32 fraction frac (with the
// leading one) and the float16 exponent e <= 0: a subnormal float16, or zero.
func SubnormalHalf(frac uint32, e int) uint16 {
	shift := 1 - e + HalfShift
	if shift > FloatFracBits+1 {
		return 0
	}

	return RoundHalf(frac>>shift, frac, shift)
}

// RoundHalf rounds the cut value r up if the bits that the shift removed from frac are more
// than half a step, or exactly half a step and r is odd. A carry into the exponent is right.
func RoundHalf(r, frac uint32, shift int) uint16 {
	var (
		half = uint32(1) << (shift - 1)
		rest = frac & (half<<1 - 1)
	)

	if rest > half || (rest == half && r&1 == 1) {
		r++
	}

	return uint16(r) //nolint:gosec // at most HalfInf
}

// BF16ToFloat changes a bfloat16 into a float32.
func BF16ToFloat(h uint16) float32 {
	return math.Float32frombits(uint32(h) << BF16Shift)
}

// Dequantize changes the raw bytes of n values of type t into float32 values.
func Dequantize(t Type, raw []byte, n int) ([]float32, error) {
	size, err := RowBytes(t, n)
	if err != nil {
		return nil, err
	}

	if len(raw) != size {
		return nil, fmt.Errorf(
			"%w: %d bytes for %d values of %v",
			ErrFormat,
			len(raw),
			n,
			t,
		)
	}

	var (
		out   = make([]float32, n)
		info  = TypeInfos()[t]
		block = BlockDecoder(t)
	)

	for i := range n / info.blockLen {
		block(raw[i*info.blockBytes:(i+1)*info.blockBytes],
			out[i*info.blockLen:(i+1)*info.blockLen])
	}

	return out, nil
}

// BlockDecoder gives the function that decodes one block of type t.
func BlockDecoder(t Type) func(b []byte, y []float32) {
	return map[Type]func(b []byte, y []float32){
		TypeF32:  DecodeF32,
		TypeF16:  DecodeF16,
		TypeBF16: DecodeBF16,
		TypeQ4_0: DecodeQ4_0,
		TypeQ4_1: DecodeQ4_1,
		TypeQ5_0: DecodeQ5_0,
		TypeQ5_1: DecodeQ5_1,
		TypeQ8_0: DecodeQ8_0,
		TypeQ2_K: DecodeQ2K,
		TypeQ3_K: DecodeQ3K,
		TypeQ4_K: DecodeQ4K,
		TypeQ5_K: DecodeQ5K,
		TypeQ6_K: DecodeQ6K,
		TypeQ1_0: DecodeQ1_0,
	}[t]
}

// Half reads the float16 at b[at:].
func Half(b []byte, at int) float32 {
	return HalfToFloat(binary.LittleEndian.Uint16(b[at:]))
}

// DecodeF32 decodes one float32.
func DecodeF32(b []byte, y []float32) {
	y[0] = math.Float32frombits(binary.LittleEndian.Uint32(b))
}

// DecodeF16 decodes one float16.
func DecodeF16(b []byte, y []float32) {
	y[0] = Half(b, 0)
}

// DecodeBF16 decodes one bfloat16.
func DecodeBF16(b []byte, y []float32) {
	y[0] = BF16ToFloat(binary.LittleEndian.Uint16(b))
}

// DecodeQ4_0 decodes a block of Q4_0: float16 d, 16 bytes of 4-bit values q; y = (q-8)*d.
//
// Benchmark: BenchmarkBlocks.
func DecodeQ4_0(b []byte, y []float32) {
	d, qs := Half(b, 0), b[HalfBytes:]

	for j := range HalfBlock {
		y[j] = float32(int(qs[j]&Mask4)-Q4Offset) * d
		y[j+HalfBlock] = float32(int(qs[j]>>Nibble)-Q4Offset) * d
	}
}

// DecodeQ4_1 decodes a block of Q4_1: float16 d and m, 16 bytes of q; y = q*d + m.
//
// Benchmark: BenchmarkBlocks.
func DecodeQ4_1(b []byte, y []float32) {
	d, m, qs := Half(b, 0), Half(b, HalfBytes), b[2*HalfBytes:]

	for j := range HalfBlock {
		y[j] = float32(qs[j]&Mask4)*d + m
		y[j+HalfBlock] = float32(qs[j]>>Nibble)*d + m
	}
}

// DecodeQ5_0 decodes a block of Q5_0: float16 d, 32 fifth bits, 16 bytes of the low 4 bits;
// y = (q-16)*d.
//
// Benchmark: BenchmarkBlocks.
func DecodeQ5_0(b []byte, y []float32) {
	d, qh, qs := Half(
		b,
		0,
	), binary.LittleEndian.Uint32(
		b[HalfBytes:],
	), b[HalfBytes+Q5HighBytes:]

	for j := range HalfBlock {
		lo, hi := Q5Values(qs[j], qh, j)
		y[j] = float32(lo-Q5Offset) * d
		y[j+HalfBlock] = float32(hi-Q5Offset) * d
	}
}

// DecodeQ5_1 decodes a block of Q5_1: float16 d and m, 32 fifth bits, 16 bytes; y = q*d + m.
//
// Benchmark: BenchmarkBlocks.
func DecodeQ5_1(b []byte, y []float32) {
	d, m := Half(b, 0), Half(b, HalfBytes)
	qh, qs := binary.LittleEndian.Uint32(b[2*HalfBytes:]), b[2*HalfBytes+Q5HighBytes:]

	for j := range HalfBlock {
		lo, hi := Q5Values(qs[j], qh, j)
		y[j] = float32(lo)*d + m
		y[j+HalfBlock] = float32(hi)*d + m
	}
}

// Q5Values gives the 5-bit values j and j+16 of a Q5 block from their low bits q and the
// fifth bits qh.
func Q5Values(q byte, qh uint32, j int) (int, int) {
	var (
		lo = int(q&Mask4) | int(qh>>j&Mask1)<<Bit5
		hi = int(q>>Nibble) | int(qh>>(j+HalfBlock)&Mask1)<<Bit5
	)

	return lo, hi
}

// DecodeQ8_0 decodes a block of Q8_0: float16 d, 32 int8 values q; y = q*d.
//
// Benchmark: BenchmarkBlocks.
func DecodeQ8_0(b []byte, y []float32) {
	d, qs := Half(b, 0), b[HalfBytes:]

	for j := range BlockLen {
		y[j] = float32(int8(qs[j])) * d //nolint:gosec // the bits of an int8
	}
}

// DecodeQ1_0 decodes a block of Q1_0: float16 d, 128 bits; y = d where the bit is 1, else
// -d (value j is bit j%8 of byte j/8).
//
// Benchmark: BenchmarkBlocks.
func DecodeQ1_0(b []byte, y []float32) {
	d, qs := Half(b, 0), b[HalfBytes:]

	for j := range Q1Len {
		y[j] = -d
		if qs[j/BitsPerByte]>>(j%BitsPerByte)&1 != 0 {
			y[j] = d
		}
	}
}

// DecodeQ2K decodes a block of Q2_K: 16 scale bytes (4-bit scale, 4-bit min), 64 bytes of
// 2-bit values, float16 d and dmin.
//
// Benchmark: BenchmarkBlocks.
func DecodeQ2K(b []byte, y []float32) {
	scales, qs := b[:SubLen16], b[SubLen16:SubLen16+SuperLen/Crumbs]
	d, dmin := Half(b, SubLen16+SuperLen/Crumbs), Half(b, SubLen16+SuperLen/Crumbs+HalfBytes)

	for k := range SuperLen {
		h, s, l := k/Q6Group, k/SubLen32%Crumbs, k%SubLen32

		var (
			q  = qs[h*SubLen32+l] >> (Bits2 * s) & Mask2
			sc = scales[k/SubLen16]
		)

		y[k] = d*float32(sc&Mask4)*float32(q) - dmin*float32(sc>>Nibble)
	}
}

// DecodeQ3K decodes a block of Q3_K: 32 bytes of high bits, 64 bytes of 2-bit values, 12
// bytes of 6-bit scales, float16 d. A value is q - 4, or q if its high bit is set.
//
// Benchmark: BenchmarkBlocks.
func DecodeQ3K(b []byte, y []float32) {
	hmask, qs := b[:SubLen32], b[SubLen32:SubLen32+SuperLen/Crumbs]

	var (
		scales = b[SubLen32+SuperLen/Crumbs : SubLen32+SuperLen/Crumbs+ScaleBytes]
		d      = Half(b, SubLen32+SuperLen/Crumbs+ScaleBytes)
	)

	for k := range SuperLen {
		h, s, l := k/Q6Group, k/SubLen32%Crumbs, k%SubLen32
		q := int(qs[h*SubLen32+l] >> (Bits2 * s) & Mask2)

		if hmask[l]>>(k/SubLen32)&Mask1 == 0 {
			q -= Q3Offset
		}

		y[k] = d * float32(Q3Scale(scales, k/SubLen16)) * float32(q)
	}
}

// Q3Scale gives the 6-bit scale i of Q3_K, minus 32: the low 4 bits are in the first 8
// bytes, the high 2 bits in the last 4 bytes.
func Q3Scale(scales []byte, i int) int {
	var (
		lo = scales[i%ScaleLow] >> (Nibble * (i / ScaleLow)) & Mask4
		hi = scales[ScaleLow+i%ScaleHalf] >> (Bits2 * (i / ScaleHalf)) & Mask2
	)

	return int(lo|hi<<Nibble) - Q6Offset
}

// ScaleMin gives the 6-bit scale and min of sub-block j of Q4_K and Q5_K (get_scale_min_k4).
func ScaleMin(scales []byte, j int) (float32, float32) {
	if j < ScaleHalf {
		return float32(scales[j] & Mask6), float32(scales[j+ScaleHalf] & Mask6)
	}

	var (
		sc = scales[j+ScaleHalf]&Mask4 | scales[j-ScaleHalf]>>2&High2
		m  = scales[j+ScaleHalf]>>Nibble | scales[j]>>2&High2
	)

	return float32(sc), float32(m)
}

// DecodeQ4K decodes a block of Q4_K: float16 d and dmin, 12 bytes of scales, 128 bytes of
// 4-bit values. Sub-block j (32 values) is d*scale*q - dmin*min.
//
// Benchmark: BenchmarkBlocks.
func DecodeQ4K(b []byte, y []float32) {
	d, dmin := Half(b, 0), Half(b, HalfBytes)
	scales, qs := b[KHead:KHead+ScaleBytes], b[KHead+ScaleBytes:]

	for k := range SuperLen {
		j, l := k/SubLen32, k%SubLen32
		q := qs[j/Nibbles*SubLen32+l] >> (Nibble * (j % Nibbles)) & Mask4
		sc, m := ScaleMin(scales, j)
		y[k] = d*sc*float32(q) - dmin*m
	}
}

// DecodeQ5K decodes a block of Q5_K: as Q4_K, with 32 bytes of fifth bits before the
// 4-bit values.
//
// Benchmark: BenchmarkBlocks.
func DecodeQ5K(b []byte, y []float32) {
	d, dmin := Half(b, 0), Half(b, HalfBytes)
	scales, qh := b[KHead:KHead+ScaleBytes], b[KHead+ScaleBytes:KHead+ScaleBytes+SubLen32]
	qs := b[KHead+ScaleBytes+SubLen32:]

	for k := range SuperLen {
		j, l := k/SubLen32, k%SubLen32
		q := qs[j/Nibbles*SubLen32+l]>>(Nibble*(j%Nibbles))&Mask4 | (qh[l]>>j&Mask1)<<Bit5
		sc, m := ScaleMin(scales, j)
		y[k] = d*sc*float32(q) - dmin*m
	}
}

// DecodeQ6K decodes a block of Q6_K: 128 bytes of the low 4 bits, 64 bytes of the high 2
// bits, 16 int8 scales, float16 d. y = d*scale*(q-32).
//
// Benchmark: BenchmarkBlocks.
func DecodeQ6K(b []byte, y []float32) {
	var (
		at     = SuperLen/Nibbles + SuperLen/Crumbs // the start of the scales
		ql     = b[:SuperLen/Nibbles]
		qh     = b[SuperLen/Nibbles : at]
		scales = b[at : at+SubLen16]
		d      = Half(b, at+SubLen16)
	)

	for k := range SuperLen {
		h, r := k/Q6Group, k%Q6Group

		var (
			lo = ql[h*Q6Half+r%Q6Half] >> (Nibble * (r / Q6Half)) & Mask4
			hi = qh[h*SubLen32+r%SubLen32] >> (Bits2 * (r / SubLen32)) & Mask2
			sc = float32(int8(scales[k/SubLen16])) //nolint:gosec // int8 bits
		)

		y[k] = d * sc * float32(int(lo|hi<<Nibble)-Q6Offset)
	}
}

// Quantize changes float32 values into the raw bytes of type t: TypeF32, TypeF16, TypeQ8_0,
// TypeQ4_0 or TypeQ1_0, as the reference code of ggml (quantize_row_*_ref).
func Quantize(t Type, x []float32) ([]byte, error) {
	size, err := RowBytes(t, len(x))
	if err != nil {
		return nil, err
	}

	encode := map[Type]func(x []float32, b []byte){
		TypeF32:  EncodeF32,
		TypeF16:  EncodeF16,
		TypeQ8_0: EncodeQ8_0,
		TypeQ4_0: EncodeQ4_0,
		TypeQ1_0: EncodeQ1_0,
	}[t]

	if encode == nil {
		return nil, fmt.Errorf("%w: cannot write %v", ErrType, t)
	}

	var (
		info = TypeInfos()[t]
		out  = make([]byte, size)
	)

	for i := range len(x) / info.blockLen {
		encode(x[i*info.blockLen:(i+1)*info.blockLen],
			out[i*info.blockBytes:(i+1)*info.blockBytes])
	}

	return out, nil
}

// EncodeF32 writes one float32.
func EncodeF32(x []float32, b []byte) {
	binary.LittleEndian.PutUint32(b, math.Float32bits(x[0]))
}

// EncodeF16 writes one float16.
func EncodeF16(x []float32, b []byte) {
	binary.LittleEndian.PutUint16(b, FloatToHalf(x[0]))
}

// EncodeQ8_0 writes a block of Q8_0: d = max|x| / 127, q = round(x / d).
//
// Benchmark: BenchmarkBlocks.
func EncodeQ8_0(x []float32, b []byte) {
	var amax float32

	for _, v := range x {
		amax = max(amax, float32(math.Abs(float64(v))))
	}

	var (
		d  = amax / Q8Max
		id = float32(0)
	)

	if d != 0 {
		id = 1 / d
	}

	binary.LittleEndian.PutUint16(b, FloatToHalf(d))

	for j, v := range x {
		q := int8(math.Round(float64(v * id)))
		b[HalfBytes+j] = byte(q) //nolint:gosec // the bits of an int8
	}
}

// EncodeQ4_0 writes a block of Q4_0: d = -m / 8 for the value m with the largest size,
// q = min(15, int(x/d + 8.5)).
//
// Benchmark: BenchmarkBlocks.
func EncodeQ4_0(x []float32, b []byte) {
	var amax, top float32

	for _, v := range x {
		if a := float32(math.Abs(float64(v))); a > amax {
			amax, top = a, v
		}
	}

	var (
		d  = top / Q4Steps
		id = float32(0)
	)

	if d != 0 {
		id = 1 / d
	}

	binary.LittleEndian.PutUint16(b, FloatToHalf(d))

	for j := range HalfBlock {
		var (
			lo = min(Q4Top, int8(float32(x[j]*id)+Q4Round))
			hi = min(Q4Top, int8(float32(x[j+HalfBlock]*id)+Q4Round))
		)

		b[HalfBytes+j] = byte(lo) | byte(hi)<<Nibble //nolint:gosec // 0..15
	}
}

// EncodeQ1_0 writes a block of Q1_0: d = the mean of |x| (summed in order, as ggml), and
// bit j = 1 if x[j] >= 0.
//
// Benchmark: BenchmarkBlocks.
func EncodeQ1_0(x []float32, b []byte) {
	var sum float32

	for _, v := range x {
		sum += float32(math.Abs(float64(v)))
	}

	binary.LittleEndian.PutUint16(b, FloatToHalf(sum/Q1Len))
	clear(b[HalfBytes:])

	for j, v := range x {
		if v >= 0 {
			b[HalfBytes+j/BitsPerByte] |= 1 << (j % BitsPerByte)
		}
	}
}
