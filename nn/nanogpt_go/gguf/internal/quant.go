package internal

// The conversion of the tensor types to float32 (dequantization) and back. The block
// layouts are the layouts of ggml (ggml-common.h); the order of the values in a block is the
// order of dequantize_row_* in ggml-quants.c.

import (
	"encoding/binary"
	"fmt"
	"math"

	"github.com/thebagchi/jexp/nn/nanogpt_go/simd/algo"
)

// The fields of a float16: the sign bit, the exponent bits, the bits of the fraction, the
// exponent bias, and the exponent of the largest value.
//
// Revisions:
//   - 2026-12-19 00:19: initial creation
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
//
// Revisions:
//   - 2026-12-19 00:19: initial creation
const (
	FloatFracBits = 23
	FloatFrac     = 0x7fffff
	FloatExp      = 0xff
	FloatBias     = 127
	FloatOne      = 1 << FloatFracBits
)

// HalfSubnormal is the exponent of the smallest float16 step (2^-24).
//
// Revisions:
//   - 2026-12-19 00:19: initial creation
const (
	HalfSubnormal = -24
)

// HalfShift is the number of fraction bits that a float32 has more than a float16.
//
// Revisions:
//   - 2026-12-19 00:19: initial creation
const (
	HalfShift = FloatFracBits - HalfFracBits
)

// BF16Shift moves a bfloat16 into the upper 16 bits of a float32.
//
// Revisions:
//   - 2026-12-19 00:19: initial creation
const (
	BF16Shift = 16
)

// HalfMin and HalfMax are the bits of the smallest and of the largest float16 that is a normal
// number, HalfAbs all bits but the sign; NormalMin and NormalEnd are the bits of the float32
// values 2^-14 and 65536: between them, a float32 is a normal number as float16.
//
// Revisions:
//   - 2026-12-21 21:09: initial creation
const (
	HalfMin    = 1 << HalfFracBits
	HalfMax    = 0x7bff
	HalfAbs    = 0x7fff
	HalfRebase = FloatBias - HalfBias
	NormalMin  = (HalfRebase + 1) << FloatFracBits
	NormalEnd  = (HalfRebase + HalfExp) << FloatFracBits
	FloatAbs   = 0x7fffffff
	HalfRound  = 1<<(HalfShift-1) - 1
)

// The offsets of the small block types: Q4Offset for Q4_0, Q5Offset for Q5_0.
//
// Revisions:
//   - 2026-12-19 00:19: initial creation
//   - 2026-12-21 21:09: convert the weights of GGUF files faster
const (
	Q4Offset = 8
	Q5Offset = 16
)

// The offsets of the K types, in each byte of a word: Q3Offset for Q3_K, Q6Offset for Q6_K.
//
// Revisions:
//   - 2026-12-21 21:09: initial creation
const (
	Q3Offset = 4 * Low1
	Q6Offset = 32 * Low1
)

// The bit masks of the packed values.
//
// Revisions:
//   - 2026-12-19 00:19: initial creation
const (
	Mask1 = 0x01
	Mask2 = 0x03
	Mask4 = 0x0f
	Mask6 = 0x3f
	High2 = 0x30
)

// The masks for a word of WordLen bytes: the lowest bit, the lowest 2 bits, the lowest 4 bits
// and the top bit of each byte.
//
// Revisions:
//   - 2026-12-21 21:09: initial creation
const (
	WordLen = 8
	Low1    = 0x0101010101010101
	Low2    = 0x0303030303030303
	Low4    = 0x0f0f0f0f0f0f0f0f
	TopBit  = 0x8080808080808080
)

// Shift values of the packed values: Nibble for 4 bits, Bit5 for the fifth bit.
//
// Revisions:
//   - 2026-12-19 00:19: initial creation
const (
	Nibble = 4
	Bit5   = 4
	Bits2  = 2
)

// HalfBlock is half of a small block: the low nibbles are the first half.
//
// Revisions:
//   - 2026-12-19 00:19: initial creation
const (
	HalfBlock = BlockLen / 2
)

// BitsPerByte is the number of bits in one byte.
//
// Revisions:
//   - 2026-12-19 10:31: initial creation
//   - 2026-12-21 21:09: convert the weights of GGUF files faster
const (
	BitsPerByte = 8
)

// FloatBytes is the size of a float32; HalfBytes is the size of a float16; Nibbles is the
// number of 4-bit values in a byte; Crumbs is the number of 2-bit values in a byte.
//
// Revisions:
//   - 2026-12-19 00:19: initial creation
//   - 2026-12-21 21:09: convert the weights of GGUF files faster
const (
	FloatBytes = 4
	HalfBytes  = 2
	Nibbles    = 2
	Crumbs     = 4
)

// Q5HighBytes is the size of the fifth bits of a Q5 block; KHead is the size of d and dmin
// at the start of a Q4_K and a Q5_K block.
//
// Revisions:
//   - 2026-12-19 00:19: initial creation
const (
	Q5HighBytes = 4
	KHead       = 2 * HalfBytes
)

// ScaleLow is the number of bytes with the low 4 bits of the scales of Q3_K.
// Q3ScaleZero is the scale that stands for 0.
//
// Revisions:
//   - 2026-12-19 00:19: initial creation
//   - 2026-12-21 21:09: convert the weights of GGUF files faster
const (
	ScaleLow    = 8
	Q3ScaleZero = 32
)

// The K types: SubLen16 and SubLen32 are the sizes of their sub-blocks; ScaleBytes is the
// size of the packed 6-bit scales of Q3_K, Q4_K and Q5_K.
//
// Revisions:
//   - 2026-12-19 00:19: initial creation
const (
	SubLen16   = 16
	SubLen32   = 32
	ScaleBytes = 12
	ScaleHalf  = 4
	Q6Group    = 128
	Q6Half     = Q6Group / 2
)

// HalfToFloat changes a float16 into a float32.
//
// Revisions:
//   - 2026-12-19 00:19: initial creation
//   - 2026-12-19 10:31: quantized matrices, Q1_0, SWAR decoders, var blocks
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
//
// Revisions:
//   - 2026-12-19 00:19: initial creation
//   - 2026-12-19 10:31: quantized matrices, Q1_0, SWAR decoders, var blocks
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
//
// Revisions:
//   - 2026-12-19 00:19: initial creation
func SubnormalHalf(frac uint32, e int) uint16 {
	shift := 1 - e + HalfShift
	if shift > FloatFracBits+1 {
		return 0
	}

	return RoundHalf(frac>>shift, frac, shift)
}

// RoundHalf rounds the cut value r up if the bits that the shift removed from frac are more
// than half a step, or exactly half a step and r is odd. A carry into the exponent is right.
//
// Revisions:
//   - 2026-12-19 00:19: initial creation
//   - 2026-12-19 10:31: quantized matrices, Q1_0, SWAR decoders, var blocks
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
//
// Revisions:
//   - 2026-12-19 00:19: initial creation
func BF16ToFloat(h uint16) float32 {
	return math.Float32frombits(uint32(h) << BF16Shift)
}

// Dequantize changes the raw bytes of n values of type t into float32 values.
//
// Revisions:
//   - 2026-12-19 00:19: initial creation
//   - 2026-12-19 10:31: quantized matrices, Q1_0, SWAR decoders, var blocks
//   - 2026-12-21 21:09: convert the weights of GGUF files faster
//   - 2026-12-21 21:09: read and write GGUF files with several cores
func Dequantize(t Type, raw []byte, n int) ([]float32, error) {
	out := make([]float32, n)

	return out, DecodeInto(t, raw, out)
}

// DecodeInto changes the raw bytes of len(out) values of type t into float32 values. The
// decoder of a type without blocks (blocks of one value) decodes all values in one call.
//
// Benchmark: BenchmarkBlocks.
//
// Revisions:
//   - 2026-12-21 21:09: initial creation
//   - 2026-12-21 21:09: read and write GGUF files with several cores
func DecodeInto(t Type, raw []byte, out []float32) error {
	size, err := RowBytes(t, len(out))
	if err != nil {
		return err
	}

	if len(raw) != size {
		return fmt.Errorf(
			"%w: %d bytes for %d values of %v",
			ErrFormat,
			len(raw),
			len(out),
			t,
		)
	}

	var (
		info  = TypeInfos()[t]
		block = BlockDecoder(t)
	)

	if info.blockLen == 1 {
		block(raw, out)

		return nil
	}

	for i := range len(out) / info.blockLen {
		block(raw[i*info.blockBytes:(i+1)*info.blockBytes],
			out[i*info.blockLen:(i+1)*info.blockLen])
	}

	return nil
}

// BlockDecoder gives the function that decodes one block of type t, or all values of a type
// without blocks.
//
// Revisions:
//   - 2026-12-19 00:19: initial creation
//   - 2026-12-19 10:31: quantized matrices, Q1_0, SWAR decoders, var blocks
//   - 2026-12-21 21:09: convert the weights of GGUF files faster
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
//
// Revisions:
//   - 2026-12-19 00:19: initial creation
func Half(b []byte, at int) float32 {
	return HalfToFloat(binary.LittleEndian.Uint16(b[at:]))
}

// Word reads the WordLen bytes at b[at:].
//
// Revisions:
//   - 2026-12-21 21:09: initial creation
func Word(b []byte, at int) uint64 {
	return binary.LittleEndian.Uint64(b[at:])
}

// Spread writes the WordLen values d*q - m, where the int8 values q are the bytes of w. The
// conversions make the compiler round each product, thus all CPUs give the same bits.
//
// Benchmark: BenchmarkBlocks.
//
// Revisions:
//   - 2026-12-21 21:09: initial creation
func Spread(y []float32, w uint64, d, m float32) {
	for i := range (*[WordLen]float32)(y) {
		y[i] = float32(d*float32(int8(w))) - m
		w >>= BitsPerByte
	}
}

// Signed gives the int8 values q - offset for the bytes q of w; offset has the same value in
// each byte. With the top bit set, no byte takes from the next one.
//
// Revisions:
//   - 2026-12-21 21:09: initial creation
func Signed(w, offset uint64) uint64 {
	return (w | TopBit) - offset ^ TopBit
}

// DecodeF32 decodes float32 values with the kernel DecodeFloat32 of the best kernel set: a
// copy of the bits, NaN payloads too.
//
// Benchmark: BenchmarkBlocks.
//
// Revisions:
//   - 2026-12-19 00:19: initial creation
//   - 2026-12-21 21:09: convert the weights of GGUF files faster
//   - 2026-12-31 08:38: the kernel DecodeFloat32
func DecodeF32(b []byte, y []float32) {
	algo.AllKernels()[0].DecodeFloat32(y, b)
}

// DecodeF16 decodes float16 values. A normal number needs only a new exponent.
//
// Benchmark: BenchmarkBlocks.
//
// Revisions:
//   - 2026-12-19 00:19: initial creation
//   - 2026-12-21 21:09: convert the weights of GGUF files faster
func DecodeF16(b []byte, y []float32) {
	for i := range y {
		h := binary.LittleEndian.Uint16(b[i*HalfBytes:])

		if abs := h & HalfAbs; abs < HalfMin || abs > HalfMax {
			y[i] = HalfToFloat(h)

			continue
		}

		y[i] = math.Float32frombits(uint32(h&HalfSign)<<BF16Shift |
			(uint32(h&HalfAbs)<<HalfShift + HalfRebase<<FloatFracBits))
	}
}

// DecodeBF16 decodes bfloat16 values with the kernel DecodeBF16 of the best kernel set: the
// bits of BF16ToFloat, NaN payloads too.
//
// Benchmark: BenchmarkBlocks.
//
// Revisions:
//   - 2026-12-19 00:19: initial creation
//   - 2026-12-21 21:09: convert the weights of GGUF files faster
//   - 2026-12-31 08:52: the kernel DecodeBF16
func DecodeBF16(b []byte, y []float32) {
	algo.AllKernels()[0].DecodeBF16(y, b)
}

// DecodeQ4_0 decodes a block of Q4_0: float16 d, 16 bytes of 4-bit values q; y = (q-8)*d.
//
// Benchmark: BenchmarkBlocks.
//
// Revisions:
//   - 2026-12-19 00:19: initial creation
//   - 2026-12-19 21:41: a benchmark for each function, convention check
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
//
// Revisions:
//   - 2026-12-19 00:19: initial creation
//   - 2026-12-19 21:41: a benchmark for each function, convention check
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
//
// Revisions:
//   - 2026-12-19 00:19: initial creation
//   - 2026-12-19 21:41: a benchmark for each function, convention check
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
//
// Revisions:
//   - 2026-12-19 00:19: initial creation
//   - 2026-12-19 21:41: a benchmark for each function, convention check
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
//
// Revisions:
//   - 2026-12-19 00:19: initial creation
//   - 2026-12-19 10:31: quantized matrices, Q1_0, SWAR decoders, var blocks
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
//
// Revisions:
//   - 2026-12-19 00:19: initial creation
//   - 2026-12-19 21:41: a benchmark for each function, convention check
func DecodeQ8_0(b []byte, y []float32) {
	d, qs := Half(b, 0), b[HalfBytes:]

	for j := range BlockLen {
		y[j] = float32(int8(qs[j])) * d //nolint:gosec // the bits of an int8
	}
}

// DecodeQ1_0 decodes a block of Q1_0: float16 d, 128 bits; y = d where the bit is 1, else
// -d (value j is bit j%8 of byte j/8).
//
// Revisions:
//   - 2026-12-19 10:31: initial creation
//   - 2026-12-19 21:41: a benchmark for each function, convention check
//   - 2026-12-21 21:09: convert the weights of GGUF files faster
func DecodeQ1_0(b []byte, y []float32) {
	algo.DecodeQ1(y, b[HalfBytes:], Half(b, 0))
}

// The K types have 256 values in 8 rows of 32. The values of a row are in the same bits of 32
// bytes, thus a word has 8 values of a row. RowWords is the number of words of a row, KRows the
// number of rows.
//
// Revisions:
//   - 2026-12-21 21:09: initial creation
const (
	RowWords = SubLen32 / WordLen
	KRows    = SuperLen / SubLen32
)

// DecodeQ2K decodes a block of Q2_K: 16 scale bytes (4-bit scale, 4-bit min), 64 bytes of
// 2-bit values, float16 d and dmin.
//
// Benchmark: BenchmarkBlocks.
//
// Revisions:
//   - 2026-12-19 00:19: initial creation
//   - 2026-12-19 10:31: quantized matrices, Q1_0, SWAR decoders, var blocks
//   - 2026-12-19 21:41: a benchmark for each function, convention check
//   - 2026-12-21 21:09: convert the weights of GGUF files faster
func DecodeQ2K(b []byte, y []float32) {
	scales, qs := b[:SubLen16], b[SubLen16:SubLen16+SuperLen/Crumbs]
	d, dmin := Half(b, SubLen16+SuperLen/Crumbs), Half(b, SubLen16+SuperLen/Crumbs+HalfBytes)

	for i := range KRows * RowWords {
		var (
			sc = scales[i*WordLen/SubLen16]
			m  = dmin * float32(sc>>Nibble)
		)

		Spread(y[i*WordLen:], CrumbWord(qs, i), d*float32(sc&Mask4), m)
	}
}

// CrumbWord gives word i of the 2-bit values of a K type: the rows 0 to 3 are in the first 32
// bytes, 2 bits for each row, the rows 4 to 7 in the next 32 bytes.
//
// Revisions:
//   - 2026-12-21 21:09: initial creation
func CrumbWord(qs []byte, i int) uint64 {
	row, word := i/RowWords, i%RowWords

	return Word(qs, row/Crumbs*SubLen32+word*WordLen) >> (row % Crumbs * Bits2) & Low2
}

// DecodeQ3K decodes a block of Q3_K: 32 bytes of high bits, 64 bytes of 2-bit values, 12
// bytes of 6-bit scales, float16 d. A value is q - 4, or q if its high bit is set.
//
// Benchmark: BenchmarkBlocks.
//
// Revisions:
//   - 2026-12-19 00:19: initial creation
//   - 2026-12-19 10:31: quantized matrices, Q1_0, SWAR decoders, var blocks
//   - 2026-12-19 21:41: a benchmark for each function, convention check
//   - 2026-12-21 21:09: convert the weights of GGUF files faster
func DecodeQ3K(b []byte, y []float32) {
	hmask, qs := b[:SubLen32], b[SubLen32:SubLen32+SuperLen/Crumbs]

	var (
		scales = b[SubLen32+SuperLen/Crumbs : SubLen32+SuperLen/Crumbs+ScaleBytes]
		d      = Half(b, SubLen32+SuperLen/Crumbs+ScaleBytes)
	)

	for i := range KRows * RowWords {
		var (
			high = Word(hmask, i%RowWords*WordLen) >> (i / RowWords) & Low1
			w    = Signed(CrumbWord(qs, i)|high<<Bits2, Q3Offset)
		)

		Spread(y[i*WordLen:], w, d*float32(Q3Scale(scales, i*WordLen/SubLen16)), 0)
	}
}

// Q3Scale gives the 6-bit scale i of Q3_K, minus 32: the low 4 bits are in the first 8
// bytes, the high 2 bits in the last 4 bytes.
//
// Revisions:
//   - 2026-12-19 00:19: initial creation
//   - 2026-12-19 10:31: quantized matrices, Q1_0, SWAR decoders, var blocks
//   - 2026-12-21 21:09: convert the weights of GGUF files faster
func Q3Scale(scales []byte, i int) int {
	var (
		lo = scales[i%ScaleLow] >> (Nibble * (i / ScaleLow)) & Mask4
		hi = scales[ScaleLow+i%ScaleHalf] >> (Bits2 * (i / ScaleHalf)) & Mask2
	)

	return int(lo|hi<<Nibble) - Q3ScaleZero
}

// ScaleMin gives the 6-bit scale and min of sub-block j of Q4_K and Q5_K (get_scale_min_k4).
//
// Revisions:
//   - 2026-12-19 00:19: initial creation
//   - 2026-12-19 10:31: quantized matrices, Q1_0, SWAR decoders, var blocks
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
// 4-bit values. Row j (32 values) is d*scale*q - dmin*min.
//
// Benchmark: BenchmarkBlocks.
//
// Revisions:
//   - 2026-12-19 00:19: initial creation
//   - 2026-12-19 21:41: a benchmark for each function, convention check
//   - 2026-12-21 21:09: convert the weights of GGUF files faster
func DecodeQ4K(b []byte, y []float32) {
	d, dmin := Half(b, 0), Half(b, HalfBytes)
	scales, qs := b[KHead:KHead+ScaleBytes], b[KHead+ScaleBytes:]

	for j := range KRows {
		sc, m := ScaleMin(scales, j)

		for i := range RowWords {
			Spread(y[(j*RowWords+i)*WordLen:], NibbleWord(qs, j, i), d*sc, dmin*m)
		}
	}
}

// NibbleWord gives word i of row j of the 4-bit values of Q4_K and Q5_K: two rows are in the
// same 32 bytes, the first one in the low 4 bits.
//
// Revisions:
//   - 2026-12-21 21:09: initial creation
func NibbleWord(qs []byte, j, i int) uint64 {
	return Word(qs, j/Nibbles*SubLen32+i*WordLen) >> (j % Nibbles * Nibble) & Low4
}

// DecodeQ5K decodes a block of Q5_K: as Q4_K, with 32 bytes of fifth bits before the
// 4-bit values.
//
// Benchmark: BenchmarkBlocks.
//
// Revisions:
//   - 2026-12-19 00:19: initial creation
//   - 2026-12-19 21:41: a benchmark for each function, convention check
//   - 2026-12-21 21:09: convert the weights of GGUF files faster
func DecodeQ5K(b []byte, y []float32) {
	d, dmin := Half(b, 0), Half(b, HalfBytes)
	scales, qh := b[KHead:KHead+ScaleBytes], b[KHead+ScaleBytes:KHead+ScaleBytes+SubLen32]
	qs := b[KHead+ScaleBytes+SubLen32:]

	for j := range KRows {
		sc, m := ScaleMin(scales, j)

		for i := range RowWords {
			var (
				high = Word(qh, i*WordLen) >> j & Low1
				w    = NibbleWord(qs, j, i) | high<<Bit5
			)

			Spread(y[(j*RowWords+i)*WordLen:], w, d*sc, dmin*m)
		}
	}
}

// DecodeQ6K decodes a block of Q6_K: 128 bytes of the low 4 bits, 64 bytes of the high 2
// bits, 16 int8 scales, float16 d. y = d*scale*(q-32). The low bits of the rows 0 to 3 are in
// the first 64 bytes: the rows 0 and 1 in the low 4 bits, the rows 2 and 3 in the high 4 bits.
//
// Benchmark: BenchmarkBlocks.
//
// Revisions:
//   - 2026-12-19 00:19: initial creation
//   - 2026-12-19 10:31: quantized matrices, Q1_0, SWAR decoders, var blocks
//   - 2026-12-19 21:41: a benchmark for each function, convention check
//   - 2026-12-21 21:09: convert the weights of GGUF files faster
func DecodeQ6K(b []byte, y []float32) {
	var (
		at     = SuperLen/Nibbles + SuperLen/Crumbs // the start of the scales
		ql     = b[:SuperLen/Nibbles]
		qh     = b[SuperLen/Nibbles : at]
		scales = b[at : at+SubLen16]
		d      = Half(b, at+SubLen16)
	)

	for i := range KRows * RowWords {
		var (
			w  = Signed(SplitWord(ql, i)|CrumbWord(qh, i)<<Nibble, Q6Offset)
			sc = float32(int8(scales[i*WordLen/SubLen16])) //nolint:gosec // int8 bits
		)

		Spread(y[i*WordLen:], w, d*sc, 0)
	}
}

// SplitWord gives word i of the low 4 bits of Q6_K: a half has 64 values, and two halves are in
// the same 64 bytes, the first one in the low 4 bits.
//
// Revisions:
//   - 2026-12-21 21:09: initial creation
func SplitWord(ql []byte, i int) uint64 {
	const words = Q6Half / WordLen

	half := i / words

	return Word(ql, half/Nibbles*Q6Half+i%words*WordLen) >> (half % Nibbles * Nibble) & Low4
}

// Quantize changes float32 values into the raw bytes of type t: TypeF32, TypeF16, TypeQ8_0,
// TypeQ4_0 or TypeQ1_0, as the reference code of ggml (quantize_row_*_ref).
//
// Revisions:
//   - 2026-12-19 00:19: initial creation
//   - 2026-12-19 10:31: quantized matrices, Q1_0, SWAR decoders, var blocks
//   - 2026-12-21 21:09: convert the weights of GGUF files faster
//   - 2026-12-21 21:09: read and write GGUF files with several cores
func Quantize(t Type, x []float32) ([]byte, error) {
	size, err := OutBytes(t, len(x))
	if err != nil {
		return nil, err
	}

	out := make([]byte, size)
	EncodeInto(t, x, out)

	return out, nil
}

// OutBytes gives the number of bytes of n values of type t, or an error if Quantize cannot
// write the type.
//
// Revisions:
//   - 2026-12-21 21:09: initial creation
func OutBytes(t Type, n int) (int, error) {
	if BlockEncoder(t) == nil {
		return 0, fmt.Errorf("%w: cannot write %v", ErrType, t)
	}

	return RowBytes(t, n)
}

// BlockEncoder gives the function that encodes one block of type t, or all values of a type
// without blocks; nil for a type that Quantize cannot write.
//
// Revisions:
//   - 2026-12-21 21:09: initial creation
func BlockEncoder(t Type) func(x []float32, b []byte) {
	return map[Type]func(x []float32, b []byte){
		TypeF32:  EncodeF32,
		TypeF16:  EncodeF16,
		TypeQ8_0: EncodeQ8_0,
		TypeQ4_0: EncodeQ4_0,
		TypeQ1_0: EncodeQ1_0,
	}[t]
}

// EncodeInto is Quantize into out, which must have OutBytes bytes. The encoder of a type
// without blocks encodes all values in one call.
//
// Benchmark: BenchmarkBlocks.
//
// Revisions:
//   - 2026-12-21 21:09: initial creation
func EncodeInto(t Type, x []float32, out []byte) {
	var (
		info   = TypeInfos()[t]
		encode = BlockEncoder(t)
	)

	if info.blockLen == 1 {
		encode(x, out)

		return
	}

	for i := range len(x) / info.blockLen {
		encode(x[i*info.blockLen:(i+1)*info.blockLen],
			out[i*info.blockBytes:(i+1)*info.blockBytes])
	}
}

// EncodeF32 writes float32 values.
//
// Benchmark: BenchmarkBlocks.
//
// Revisions:
//   - 2026-12-19 00:19: initial creation
//   - 2026-12-21 21:09: convert the weights of GGUF files faster
func EncodeF32(x []float32, b []byte) {
	for i, v := range x {
		binary.LittleEndian.PutUint32(b[i*FloatBytes:], math.Float32bits(v))
	}
}

// EncodeF16 writes float16 values. A value that is a normal number as float16 needs only a new
// exponent and the rounding: to add HalfRound, and 1 if the last bit that stays is 1, gives the
// nearest value, and the even one of two.
//
// Benchmark: BenchmarkBlocks.
//
// Revisions:
//   - 2026-12-19 00:19: initial creation
//   - 2026-12-21 21:09: convert the weights of GGUF files faster
func EncodeF16(x []float32, b []byte) {
	for i, v := range x {
		var (
			f    = math.Float32bits(v)
			abs  = f & FloatAbs
			half uint16
		)

		if abs < NormalMin || abs >= NormalEnd {
			half = FloatToHalf(v)
		} else {
			r := abs - HalfRebase<<FloatFracBits + HalfRound + f>>HalfShift&1
			r >>= HalfShift
			half = uint16(f>>BF16Shift&HalfSign | r) //nolint:gosec // at most HalfInf
		}

		binary.LittleEndian.PutUint16(b[i*HalfBytes:], half)
	}
}

// EncodeQ8_0 writes a block of Q8_0: d = max|x| / 127, q = round(x / d).
//
// Revisions:
//   - 2026-12-19 00:19: initial creation
//   - 2026-12-19 10:31: quantized matrices, Q1_0, SWAR decoders, var blocks
//   - 2026-12-19 21:41: a benchmark for each function, convention check
//   - 2026-12-21 21:09: convert the weights of GGUF files faster
func EncodeQ8_0(x []float32, b []byte) {
	binary.LittleEndian.PutUint16(b, FloatToHalf(algo.EncodeQ8(x, b[HalfBytes:])))
}

// EncodeQ4_0 writes a block of Q4_0: d = -m / 8 for the value m with the largest size,
// q = min(15, int(x/d + 8.5)).
//
// Revisions:
//   - 2026-12-19 00:19: initial creation
//   - 2026-12-19 10:31: quantized matrices, Q1_0, SWAR decoders, var blocks
//   - 2026-12-19 21:41: a benchmark for each function, convention check
//   - 2026-12-21 21:09: convert the weights of GGUF files faster
func EncodeQ4_0(x []float32, b []byte) {
	binary.LittleEndian.PutUint16(b, FloatToHalf(algo.EncodeQ4(x, b[HalfBytes:])))
}

// EncodeQ1_0 writes a block of Q1_0: d = the mean of |x| (summed in order, as ggml), and
// bit j = 1 if x[j] >= 0.
//
// Revisions:
//   - 2026-12-19 10:31: initial creation
//   - 2026-12-19 21:41: a benchmark for each function, convention check
//   - 2026-12-21 21:09: convert the weights of GGUF files faster
func EncodeQ1_0(x []float32, b []byte) {
	binary.LittleEndian.PutUint16(b, FloatToHalf(algo.EncodeQ1(x, b[HalfBytes:])))
}
