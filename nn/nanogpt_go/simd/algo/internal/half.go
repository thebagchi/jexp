package internal

// The float16 kernels of the KV cache: the cache keeps the keys and the values as
// IEEE 754 half-precision numbers (the uint16 bits), half the bytes of float32. The
// kernels read the half rows, change each value into a float32 and calculate in float32,
// as the f16 KV cache of llama.cpp. EncodeHalf writes the halves, rounded to the nearest
// (ties to even), as torch.Tensor.half(). DecodeHalf and DecodeBF16 change the float16 and
// bfloat16 values of a file (little-endian bytes) into float32, as torch.Tensor.float().

import (
	"encoding/binary"
	"math"
)

// The fields of a float16: the sign bit, the absolute value, the bits of the fraction,
// the exponent bias, and the bits of +Inf and of the quiet NaN of the conversions.
// HalfBlock is the number of values of each row in a step of the amd64 dot kernels, and
// HalfChunk the number of values of o in the registers of the amd64 axpy kernels
// (HalfChunkNEON in the neon kernel: one GPT-2 head).
//
// Revisions:
//   - 2026-12-26 05:00: initial creation
//   - 2026-12-27 00:30: HalfChunk, HalfChunkNEON
const (
	HalfSignBit   = 0x8000
	HalfAbsMask   = 0x7fff
	HalfFracBits  = 10
	HalfBias      = 15
	HalfInf       = 0x7c00
	HalfNaN       = 0x7e00
	HalfShift     = FloatFracBits - HalfFracBits
	HalfBlock     = 16
	HalfChunk     = 32
	HalfChunkNEON = 64
)

// The float32 constants of the lane algorithms of HalfFloat and FloatHalf:
//   - HalfScale is 2^112 (2^(FloatBias - HalfBias)): the absolute value of a half,
//     shifted by HalfShift, is a float32 that is 2^-112 times the value of the half (also
//     for the subnormal halves); HalfInfBits is that shift of HalfInf.
//   - FloatSignShift moves the sign bit of an int32 to all bits; FloatInfBits is +Inf.
//   - HalfOverBits (2^16) and more become Inf (the rounding of the normal halves gives
//     Inf from 65520); HalfNormalBits (2^-14) is the smallest normal half.
//   - HalfRound adds the change of the exponent bias, (15 - 127) << 23 as uint32, and
//     0xfff, one less than half a step of the half: with the last bit of the half (ties to
//     even) it rounds to the nearest.
//   - HalfMagic (0.5) is the float32 with a step of 2^-24, the step of the subnormal
//     halves: the sum v + 0.5 rounds v to the step, and its fraction bits are the half.
//
// Revisions:
//   - 2026-12-26 05:00: initial creation
const (
	FloatFracBits  = 23
	FloatSignBit   = 0x80000000
	FloatSignBits  = 16
	FloatSignShift = 31
	FloatInfBits   = 0x7f800000
	HalfScale      = 0x1p112
	HalfInfBits    = HalfInf << HalfShift
	HalfOverBits   = 0x47800000
	HalfNormalBits = 0x38800000
	HalfRound      = 0xc8000fff
	HalfMagicBits  = 0x3f000000
	HalfMagic      = 0.5
)

// FloatQuietBit is the bit of a quiet float32 NaN; HalfBytes the bytes of a float16 or
// bfloat16 value; BF16Shift the shift of the bfloat16 bits into a float32, and BF16Low
// the low bits that it clears; PairBytes and PairBits the bytes and bits of two 16-bit
// values (a step of DecodeHalfGo), QuadValues and QuadBytes the values and bytes of a step
// of DecodeBF16Go; OctValues the float32 values of a step of DecodeFloat32Go and
// EncodeFloat32Go. The normal
// halves have exponent bits from HalfExpOne (exponent 1) to HalfExpOne + HalfNormalSpan - 1
// (exponent 30), and PairExpHigh, PairExpOne and PairNormalSpan are the same for the high
// half of a uint32. HalfRebias is the change of the exponent bias, (127 - 15) << 23.
//
// Revisions:
//   - 2026-12-30 18:31: initial creation
//   - 2026-12-30 18:52: OctValues
const (
	FloatQuietBit  = 0x00400000
	HalfBytes      = 2
	BF16Shift      = 16
	BF16Low        = 0xffff
	PairBytes      = 4
	PairBits       = 32
	QuadValues     = 4
	QuadBytes      = 8
	OctValues      = 8
	HalfExpOne     = 0x0400
	HalfNormalSpan = 0x7800
	PairExpHigh    = 0x7c000000
	PairExpOne     = 0x04000000
	PairNormalSpan = 0x78000000
	HalfRebias     = 0x38000000
)

// HalfFloat changes the float16 bits h into a float32 (exact for all values), in the
// lanes of the SIMD kernels: the absolute value shifted into a float32, times 2^112, with
// the exponent bits of Inf or NaN where the half is Inf or NaN, and the sign.
//
// Example:
//
//	f := HalfFloat(0x3c00) // 1
//
// Benchmark: BenchmarkDotRowsHalf (go).
//
// Revisions:
//   - 2026-12-26 05:00: initial creation
func HalfFloat(h uint16) float32 {
	var (
		abs  = uint32(h&HalfAbsMask) << HalfShift
		sign = uint32(h&HalfSignBit) << FloatSignBits
		f    = math.Float32bits(math.Float32frombits(abs) * HalfScale)
		inf  = uint32(int32(HalfInfBits-1-abs)>>FloatSignShift) & FloatInfBits
	)

	return math.Float32frombits(f | inf | sign)
}

// FloatHalf changes a float32 into the bits of the nearest float16 (ties to even), as the
// conversion instructions of the CPUs, in the lanes of the SIMD kernels: Inf from
// HalfOverBits (sign | HalfNaN for a NaN, as PyTorch; the CPUs keep payload bits, which
// the SIMD kernels clear first), the subnormal halves with HalfMagic, and the normal
// halves with HalfRound.
//
// Example:
//
//	h := FloatHalf(1) // 0x3c00
//
// Benchmark: BenchmarkEncodeHalf (go).
//
// Revisions:
//   - 2026-12-26 05:00: initial creation
//   - 2026-12-31 09:52: the doc of a NaN (the kernels give the same bits)
func FloatHalf(f float32) uint16 {
	var (
		b    = math.Float32bits(f)
		sign = b & FloatSignBit
		abs  = b ^ sign
		o    uint32
	)

	switch {
	case abs >= HalfOverBits:
		o = HalfInf
		if abs > FloatInfBits {
			o = HalfNaN
		}
	case abs < HalfNormalBits:
		o = math.Float32bits(math.Float32frombits(abs)+HalfMagic) - HalfMagicBits
	default:
		o = (abs + HalfRound + abs>>HalfShift&1) >> HalfShift
	}

	return uint16(o | sign>>FloatSignBits) //nolint:gosec // 16 bits
}

// DotRowsHalf sets scores[j] = x[j*stride : j*stride+n] . q for each j, n = len(q), with x
// float16 rows: the scores of one head against all its keys in the KV cache.
//
// Example:
//
//	k.DotRowsHalf(scores, keys[h*hs:], c, q)
//
// Revisions:
//   - 2026-12-27 00:30: initial creation
func (k *Kernels) DotRowsHalf(scores []float32, x []uint16, stride int, q []float32) {
	k.dotrh(scores, x, stride, q)
}

// AxpyRowsHalf adds p[j] * x[j*stride : j*stride+n] to o for each j, n = len(o), with x
// float16 rows: the sum of the values of one head with their weights.
//
// Example:
//
//	k.AxpyRowsHalf(o, values[h*hs:], c, weights)
//
// Revisions:
//   - 2026-12-27 00:30: initial creation
func (k *Kernels) AxpyRowsHalf(o []float32, x []uint16, stride int, p []float32) {
	k.axpyrh(o, x, stride, p)
}

// EncodeHalf writes src into dst as float16 bits (FloatHalf): the same bits on each kernel
// set, a NaN sign | 0x7e00 as PyTorch (fp16_ieee_from_fp32_value). dst has at least
// len(src) values, else it panics.
//
// Example:
//
//	k.EncodeHalf(row, kv)
//
// Revisions:
//   - 2026-12-26 05:00: initial creation
//   - 2026-12-28 16:00: the preconditions
//   - 2026-12-31 09:52: a NaN gives sign | 0x7e00 on each set, without its payload
func (k *Kernels) EncodeHalf(dst []uint16, src []float32) {
	k.encodeh(dst, src)
}

// DecodeHalf writes the float32 values of the float16 values in src (little-endian, 2
// bytes each) into dst: exact for all values. A signaling NaN becomes the quiet NaN with
// its payload, as torch.Tensor.float() and the conversion instructions of the CPUs (F16C,
// FCVTL). src has at least 2*len(dst) bytes, else it panics.
//
// Example:
//
//	k.DecodeHalf(w, raw) // raw: len(w) float16 values of a checkpoint
//
// Revisions:
//   - 2026-12-30 18:31: initial creation
func (k *Kernels) DecodeHalf(dst []float32, src []byte) {
	k.decodeh(dst, src)
}

// DecodeBF16 writes the float32 values of the bfloat16 values in src (little-endian, 2
// bytes each) into dst: the bits shifted left by 16, exact for all values (a NaN keeps its
// bits). src has at least 2*len(dst) bytes, else it panics.
//
// Example:
//
//	k.DecodeBF16(w, raw) // raw: len(w) bfloat16 values of a checkpoint
//
// Revisions:
//   - 2026-12-30 18:31: initial creation
func (k *Kernels) DecodeBF16(dst []float32, src []byte) {
	k.decodeb(dst, src)
}

// DecodeFloat32 writes the float32 values of the little-endian bytes in src into dst (4
// bytes each): a copy of the bits, NaN payloads too. src has at least 4*len(dst) bytes,
// else it panics.
//
// Example:
//
//	k.DecodeFloat32(w, raw) // raw: len(w) float32 values of a checkpoint
//
// Revisions:
//   - 2026-12-30 18:52: initial creation
func (k *Kernels) DecodeFloat32(dst []float32, src []byte) {
	k.decodef(dst, src)
}

// DecodeFloat32Go is decodef in pure Go, eight values of four uint64 a step. Kit 12.1 GB/s,
// against 7.6 for four values a step, 2.7 for two and 2.0 for a uint32 a value (PC 13.2,
// 14.4, 7.3 and 4.9 GB/s).
//
// Benchmark: BenchmarkDecodeFloat32 (go).
//
// Revisions:
//   - 2026-12-30 18:52: initial creation
func DecodeFloat32Go(dst []float32, src []byte) {
	var (
		n    = len(dst)
		octs = n / OctValues
		step = BytesPerFloat * OctValues
	)

	src = src[:BytesPerFloat*n]

	for i := range octs {
		var (
			s = src[step*i : step*i+step]
			d = dst[OctValues*i : OctValues*i+OctValues]
			a = binary.LittleEndian.Uint64(s)
			b = binary.LittleEndian.Uint64(s[QuadBytes:])
			c = binary.LittleEndian.Uint64(s[2*QuadBytes:])
			e = binary.LittleEndian.Uint64(s[3*QuadBytes:])
		)

		d[0], d[1] = LowFloat(a), math.Float32frombits(uint32(a>>PairBits))
		d[2], d[3] = LowFloat(b), math.Float32frombits(uint32(b>>PairBits))
		d[4], d[5] = LowFloat(c), math.Float32frombits(uint32(c>>PairBits))
		d[6], d[7] = LowFloat(e), math.Float32frombits(uint32(e>>PairBits))
	}

	for i := octs * OctValues; i < n; i++ {
		dst[i] = math.Float32frombits(binary.LittleEndian.Uint32(src[BytesPerFloat*i:]))
	}
}

// EncodeFloat32 writes the little-endian bytes of the float32 values in src into dst (4
// bytes each): a copy of the bits, NaN payloads too. dst has at least 4*len(src) bytes,
// else it panics.
//
// Example:
//
//	k.EncodeFloat32(raw, w) // raw: the bytes of the len(w) values in a model file
//
// Revisions:
//   - 2026-12-30 21:30: initial creation
func (k *Kernels) EncodeFloat32(dst []byte, src []float32) {
	k.encodef(dst, src)
}

// EncodeFloat32Go is encodef in pure Go, eight values of four uint64 a step (as
// DecodeFloat32Go).
//
// Benchmark: BenchmarkEncodeFloat32 (go).
//
// Revisions:
//   - 2026-12-30 21:30: initial creation
func EncodeFloat32Go(dst []byte, src []float32) {
	var (
		n    = len(src)
		octs = n / OctValues
		step = BytesPerFloat * OctValues
	)

	dst = dst[:BytesPerFloat*n]

	for i := range octs {
		var (
			s = src[OctValues*i : OctValues*i+OctValues]
			d = dst[step*i : step*i+step]
		)

		binary.LittleEndian.PutUint64(d, PairWord(s[0], s[1]))
		binary.LittleEndian.PutUint64(d[QuadBytes:], PairWord(s[2], s[3]))
		binary.LittleEndian.PutUint64(d[2*QuadBytes:], PairWord(s[4], s[5]))
		binary.LittleEndian.PutUint64(d[3*QuadBytes:], PairWord(s[6], s[7]))
	}

	for i := octs * OctValues; i < n; i++ {
		binary.LittleEndian.PutUint32(dst[BytesPerFloat*i:], math.Float32bits(src[i]))
	}
}

// PairWord is the uint64 of the bits of a (the low half) and b (the high half).
//
// Example:
//
//	w := PairWord(1, 0) // 0x3f800000
//
// No benchmark: one conversion, inlined into EncodeFloat32Go.
//
// Revisions:
//   - 2026-12-30 21:30: initial creation
func PairWord(a, b float32) uint64 {
	return uint64(math.Float32bits(a)) | uint64(math.Float32bits(b))<<PairBits
}

// LowFloat is the float32 of the low 32 bits of w.
//
// Example:
//
//	f := LowFloat(0x3f800000) // 1
//
// No benchmark: one conversion, inlined into DecodeFloat32Go.
//
// Revisions:
//   - 2026-12-30 18:52: initial creation
func LowFloat(w uint64) float32 {
	return math.Float32frombits(uint32(w)) //nolint:gosec // the low half
}

// HalfQuiet is HalfFloat with the quiet bit in a NaN: the float32 of DecodeHalf.
//
// Example:
//
//	f := HalfQuiet(0x7c01) // the NaN with the bits 0x7fc02000
//
// Benchmark: BenchmarkDecodeHalf (go).
//
// Revisions:
//   - 2026-12-30 18:31: initial creation
func HalfQuiet(h uint16) float32 {
	var (
		abs   = int32(h & HalfAbsMask)
		quiet = uint32((HalfInf-abs)>>FloatSignShift) & FloatQuietBit
	)

	return math.Float32frombits(math.Float32bits(HalfFloat(h)) | quiet)
}

// DecodeHalfGo is decodeh in pure Go, two values of a uint32 a step (SWAR): when both are
// normal, each is its bits shifted into a float32 with HalfRebias; else HalfQuiet. Faster
// than HalfQuiet for each value and than a loop with a branch for each value (768 x 768
// normal values of a checkpoint: Jetson Orin Nano 1460, 541 and 1028 MB/s of float32).
//
// Benchmark: BenchmarkDecodeHalf (go).
//
// Revisions:
//   - 2026-12-30 18:31: initial creation
func DecodeHalfGo(dst []float32, src []byte) {
	var (
		n     = len(dst)
		pairs = n / 2
	)

	src = src[:HalfBytes*n]

	for i := range pairs {
		var (
			w      = binary.LittleEndian.Uint32(src[PairBytes*i:])
			lowOK  = w&HalfInf-HalfExpOne < HalfNormalSpan
			highOK = w&PairExpHigh-PairExpOne < PairNormalSpan
		)

		if lowOK && highOK {
			var (
				lo   = (w & HalfAbsMask) << HalfShift
				hi   = (w >> FloatSignBits & HalfAbsMask) << HalfShift
				sign = (w & HalfSignBit) << FloatSignBits
			)

			dst[2*i] = math.Float32frombits(lo + HalfRebias | sign)
			dst[2*i+1] = math.Float32frombits(hi + HalfRebias | w&FloatSignBit)

			continue
		}

		dst[2*i] = HalfQuiet(uint16(w)) //nolint:gosec // the low half
		dst[2*i+1] = HalfQuiet(uint16(w >> FloatSignBits))
	}

	if n%2 == 1 {
		dst[n-1] = HalfQuiet(binary.LittleEndian.Uint16(src[HalfBytes*(n-1):]))
	}
}

// DecodeBF16Go is decodeb in pure Go, four values of a uint64 a step (SWAR): in each
// uint32 half, the low value shifted up and the high value with the low bits cleared.
// Faster than two values of a uint32 a step (Jetson Orin Nano: 5.2 and 2.7 GB/s of
// float32).
//
// Benchmark: BenchmarkDecodeBF16 (go).
//
// Revisions:
//   - 2026-12-30 18:31: initial creation
func DecodeBF16Go(dst []float32, src []byte) {
	var (
		n     = len(dst)
		quads = n / QuadValues
	)

	src = src[:HalfBytes*n]

	for i := range quads {
		var (
			w  = binary.LittleEndian.Uint64(src[QuadBytes*i:])
			lo = uint32(w)             //nolint:gosec // the low half
			hi = uint32(w >> PairBits) //nolint:gosec // the high half
			d  = dst[QuadValues*i : QuadValues*i+QuadValues]
		)

		d[0], d[1] = math.Float32frombits(lo<<BF16Shift), math.Float32frombits(lo&^BF16Low)
		d[2], d[3] = math.Float32frombits(hi<<BF16Shift), math.Float32frombits(hi&^BF16Low)
	}

	for i := quads * QuadValues; i < n; i++ {
		h := uint32(binary.LittleEndian.Uint16(src[HalfBytes*i:]))
		dst[i] = math.Float32frombits(h << BF16Shift)
	}
}

// DotRowsHalfGo is dotrh in pure Go.
//
// Revisions:
//   - 2026-12-27 00:30: initial creation
func DotRowsHalfGo(scores []float32, x []uint16, stride int, q []float32) {
	clear(scores)
	DotRowsHalfAdd(scores, x, stride, q)
}

// DotRowsHalfAdd adds x row j . q to scores[j], with x float16 rows. The SIMD wrappers use
// it for the last values of the rows.
//
// Benchmark: BenchmarkDotRowsHalf (go).
//
// Revisions:
//   - 2026-12-27 00:30: initial creation
func DotRowsHalfAdd(scores []float32, x []uint16, stride int, q []float32) {
	if len(q) == 0 {
		return
	}

	j := 0
	for ; j+TileRows <= len(scores); j += TileRows {
		DotFourHalf((*[TileRows]float32)(scores[j:]), x[j*stride:], stride, q)
	}

	for ; j < len(scores); j++ {
		var (
			row = x[j*stride : j*stride+len(q)]
			sum = scores[j]
		)

		for t, v := range q {
			sum += HalfFloat(row[t]) * v
		}

		scores[j] = sum
	}
}

// DotFourHalf adds the rows 0..3 of x (float16, stride apart) . q to sums: four sums at
// once, the same q value for each.
//
// Benchmark: BenchmarkDotRowsHalf (go).
//
// Revisions:
//   - 2026-12-27 00:30: initial creation
func DotFourHalf(sums *[TileRows]float32, x []uint16, stride int, q []float32) {
	var (
		n      = len(q)
		x0, x1 = x[:n], x[stride : stride+n]
		x2, x3 = x[2*stride : 2*stride+n], x[3*stride : 3*stride+n]
		s0, s1 = sums[0], sums[1]
		s2, s3 = sums[2], sums[3]
	)

	for t, v := range q {
		s0 += HalfFloat(x0[t]) * v
		s1 += HalfFloat(x1[t]) * v
		s2 += HalfFloat(x2[t]) * v
		s3 += HalfFloat(x3[t]) * v
	}

	*sums = [TileRows]float32{s0, s1, s2, s3}
}

// AxpyRowsHalfGo is axpyrh in pure Go: four rows in each pass over o, then the last rows
// one by one.
//
// Benchmark: BenchmarkAxpyRowsHalf (go).
//
// Revisions:
//   - 2026-12-27 00:30: initial creation
func AxpyRowsHalfGo(o []float32, x []uint16, stride int, p []float32) {
	if len(o) == 0 {
		return
	}

	j := 0
	for ; j+TileRows <= len(p); j += TileRows {
		AxpyFourHalf(o, x[j*stride:], stride, (*[TileRows]float32)(p[j:]))
	}

	for ; j < len(p); j++ {
		var (
			row = x[j*stride : j*stride+len(o)]
			c   = p[j]
		)

		for t := range o {
			o[t] += c * HalfFloat(row[t])
		}
	}
}

// AxpyFourHalf adds c[i] * the row i of x (float16, stride apart) to o, for i = 0..3.
//
// Benchmark: BenchmarkAxpyRowsHalf (go).
//
// Revisions:
//   - 2026-12-27 00:30: initial creation
func AxpyFourHalf(o []float32, x []uint16, stride int, c *[TileRows]float32) {
	var (
		n      = len(o)
		x0, x1 = x[:n], x[stride : stride+n]
		x2, x3 = x[2*stride : 2*stride+n], x[3*stride : 3*stride+n]
		c0, c1 = c[0], c[1]
		c2, c3 = c[2], c[3]
	)

	for t := range o {
		o[t] += c0*HalfFloat(x0[t]) + c1*HalfFloat(x1[t]) + c2*HalfFloat(x2[t]) +
			c3*HalfFloat(x3[t])
	}
}

// EncodeHalfGo is encodeh in pure Go.
//
// Benchmark: BenchmarkEncodeHalf (go).
//
// Revisions:
//   - 2026-12-26 05:00: initial creation
func EncodeHalfGo(dst []uint16, src []float32) {
	dst = dst[:len(src)]

	for i, v := range src {
		dst[i] = FloatHalf(v)
	}
}

// PlainNaNs changes each NaN half of dst into sign | HalfNaN (the payload goes), as
// FloatHalf and PyTorch: the conversion of the CPUs keeps the payload. The SIMD encoders call
// it only after a NaN.
//
// Example:
//
//	h := []uint16{0x7f00, 0x3c00}
//	PlainNaNs(h) // 0x7e00, 0x3c00
//
// No benchmark: it runs only for the halves of a row with a NaN.
//
// Revisions:
//   - 2026-12-31 10:31: initial creation
func PlainNaNs(dst []uint16) {
	for i, h := range dst {
		if h&HalfAbsMask > HalfInf {
			dst[i] = h&HalfSignBit | HalfNaN
		}
	}
}

// CheckHalfRows panics if the rows of n halves with the stride are not all in x; the
// assembly code reads them without bounds checks.
//
// Revisions:
//   - 2026-12-26 05:00: initial creation
//   - 2026-12-27 00:30: any number of rows
func CheckHalfRows(x []uint16, stride, rows, n int) {
	if rows > 0 && n > 0 {
		_ = x[(rows-1)*stride+n-1]
	}
}
