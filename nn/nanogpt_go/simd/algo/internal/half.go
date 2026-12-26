package internal

// The float16 kernels of the KV cache: the cache keeps the keys and the values as
// IEEE 754 half-precision numbers (the uint16 bits), half the bytes of float32. The
// kernels read the half rows, change each value into a float32 and calculate in float32,
// as the f16 KV cache of llama.cpp. EncodeHalf writes the halves, rounded to the nearest
// (ties to even), as torch.Tensor.half().

import (
	"math"
)

// The fields of a float16: the sign bit, the absolute value, the bits of the fraction,
// the exponent bias, and the bits of +Inf and of the quiet NaN of the conversions.
// HalfBlock is the number of values of each row in a step of the amd64 kernels.
//
// Revisions:
//   - 2026-12-26 05:00: initial creation
const (
	HalfSignBit  = 0x8000
	HalfAbsMask  = 0x7fff
	HalfFracBits = 10
	HalfBias     = 15
	HalfInf      = 0x7c00
	HalfNaN      = 0x7e00
	HalfShift    = FloatFracBits - HalfFracBits
	HalfBlock    = 16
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

// HalfFloat changes the float16 bits h into a float32 (exact for all values), in the
// lanes of the SIMD kernels: the absolute value shifted into a float32, times 2^112, with
// the exponent bits of Inf or NaN where the half is Inf or NaN, and the sign.
//
// Example:
//
//	f := HalfFloat(0x3c00) // 1
//
// Benchmark: BenchmarkDot4Half (go).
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
// conversion instructions of the CPUs, in the lanes of the SIMD kernels: Inf (NaN for
// NaN) from HalfOverBits, the subnormal halves with HalfMagic, and the normal halves with
// HalfRound.
//
// Example:
//
//	h := FloatHalf(1) // 0x3c00
//
// Benchmark: BenchmarkEncodeHalf (go).
//
// Revisions:
//   - 2026-12-26 05:00: initial creation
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

// Dot4Half sets sums[k] = x[k*stride : k*stride+n] . w, with x float16 rows.
//
// Example:
//
//	k.Dot4Half(keys[j*c:], c, q, &sums)
//
// Revisions:
//   - 2026-12-26 05:00: initial creation
func (k *Kernels) Dot4Half(x []uint16, stride int, w []float32, sums *[TileRows]float32) {
	k.dot4h(x, stride, w, sums)
}

// Axpy4Half adds sum over k of c[k] * w[k*stride : k*stride+n] to dst, with w float16
// rows.
//
// Example:
//
//	k.Axpy4Half(o, values[j*c:], c, &weights)
//
// Revisions:
//   - 2026-12-26 05:00: initial creation
func (k *Kernels) Axpy4Half(dst []float32, w []uint16, stride int, c *[TileRows]float32) {
	k.axpy4h(dst, w, stride, c)
}

// EncodeHalf writes src into dst as float16 bits (FloatHalf); dst is as long as src.
//
// Example:
//
//	k.EncodeHalf(row, kv)
//
// Revisions:
//   - 2026-12-26 05:00: initial creation
func (k *Kernels) EncodeHalf(dst []uint16, src []float32) {
	k.encodeh(dst, src)
}

// Dot4HalfGo is dot4h in pure Go.
//
// Revisions:
//   - 2026-12-26 05:00: initial creation
func Dot4HalfGo(x []uint16, stride int, w []float32, sums *[TileRows]float32) {
	*sums = [TileRows]float32{}
	Dot4HalfAdd(x, stride, w, sums)
}

// Dot4HalfAdd adds x row k . w to sums[k], with x float16 rows. The SIMD wrappers use it
// for the last n%8 values.
//
// Benchmark: BenchmarkDot4Half (go).
//
// Revisions:
//   - 2026-12-26 05:00: initial creation
func Dot4HalfAdd(x []uint16, stride int, w []float32, sums *[TileRows]float32) {
	n := len(w)
	x0, x1 := x[:n], x[stride:stride+n]
	x2, x3 := x[2*stride:2*stride+n], x[3*stride:3*stride+n]
	s0, s1, s2, s3 := sums[0], sums[1], sums[2], sums[3]

	for j, wv := range w {
		s0 += HalfFloat(x0[j]) * wv
		s1 += HalfFloat(x1[j]) * wv
		s2 += HalfFloat(x2[j]) * wv
		s3 += HalfFloat(x3[j]) * wv
	}

	*sums = [TileRows]float32{s0, s1, s2, s3}
}

// Axpy4HalfGo is axpy4h in pure Go.
//
// Benchmark: BenchmarkAxpy4Half (go).
//
// Revisions:
//   - 2026-12-26 05:00: initial creation
func Axpy4HalfGo(dst []float32, w []uint16, stride int, c *[TileRows]float32) {
	n := len(dst)
	w0, w1 := w[:n], w[stride:stride+n]
	w2, w3 := w[2*stride:2*stride+n], w[3*stride:3*stride+n]
	c0, c1, c2, c3 := c[0], c[1], c[2], c[3]

	for j := range dst {
		dst[j] += c0*HalfFloat(w0[j]) + c1*HalfFloat(w1[j]) + c2*HalfFloat(w2[j]) +
			c3*HalfFloat(w3[j])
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

// CheckHalfRows panics if the 4 rows of n halves with the stride are not all in x; the
// assembly code reads them without bounds checks.
//
// Revisions:
//   - 2026-12-26 05:00: initial creation
func CheckHalfRows(x []uint16, stride, n int) {
	if n > 0 {
		_ = x[(TileRows-1)*stride+n-1]
	}
}
