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

// EncodeHalf writes src into dst as float16 bits (FloatHalf). dst has at least len(src)
// values, else it panics.
//
// Example:
//
//	k.EncodeHalf(row, kv)
//
// Revisions:
//   - 2026-12-26 05:00: initial creation
//   - 2026-12-28 16:00: the preconditions
func (k *Kernels) EncodeHalf(dst []uint16, src []float32) {
	k.encodeh(dst, src)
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
