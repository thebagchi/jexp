package internal

import (
	"math"
	"math/big"
)

// ZeroExtend gives the unsigned value of the low w bits of x: the bits of stored bits
// (not their sign), or the low bits of a computed number.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func ZeroExtend(x V, w int) V {
	if x.IsStored() {
		return Stored(x.Bits(min(x.w, w)), w, KU)
	}

	return Stored(Num(x).BitsOfNum(w), w, KU)
}

// SignExtend gives the signed value of x extended to w bits: stored bits narrower than w
// extend their top bit, a computed integer reads its low w bits as signed.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func SignExtend(x V, w int) V {
	var (
		src = SourceBits(x, w)
		n   = Num(x).BitsOfNum(src)
	)

	if n.Bit(src-1) == 1 {
		n.Sub(n, new(big.Int).Lsh(big.NewInt(1), uint(src)))
	}

	return IntV(n, true)
}

// SourceBits gives the width that a sign extension to w bits reads: the width of stored
// bits, else w.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func SourceBits(x V, w int) int {
	if x.IsStored() {
		return min(x.w, w)
	}

	return w
}

// BitsOfNum gives the low w bits of a number as an unsigned integer.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func (v V) BitsOfNum(w int) *big.Int {
	return new(big.Int).And(IntOf(v), Mask(w))
}

// ZeroExtend16 gives x as an unsigned 16-bit value.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func ZeroExtend16(x V) V {
	return ZeroExtend(x, WordBits)
}

// ZeroExtend32 gives x as an unsigned 32-bit value.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func ZeroExtend32(x V) V {
	return ZeroExtend(x, DwordBits)
}

// ZeroExtend64 gives x as an unsigned 64-bit value.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func ZeroExtend64(x V) V {
	return ZeroExtend(x, QwordBits)
}

// SignExtend16 gives x sign-extended to 16 bits.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func SignExtend16(x V) V {
	return SignExtend(x, WordBits)
}

// SignExtend32 gives x sign-extended to 32 bits.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func SignExtend32(x V) V {
	return SignExtend(x, DwordBits)
}

// SignExtend64 gives x sign-extended to 64 bits.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func SignExtend64(x V) V {
	return SignExtend(x, QwordBits)
}

// Signed gives x read as a signed integer: a stored value of its width, a computed one
// as it is.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func Signed(x V) V {
	if x.IsStored() {
		return SignExtend(x, x.w)
	}

	n := Num(x)
	n.signed = true

	return n
}

// Saturate gives x limited to [lo, hi].
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func Saturate(x V, lo, hi *big.Int) V {
	n := Num(x)
	if n.r != nil {
		i, _ := RoundInt(n.r.f).Int(nil)
		n = IntV(i, true)
	}

	out := new(big.Int).Set(n.n)

	switch {
	case out.Cmp(lo) < 0:
		out.Set(lo)
	case out.Cmp(hi) > 0:
		out.Set(hi)
	}

	return IntV(out, lo.Sign() < 0)
}

// SignedRange gives the limits of a signed integer of w bits.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func SignedRange(w int) (*big.Int, *big.Int) {
	hi := Mask(w - 1)

	return new(big.Int).Not(hi), hi
}

// Saturate8 limits x to a signed byte.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func Saturate8(x V) V {
	return Saturate(x, Lo(ByteBits), Hi(ByteBits))
}

// Saturate16 limits x to a signed word.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func Saturate16(x V) V {
	return Saturate(x, Lo(WordBits), Hi(WordBits))
}

// Saturate32 limits x to a signed doubleword.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func Saturate32(x V) V {
	return Saturate(x, Lo(DwordBits), Hi(DwordBits))
}

// SaturateU8 limits x to an unsigned byte.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func SaturateU8(x V) V {
	return Saturate(x, new(big.Int), Mask(ByteBits))
}

// SaturateU16 limits x to an unsigned word.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func SaturateU16(x V) V {
	return Saturate(x, new(big.Int), Mask(WordBits))
}

// SaturateU32 limits x to an unsigned doubleword.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func SaturateU32(x V) V {
	return Saturate(x, new(big.Int), Mask(DwordBits))
}

// Lo gives the smallest signed integer of w bits.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func Lo(w int) *big.Int {
	lo, _ := SignedRange(w)

	return lo
}

// Hi gives the largest signed integer of w bits.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func Hi(w int) *big.Int {
	_, hi := SignedRange(w)

	return hi
}

// Truncate8 gives the low byte of x.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func Truncate8(x V) V {
	return ZeroExtend(x, ByteBits)
}

// Truncate16 gives the low word of x.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func Truncate16(x V) V {
	return ZeroExtend(x, WordBits)
}

// Truncate32 gives the low doubleword of x.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func Truncate32(x V) V {
	return ZeroExtend(x, DwordBits)
}

// ABS gives the absolute value of x.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func ABS(x V) V {
	n := Num(x)
	if n.r != nil {
		r := n.r

		return RealV(
			&Real{
				f:       NewFloat().Abs(r.f),
				nan:     r.nan,
				format:  r.format,
				payload: r.payload,
			},
		)
	}

	return IntV(new(big.Int).Abs(n.n), false)
}

// MAX gives a when a > b, else b: for floats, b when either is a NaN or both are zero.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func MAX(a, b V) V {
	if Gt(a, b).B() {
		return a
	}

	return b
}

// MIN gives a when a < b, else b: for floats, b when either is a NaN or both are zero.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func MIN(a, b V) V {
	if Lt(a, b).B() {
		return a
	}

	return b
}

// SQRT gives the square root of x: a NaN for a negative x.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func SQRT(x V) V {
	r := RealOfV(x)
	switch {
	case r.nan:
		return RealV(r)
	case r.f.Sign() < 0:
		return RealV(NaNReal(r.format))
	}

	if r.f.IsInf() || r.f.Sign() == 0 {
		return RealV(r)
	}

	return RealV(&Real{f: NewFloat().Sqrt(r.f), nan: false, format: KU, payload: 0})
}

// The rounding modes of an immediate: to nearest, down, up, toward zero; the bit that
// chooses the mode of MXCSR instead (which is to nearest here).
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
const (
	RoundNearest = 0
	RoundDown    = 1
	RoundUp      = 2
	RoundZero    = 3
	RoundMode    = 3
	RoundMXCSR   = 4
)

// The rounding modes of Arm that x86 has not: to nearest with ties away from zero, and to
// odd (an inexact result gets its lowest bit set).
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
const (
	RoundTieAway = 8
	RoundOdd     = 9
)

// RoundTo rounds x to an integer value in a rounding mode.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func RoundTo(x V, mode int) V {
	r := RealOfV(x)
	if r.nan || r.f.IsInf() {
		return RealV(r)
	}

	out := RoundFloat(r.f, mode)
	if out.Sign() == 0 && r.f.Signbit() {
		out.Neg(out)
	}

	return RealV(&Real{f: out, nan: false, format: r.format, payload: 0})
}

// RoundFloat rounds a finite float to an integer in a rounding mode.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func RoundFloat(f *big.Float, mode int) *big.Float {
	var (
		t, _ = f.Int(nil)
		tf   = NewFloat().SetInt(t)
	)

	switch mode {
	case RoundDown:
		if tf.Cmp(f) > 0 {
			tf.Sub(tf, NewFloat().SetInt64(1))
		}
	case RoundUp:
		if tf.Cmp(f) < 0 {
			tf.Add(tf, NewFloat().SetInt64(1))
		}
	case RoundZero:
	default:
		return RoundInt(f)
	}

	return tf
}

// ROUND rounds x to an integer value in the rounding mode of the immediate (to nearest
// when it has none or chooses MXCSR).
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func ROUND(args ...V) V {
	mode := RoundNearest
	if len(args) > 1 && args[1].Int()&RoundMXCSR == 0 {
		mode = args[1].Int() & RoundMode
	}

	return RoundTo(args[0], mode)
}

// FLOOR rounds x down to an integer value.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func FLOOR(x V) V {
	return RoundTo(x, RoundDown)
}

// CEIL rounds x up to an integer value.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func CEIL(x V) V {
	return RoundTo(x, RoundUp)
}

// POW gives x to the power y, for an integer y.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func POW(x, y V) V {
	var (
		r   = RealOfV(x)
		e   = Num(y)
		exp int64
	)

	if e.r != nil && (e.r.nan || !e.r.f.IsInt()) {
		return Math2(x, y, math.Pow)
	}

	if e.r != nil {
		exp, _ = RoundInt(e.r.f).Int64()
	} else {
		exp = e.n.Int64()
	}

	if r.nan {
		return RealV(r)
	}

	out := NewFloat().SetInt64(1)

	if !r.f.IsInf() && r.f.Cmp(NewFloat().SetInt64(Radix)) == 0 {
		out.SetMantExp(out, int(exp))

		return RealV(&Real{f: out, nan: false, format: KU, payload: 0})
	}

	base := NewFloat().Set(r.f)
	if exp < 0 {
		base.Quo(NewFloat().SetInt64(1), base)

		exp = -exp
	}

	for range exp {
		out.Mul(out, base)
	}

	return RealV(&Real{f: out, nan: false, format: KU, payload: 0})
}

// IsInf tells whether x is an infinity.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func IsInf(x V) V {
	r := RealOfV(x)

	return Bool(!r.nan && r.f.IsInf())
}

// IsNaN tells whether x is a NaN.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func IsNaN(x V) V {
	return Bool(RealOfV(x).nan)
}

// QNAN gives the quiet form of a NaN (a NaN becomes quiet when it is written).
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func QNAN(x V) V {
	r := RealOfV(x)
	if !r.nan {
		return RealV(NaNReal(r.format))
	}

	return RealV(r)
}

// QNaN gives the quiet form of a NaN.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func QNaN(x V) V {
	return QNAN(x)
}

// IS_DENORMAL tells whether x is a subnormal float.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func IS_DENORMAL(x V) V {
	if !x.IsStored() || !IsFloat(x.k) {
		return N(0)
	}

	var (
		l    = LayoutOf(x.k)
		u    = x.n.Uint64()
		e    = u >> (l.mant - 1) & (1<<l.exp - 1)
		frac = u & (1<<(l.mant-1) - 1)
	)

	return Bool(e == 0 && frac != 0)
}

// AsFloat gives x as an exact float of a format: a float rounded to it, an integer
// converted and rounded.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func AsFloat(x V, k Kind) V {
	r := RealOfV(x)

	return RealV(Rounded(r.WithFormat(k), k))
}

// FP16 gives x as a half-precision float.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func FP16(x V) V {
	return AsFloat(x, KF16)
}

// FP32 gives x as a single-precision float.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func FP32(x V) V {
	return AsFloat(x, KF32)
}

// FP64 gives x as a double-precision float.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func FP64(x V) V {
	return AsFloat(x, KF64)
}

// Make_fp32 gives a bfloat16 as a single-precision float.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func Make_fp32(x V) V {
	return AsFloat(x, KF32)
}

// Cast_FP32 gives the bits of x read as a single-precision float.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func Cast_FP32(x V) V {
	return Stored(IntOf(Num(x)), DwordBits, KF32)
}

// Cast_FP64 gives the bits of x read as a double-precision float.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func Cast_FP64(x V) V {
	return Stored(IntOf(Num(x)), QwordBits, KF64)
}

// AsInt gives x as a signed integer of w bits (its low bits).
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func AsInt(x V, w int) V {
	return SignExtend(Stored(IntOf(Num(x)), w, KU), w)
}

// Int8 gives x as a signed byte.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func Int8(x V) V {
	return AsInt(x, ByteBits)
}

// Int16 gives x as a signed word.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func Int16(x V) V {
	return AsInt(x, WordBits)
}

// Int32 gives x as a signed doubleword.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func Int32(x V) V {
	return AsInt(x, DwordBits)
}

// Int64 gives x as a signed quadword.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func Int64(x V) V {
	return AsInt(x, QwordBits)
}

// ReverseBits gives the w low bits of x in reverse order (x[0:31] of the pseudocode).
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func ReverseBits(x V, w int) V {
	var (
		in  = x.Bits(w)
		out = new(big.Int)
	)

	for i := range w {
		out.SetBit(out, w-1-i, in.Bit(i))
	}

	return Stored(out, w, KU)
}
