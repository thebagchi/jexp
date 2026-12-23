package internal

import (
	"math"
	"math/big"
)

// Real is an exact float of the pseudocode: a value (with infinities) or a NaN, and the
// format that it came from or goes to (KU when it has none). A NaN has the sign of f (a
// zero) and its payload: the bits of its fraction from the top bit (the quiet bit) down.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
type Real struct {
	f       *big.Float
	nan     bool
	format  Kind
	payload uint64
}

// QuietBit is the quiet bit of the payload of a NaN.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
const (
	QuietBit = 1 << 63
)

// IsQuiet tells whether a NaN is quiet.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func (r *Real) IsQuiet() bool {
	return r.payload&QuietBit != 0
}

// WithFormat gives the float with another format.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func (r *Real) WithFormat(k Kind) *Real {
	return &Real{f: r.f, nan: r.nan, format: k, payload: r.payload}
}

// Prec is the precision of the exact floats: sums and products of the floats of the
// pseudocode keep all their bits.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
const (
	Prec = 4096
)

// NewFloat gives a new big.Float of the exact precision.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func NewFloat() *big.Float {
	return new(big.Float).SetPrec(Prec).SetMode(big.ToNearestEven)
}

// RealOf gives the exact float of a Go float64.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func RealOf(x float64, format Kind) *Real {
	if math.IsNaN(x) {
		return NaNReal(format)
	}

	return &Real{f: NewFloat().SetFloat64(x), nan: false, format: format, payload: 0}
}

// NaNReal gives the default NaN of x86: negative and quiet, with no other payload.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func NaNReal(format Kind) *Real {
	f := NewFloat()

	return &Real{f: f.Neg(f), nan: true, format: format, payload: QuietBit}
}

// Int64 gives the float rounded toward zero, for an index.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func (r *Real) Int64() int64 {
	if r.nan || r.f.IsInf() {
		return 0
	}

	n, _ := r.f.Int64()

	return n
}

// Layout is the layout of a float format: the bits of the significand (with the hidden
// bit), the bits of the exponent, and the smallest normal exponent.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
type Layout struct {
	mant int
	exp  int
	emin int
}

// The bits of the significand (with the hidden bit) and of the exponent of the float
// formats, and the smallest normal exponents; MaxExpMask masks the widest exponent; the
// radix of the floats, and one half.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
const (
	F16Mant    = 11
	F16Exp     = 5
	F16Emin    = -14
	BF16Mant   = 8
	F32Mant    = 24
	F32Exp     = 8
	F32Emin    = -126
	F64Mant    = 53
	F64Exp     = 11
	F64Emin    = -1022
	MaxExpMask = 1<<F64Exp - 1
	Radix      = 2
	Half       = 0.5
)

// Frac gives the bits of the fraction: the significand without the hidden bit.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func (l Layout) Frac() int {
	return l.mant - 1
}

// LayoutOf gives the layout of a float format.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func LayoutOf(k Kind) Layout {
	switch k {
	case KF16:
		return Layout{mant: F16Mant, exp: F16Exp, emin: F16Emin}
	case KBF16:
		return Layout{mant: BF16Mant, exp: F32Exp, emin: F32Emin}
	case KF64:
		return Layout{mant: F64Mant, exp: F64Exp, emin: F64Emin}
	case KU, KS8, KS16, KS32, KS64, KF32:
	}

	return Layout{mant: F32Mant, exp: F32Exp, emin: F32Emin}
}

// DecodeReal gives the exact float of the bits of format k.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func DecodeReal(bits *big.Int, k Kind) *Real {
	var (
		l    = LayoutOf(k)
		u    = bits.Uint64()
		frac = u & (1<<(l.mant-1) - 1)
		e    = int(u>>(l.mant-1)&MaxExpMask) & (1<<l.exp - 1)
		neg  = u>>(l.mant-1+l.exp)&1 == 1
		f    = NewFloat()
	)

	switch {
	case e == 1<<l.exp-1 && frac != 0:
		if neg {
			f.Neg(f)
		}

		return &Real{
			f:       f,
			nan:     true,
			format:  k,
			payload: frac << (QwordBits - (l.mant - 1)),
		}
	case e == 1<<l.exp-1:
		f.SetInf(neg)

		return &Real{f: f, nan: false, format: k, payload: 0}
	case e == 0:
		f.SetMantExp(NewFloat().SetUint64(frac), l.emin-(l.mant-1))
	default:
		f.SetMantExp(NewFloat().SetUint64(frac|1<<(l.mant-1)), e-(l.mant-1)+l.emin-1)
	}

	if neg {
		f.Neg(f)
	}

	return &Real{f: f, nan: false, format: k, payload: 0}
}

// EncodeReal rounds the float to format k (to nearest, ties to even, with subnormals) and
// gives its bits; a format of another width than w writes the float as an integer.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func EncodeReal(r *Real, k Kind, w int) *big.Int {
	return EncodeRealMode(r, k, w, RoundNearest)
}

// EncodeRealMode rounds the float to format k in a rounding mode (RoundNearest,
// RoundDown, RoundUp, RoundZero) and gives its bits.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func EncodeRealMode(r *Real, k Kind, w, mode int) *big.Int {
	if !IsFloat(k) || KindBits(k) != w {
		return EncodeInt(r, w)
	}

	var (
		l    = LayoutOf(k)
		sign = uint64(0)
	)

	if r.f.Signbit() {
		sign = 1 << (l.mant - 1 + l.exp)
	}

	if r.nan || r.f.IsInf() || r.f.Sign() == 0 {
		return EncodeSpecial(r, l, sign)
	}

	return EncodeFinite(r, l, sign, mode)
}

// EncodeInt writes the float as an integer of w bits: rounded to nearest, a NaN or an
// infinity as zero.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func EncodeInt(r *Real, w int) *big.Int {
	if r.nan || r.f.IsInf() {
		return new(big.Int)
	}

	n, _ := RoundInt(r.f).Int(nil)

	return n.And(n, Mask(w))
}

// EncodeSpecial gives the bits of a NaN, an infinity or a zero of layout l and sign bit
// sign.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func EncodeSpecial(r *Real, l Layout, sign uint64) *big.Int {
	top := uint64(1)<<l.exp - 1

	switch {
	case r.nan:
		// A NaN keeps the top bits of its payload and becomes quiet.
		frac := r.payload>>(QwordBits-l.Frac()) | 1<<(l.Frac()-1)

		return new(big.Int).SetUint64(sign | top<<(l.mant-1) | frac)
	case r.f.IsInf():
		return new(big.Int).SetUint64(sign | top<<(l.mant-1))
	}

	return new(big.Int).SetUint64(sign)
}

// EncodeFinite rounds a finite float that is not zero to layout l in a rounding mode and
// gives its bits, with the sign bit sign.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func EncodeFinite(r *Real, l Layout, sign uint64, mode int) *big.Int {
	// The significand of the rounded value in units of the smallest subnormal step.
	var (
		top     = uint64(1)<<l.exp - 1
		quantum = l.emin - (l.mant - 1)
		e       = r.f.MantExp(nil) - 1
		shift   = max(e-(l.mant-1), quantum)
		scaled  = NewFloat().Abs(r.f)
	)

	scaled.SetMantExp(scaled, -shift)

	neg := r.f.Signbit()

	m, _ := RoundIntMode(scaled, mode, neg).Int(nil)
	if m.BitLen() > l.mant {
		m.Rsh(m, 1)

		shift++
	}

	mant := m.Uint64()
	if mant < 1<<(l.mant-1) {
		return new(big.Int).SetUint64(sign | mant)
	}

	biased := uint64(max(shift-quantum, 0)) + 1
	if biased >= top {
		// An overflow gives infinity, or the largest float when the mode rounds toward
		// zero from it.
		if mode == RoundNearest || mode == RoundTieAway || Away(mode, neg) {
			return new(big.Int).SetUint64(sign | top<<(l.mant-1))
		}

		return new(big.Int).SetUint64(sign | (top-1)<<(l.mant-1) | 1<<(l.mant-1) - 1)
	}

	return new(big.Int).SetUint64(sign | biased<<(l.mant-1) | mant&(1<<(l.mant-1)-1))
}

// Away tells whether a rounding mode rounds the magnitude of a float of sign neg away from
// zero.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func Away(mode int, neg bool) bool {
	return mode == RoundUp && !neg || mode == RoundDown && neg
}

// RoundIntMode rounds the magnitude f of a float of sign neg to an integer in a
// rounding mode.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func RoundIntMode(f *big.Float, mode int, neg bool) *big.Float {
	switch mode {
	case RoundNearest:
		return RoundInt(f)
	case RoundTieAway:
		half := NewFloat().Add(f, NewFloat().SetFloat64(Half))
		t, _ := half.Int(nil)

		return NewFloat().SetInt(t)
	}

	t, _ := f.Int(nil)
	tf := NewFloat().SetInt(t)

	if mode == RoundOdd {
		if tf.Cmp(f) != 0 {
			t.SetBit(t, 0, 1)
		}

		return NewFloat().SetInt(t)
	}

	if away := Away(mode, neg); away && tf.Cmp(f) != 0 {
		tf.Add(tf, NewFloat().SetInt64(1))
	}

	return tf
}

// RoundInt rounds the float to an integer, ties to even.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func RoundInt(f *big.Float) *big.Float {
	var (
		t, _ = f.Int(nil)
		tf   = NewFloat().SetInt(t)
		diff = NewFloat().Sub(f, tf)
		half = NewFloat().SetFloat64(Half)
	)

	diff.Abs(diff)

	c := diff.Cmp(half)
	if c > 0 || c == 0 && t.Bit(0) == 1 {
		if f.Sign() < 0 {
			t.Sub(t, big.NewInt(1))
		} else {
			t.Add(t, big.NewInt(1))
		}
	}

	return NewFloat().SetInt(t)
}

// RealOfV gives the exact float of a number: a float as it is, an integer converted.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func RealOfV(x V) *Real {
	x = Num(x)
	if x.r != nil {
		return x.r
	}

	return &Real{f: NewFloat().SetInt(x.n), nan: false, format: KU, payload: 0}
}

// Rounded gives the float rounded to its format (or to the format k when it has none),
// as an exact float: the value that the hardware keeps after an operation.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func Rounded(r *Real, k Kind) *Real {
	format := r.format
	if format == KU {
		format = k
	}

	if r.nan || !IsFloat(format) {
		return r
	}

	return DecodeReal(EncodeReal(r, format, KindBits(format)), format)
}

// Float gives the exact value of a decimal constant of the pseudocode (1.0, 0.5).
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func Float(s string) V {
	f, ok := NewFloat().SetString(s)
	if !ok {
		return RealV(NaNReal(KU))
	}

	return RealV(&Real{f: f, nan: false, format: KU, payload: 0})
}
