package internal

import (
	"math/big"
)

// The classes of an Arm float: zero, finite and not zero, infinity, quiet NaN,
// signaling NaN.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
const (
	FPClassZero = iota
	FPClassFinite
	FPClassInf
	FPClassQNaN
	FPClassSNaN
)

// The place of the quiet bit of a NaN below the top bit of the significand, and the sign
// of the comparison that FPMinMax wins: max or min.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
const (
	FPQuietBelow = 2
	FPWantMax    = 1
	FPWantMin    = -1
)

// The rounding modes of the pseudocode of Arm.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
const (
	FPRounding_TIEEVEN = RoundNearest
	FPRounding_POSINF  = RoundUp
	FPRounding_NEGINF  = RoundDown
	FPRounding_ZERO    = RoundZero
	FPRounding_TIEAWAY = RoundTieAway
	FPRounding_ODD     = RoundOdd
)

// ArmFloat is an unpacked Arm float: its bits, width and format, class, sign and value
// (exact; zero for a NaN or an infinity).
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
type ArmFloat struct {
	bits  *big.Int
	w     int
	k     Kind
	class int
	neg   bool
	f     *big.Float
}

// FPKindOf gives the float format of w bits: half, single or double precision.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func FPKindOf(w int) Kind {
	switch w {
	case WordBits:
		return KF16
	case QwordBits:
		return KF64
	}

	return KF32
}

// FPField gives bit i of FPCR as a truth value.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func FPField(fpcr V, i int) bool {
	return fpcr.Bits(ArmCtlBits).Bit(i) == 1
}

// FPRoundingMode gives the rounding mode of FPCR.RMode.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func FPRoundingMode(fpcr V) int {
	modes := []int{FPRounding_TIEEVEN, FPRounding_POSINF, FPRounding_NEGINF, FPRounding_ZERO}

	return modes[fpcr.Get(FPCRRMode+1, FPCRRMode).Int()]
}

// FlushToZero tells whether FPCR flushes the denormals of a format of w bits.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func FlushToZero(fpcr V, w int) bool {
	return FlushToZeroK(fpcr, FPKindOf(w))
}

// FlushToZeroK tells whether FPCR flushes the denormals of format k: FZ16 for half
// precision, FZ for the others (bfloat16 too).
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func FlushToZeroK(fpcr V, k Kind) bool {
	if k == KF16 {
		return FPField(fpcr, FPCRFZ16)
	}

	return FPField(fpcr, FPCRFZ)
}

// FPUnpack unpacks the bits of a float of their width, with the denormals flushed to zero
// when FPCR asks.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func FPUnpack(x, fpcr V) ArmFloat {
	return FPUnpackK(x, FPKindOf(x.w), fpcr)
}

// FPUnpackK unpacks the bits of a float of format k.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func FPUnpackK(x V, k Kind, fpcr V) ArmFloat {
	var (
		l    = LayoutOf(k)
		w    = KindBits(k)
		b    = x.Bits(w)
		frac = new(big.Int).And(b, Mask(l.mant-1))
		exp  = new(big.Int).And(new(big.Int).Rsh(b, uint(l.mant-1)), Mask(l.exp))
		a    = ArmFloat{
			bits: b, w: w, k: k, class: FPClassFinite, neg: b.Bit(w-1) == 1,
			f: NewFloat(),
		}
	)

	switch {
	case exp.Cmp(Mask(l.exp)) == 0:
		a.class = FPTopClass(frac, l)
	case exp.Sign() == 0 && (frac.Sign() == 0 || FlushToZeroK(fpcr, k)):
		a.class = FPClassZero
	default:
		a.f = DecodeReal(b, k).f
	}

	if a.class == FPClassZero && a.neg {
		a.f.Neg(a.f)
	}

	return a
}

// FPTopClass gives the class of a float whose exponent is all ones, of its fraction:
// infinity, quiet NaN or signaling NaN.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func FPTopClass(frac *big.Int, l Layout) int {
	switch {
	case frac.Sign() == 0:
		return FPClassInf
	case frac.Bit(FPQuietBit(l)) == 1:
		return FPClassQNaN
	}

	return FPClassSNaN
}

// FPQuietBit gives the place of the quiet bit of a NaN of layout l.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func FPQuietBit(l Layout) int {
	return l.mant - FPQuietBelow
}

// FPHasClass tells whether one of the floats is of the class.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func FPHasClass(class int, ops ...ArmFloat) bool {
	for _, a := range ops {
		if a.class == class {
			return true
		}
	}

	return false
}

// IsNaNClass tells whether the float is a NaN.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func (a ArmFloat) IsNaNClass() bool {
	return a.class == FPClassQNaN || a.class == FPClassSNaN
}

// FPDefaultNaN gives the default NaN of w bits: positive, quiet, no payload.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
//   - 2026-12-19 10:31: quantized matrices, Q1_0, SWAR decoders, var blocks
func FPDefaultNaN(w int) V {
	var (
		l = LayoutOf(FPKindOf(w))
		b = new(big.Int).Lsh(Mask(l.exp+1), uint(FPQuietBit(l)))
	)

	return Stored(b, w, KU)
}

// FPInfinity gives the infinity of the sign in w bits.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func FPInfinity(neg bool, w int) V {
	l := LayoutOf(FPKindOf(w))

	return FPSign(Stored(new(big.Int).Lsh(Mask(l.exp), uint(l.mant-1)), w, KU), neg)
}

// FPZero gives the zero of the sign in w bits.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func FPZero(sign V, w int) V {
	return FPSign(Zeros(w), sign.B())
}

// FPMaxNormal gives the largest finite float of the sign in w bits.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
//   - 2026-12-19 10:31: quantized matrices, Q1_0, SWAR decoders, var blocks
func FPMaxNormal(neg bool, w int) V {
	var (
		l = LayoutOf(FPKindOf(w))
		b = new(big.Int).Sub(new(big.Int).Lsh(Mask(l.exp), uint(l.mant-1)), big.NewInt(1))
	)

	return FPSign(Stored(b, w, KU), neg)
}

// FPSign gives the float with its sign bit set to neg.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func FPSign(x V, neg bool) V {
	return x.Set(x.w-1, x.w-1, Bool(neg))
}

// FPQuiet gives the NaN quiet, or the default NaN when FPCR.DN is set.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func FPQuiet(a ArmFloat, fpcr V) V {
	if FPField(fpcr, FPCRDN) {
		return FPDefaultNaN(a.w)
	}

	l := LayoutOf(a.k)

	return Stored(new(big.Int).SetBit(a.bits, FPQuietBit(l), 1), a.w, KU)
}

// FPProcessNaNs gives the NaN that an operation with these operands gives, and tells
// whether there is one: the first signaling NaN quieted, else the first quiet NaN.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func FPProcessNaNs(fpcr V, ops ...ArmFloat) (V, bool) {
	for _, class := range []int{FPClassSNaN, FPClassQNaN} {
		for _, a := range ops {
			if a.class == class {
				return FPQuiet(a, fpcr), true
			}
		}
	}

	return N(0), false
}

// FPRoundValue rounds an exact value to a float of w bits in a rounding mode, with the
// results below the smallest normal flushed to zero when FPCR asks.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func FPRoundValue(f *big.Float, w int, fpcr V, mode int) V {
	return FPRoundK(f, FPKindOf(w), fpcr, mode)
}

// FPRoundK rounds an exact value to a float of format k.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
//   - 2026-12-19 10:31: quantized matrices, Q1_0, SWAR decoders, var blocks
func FPRoundK(f *big.Float, k Kind, fpcr V, mode int) V {
	w := KindBits(k)
	if f.Sign() == 0 {
		return FPSign(Zeros(w), f.Signbit())
	}

	var (
		l    = LayoutOf(k)
		tiny = NewFloat().SetMantExp(NewFloat().SetInt64(1), l.emin)
	)

	if FlushToZeroK(fpcr, k) && NewFloat().Abs(f).Cmp(tiny) < 0 {
		return FPSign(Zeros(w), f.Signbit())
	}

	r := &Real{f: f, nan: false, format: k, payload: 0}

	return Stored(EncodeRealMode(r, k, w, mode), w, KU)
}

// FPExactZero gives the zero that an exact sum of zero takes: negative when rounding down.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func FPExactZero(fpcr V, w int) V {
	return FPSign(Zeros(w), FPRoundingMode(fpcr) == FPRounding_NEGINF)
}

// FPAdd gives a + b.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func FPAdd(a, b, fpcr V) V {
	return FPAddMode(a, b, fpcr, FPRoundingMode(fpcr))
}

// FPAddMode gives a + b rounded in a rounding mode.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func FPAddMode(a, b, fpcr V, mode int) V {
	x, y := FPUnpack(a, fpcr), FPUnpack(b, fpcr)
	if nan, ok := FPProcessNaNs(fpcr, x, y); ok {
		return nan
	}

	return FPAddOf(x, y, fpcr, mode)
}

// FPSub gives a - b; a NaN keeps its sign.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func FPSub(a, b, fpcr V) V {
	x, y := FPUnpack(a, fpcr), FPUnpack(b, fpcr)
	if nan, ok := FPProcessNaNs(fpcr, x, y); ok {
		return nan
	}

	return FPAddOf(x, y.Negated(), fpcr, FPRoundingMode(fpcr))
}

// Negated gives the float of the other sign.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func (a ArmFloat) Negated() ArmFloat {
	a.neg = !a.neg
	a.f = NewFloat().Neg(a.f)
	a.bits = new(big.Int).Xor(a.bits, new(big.Int).Lsh(big.NewInt(1), uint(a.w-1)))

	return a
}

// FPAddOf gives x + y of two floats that are not NaNs, rounded in a rounding mode.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func FPAddOf(x, y ArmFloat, fpcr V, mode int) V {
	switch {
	case x.class == FPClassInf && y.class == FPClassInf && x.neg != y.neg:
		return FPDefaultNaN(x.w)
	case x.class == FPClassInf:
		return FPInfinity(x.neg, x.w)
	case y.class == FPClassInf:
		return FPInfinity(y.neg, x.w)
	case x.class == FPClassZero && y.class == FPClassZero && x.neg == y.neg:
		return FPSign(Zeros(x.w), x.neg)
	}

	sum := NewFloat().Add(x.f, y.f)
	if sum.Sign() == 0 {
		return FPSign(Zeros(x.w), mode == FPRounding_NEGINF)
	}

	return FPRoundValue(sum, x.w, fpcr, mode)
}

// FPMul gives a * b.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func FPMul(a, b, fpcr V) V {
	return FPMulMode(a, b, fpcr, FPRoundingMode(fpcr))
}

// FPMulMode gives a * b rounded in a rounding mode.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func FPMulMode(a, b, fpcr V, mode int) V {
	x, y := FPUnpack(a, fpcr), FPUnpack(b, fpcr)
	if nan, ok := FPProcessNaNs(fpcr, x, y); ok {
		return nan
	}

	return FPMulOf(x, y, fpcr, mode)
}

// FPMulX gives a * b, with 2 of the sign of the product for infinity times zero.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func FPMulX(a, b, fpcr V) V {
	x, y := FPUnpack(a, fpcr), FPUnpack(b, fpcr)
	if nan, ok := FPProcessNaNs(fpcr, x, y); ok {
		return nan
	}

	if FPInfZero(x, y) {
		two := FPRoundValue(NewFloat().SetInt64(Radix), x.w, fpcr, RoundNearest)

		return FPSign(two, x.neg != y.neg)
	}

	return FPMulOf(x, y, fpcr, FPRoundingMode(fpcr))
}

// FPInfZero tells whether one float is an infinity and the other a zero.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func FPInfZero(x, y ArmFloat) bool {
	return x.class == FPClassInf && y.class == FPClassZero ||
		x.class == FPClassZero && y.class == FPClassInf
}

// FPMulOf gives x * y of two floats that are not NaNs, rounded in a rounding mode;
// infinity times zero gives the default NaN.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func FPMulOf(x, y ArmFloat, fpcr V, mode int) V {
	neg := x.neg != y.neg

	switch {
	case FPInfZero(x, y):
		return FPDefaultNaN(x.w)
	case x.class == FPClassInf || y.class == FPClassInf:
		return FPInfinity(neg, x.w)
	case x.class == FPClassZero || y.class == FPClassZero:
		return FPSign(Zeros(x.w), neg)
	}

	return FPRoundValue(NewFloat().Mul(x.f, y.f), x.w, fpcr, mode)
}

// FPDiv gives a / b.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func FPDiv(a, b, fpcr V) V {
	x, y := FPUnpack(a, fpcr), FPUnpack(b, fpcr)
	if nan, ok := FPProcessNaNs(fpcr, x, y); ok {
		return nan
	}

	neg := x.neg != y.neg

	switch {
	case x.class == FPClassInf && y.class == FPClassInf,
		x.class == FPClassZero && y.class == FPClassZero:
		return FPDefaultNaN(x.w)
	case x.class == FPClassInf || y.class == FPClassZero:
		return FPInfinity(neg, x.w)
	case x.class == FPClassZero || y.class == FPClassInf:
		return FPSign(Zeros(x.w), neg)
	}

	return FPRoundValue(NewFloat().Quo(x.f, y.f), x.w, fpcr, FPRoundingMode(fpcr))
}

// FPMulAdd gives addend + a*b, rounded once, in the width of the addend.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func FPMulAdd(addend, a, b, fpcr V) V {
	return FPMulAddOf(FPUnpack(addend, fpcr), FPUnpack(a, fpcr), FPUnpack(b, fpcr), fpcr)
}

// FPMulAddH gives addend + a*b for half-precision a and b and a single-precision addend.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func FPMulAddH(addend, a, b, fpcr V) V {
	return FPMulAdd(addend, a, b, fpcr)
}

// FPMulAddOf gives z + x*y, rounded once, in the width of z.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func FPMulAddOf(z, x, y ArmFloat, fpcr V) V {
	infZero := FPInfZero(x, y)

	nan, ok := FPProcessNaNs(fpcr, z, x, y)
	if z.class == FPClassQNaN && infZero {
		return FPDefaultNaN(z.w)
	}

	if ok {
		return FPConvertNaNTo(nan, z.w, fpcr)
	}

	if out, ok := FPMulAddSpecial(z, x, y); ok {
		return out
	}

	sum := NewFloat().Add(z.f, NewFloat().Mul(x.f, y.f))
	if sum.Sign() == 0 {
		return FPExactZero(fpcr, z.w)
	}

	return FPRoundValue(sum, z.w, fpcr, FPRoundingMode(fpcr))
}

// FPMulAddSpecial gives z + x*y of the operands that are not NaNs when it is an infinity,
// the default NaN or a zero of the sign of both terms, and tells whether it is.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func FPMulAddSpecial(z, x, y ArmFloat) (V, bool) {
	var (
		pneg = x.neg != y.neg
		pinf = FPHasClass(FPClassInf, x, y)
		zinf = z.class == FPClassInf
		zero = z.class == FPClassZero && FPHasClass(FPClassZero, x, y) && z.neg == pneg
	)

	switch {
	case FPInfZero(x, y) || zinf && pinf && z.neg != pneg:
		return FPDefaultNaN(z.w), true
	case zinf:
		return FPInfinity(z.neg, z.w), true
	case pinf:
		return FPInfinity(pneg, z.w), true
	case zero:
		return FPSign(Zeros(z.w), z.neg), true
	}

	return Zeros(z.w), false
}

// FPConvertNaNTo gives a NaN in w bits: the same NaN when it has that width, else with its
// sign and the top bits of its payload.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func FPConvertNaNTo(nan V, w int, fpcr V) V {
	if nan.w == w {
		return nan
	}

	return FPConvertNaN(FPUnpack(nan, fpcr), w, fpcr)
}

// FPConvertNaN gives the NaN in w bits, quiet, with its sign and the top bits of its
// payload, or the default NaN when FPCR.DN is set.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func FPConvertNaN(a ArmFloat, w int, fpcr V) V {
	return FPConvertNaNK(a, FPKindOf(w), fpcr)
}

// FPConvertNaNK gives the NaN in format k.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func FPConvertNaNK(a ArmFloat, k Kind, fpcr V) V {
	w := KindBits(k)
	if FPField(fpcr, FPCRDN) {
		return FPDefaultNaN(w)
	}

	var (
		from    = LayoutOf(a.k)
		to      = LayoutOf(k)
		payload = new(big.Int).And(a.bits, Mask(from.mant-1))
	)

	if d := from.mant - to.mant; d > 0 {
		payload.Rsh(payload, uint(d))
	} else {
		payload.Lsh(payload, uint(-d))
	}

	out := new(big.Int).Or(new(big.Int).Lsh(Mask(to.exp), uint(to.mant-1)), payload)
	out.SetBit(out, FPQuietBit(to), 1)

	return FPSign(Stored(out, w, KU), a.neg)
}

// FPMax gives the larger of a and b, FPMin the smaller; +0 is larger than -0.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func FPMax(a, b, fpcr V) V {
	return FPMinMax(FPUnpack(a, fpcr), FPUnpack(b, fpcr), FPWantMax, fpcr)
}

// FPMin gives the smaller of a and b.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func FPMin(a, b, fpcr V) V {
	return FPMinMax(FPUnpack(a, fpcr), FPUnpack(b, fpcr), FPWantMin, fpcr)
}

// FPMaxNum gives the larger of a and b, or the number when the other is a quiet NaN.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func FPMaxNum(a, b, fpcr V) V {
	return FPMinMaxNum(a, b, FPWantMax, fpcr)
}

// FPMinNum gives the smaller of a and b, or the number when the other is a quiet NaN.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func FPMinNum(a, b, fpcr V) V {
	return FPMinMaxNum(a, b, FPWantMin, fpcr)
}

// FPMinMaxNum gives the larger (want FPWantMax) or smaller (FPWantMin) of a and b, a quiet
// NaN against a number read as the infinity that loses.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func FPMinMaxNum(a, b V, want int, fpcr V) V {
	x, y := FPUnpack(a, fpcr), FPUnpack(b, fpcr)

	switch {
	case x.class == FPClassQNaN && !y.IsNaNClass():
		x = FPUnpack(FPInfinity(want > 0, x.w), fpcr)
	case y.class == FPClassQNaN && !x.IsNaNClass():
		y = FPUnpack(FPInfinity(want > 0, y.w), fpcr)
	}

	return FPMinMax(x, y, want, fpcr)
}

// FPMinMax gives the larger (want FPWantMax) or smaller (FPWantMin) of x and y.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func FPMinMax(x, y ArmFloat, want int, fpcr V) V {
	if nan, ok := FPProcessNaNs(fpcr, x, y); ok {
		return nan
	}

	if x.class == FPClassZero && y.class == FPClassZero {
		neg := x.neg && y.neg
		if want < 0 {
			neg = x.neg || y.neg
		}

		return FPSign(Zeros(x.w), neg)
	}

	pick := y
	if FPCompareValue(x, y)*want > 0 {
		pick = x
	}

	switch pick.class {
	case FPClassInf:
		return FPInfinity(pick.neg, x.w)
	case FPClassZero:
		return FPSign(Zeros(x.w), pick.neg)
	}

	return FPRoundValue(pick.f, x.w, fpcr, FPRoundingMode(fpcr))
}

// FPCompareValue compares two floats that are not NaNs: -1, 0 or +1.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func FPCompareValue(x, y ArmFloat) int {
	rank := func(a ArmFloat) int {
		switch {
		case a.class == FPClassInf && a.neg:
			return -1
		case a.class == FPClassInf:
			return 1
		}

		return 0
	}

	if rx, ry := rank(x), rank(y); rx != 0 || ry != 0 {
		return rx - ry
	}

	return x.f.Cmp(y.f)
}

// FPAbs gives the float with its sign bit clear.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func FPAbs(a V, _ ...V) V {
	return FPSign(a, false)
}

// FPNeg gives the float with its sign bit inverted.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func FPNeg(a V, _ ...V) V {
	return FPSign(a, a.Bits(a.w).Bit(a.w-1) == 0)
}

// FPSqrt gives the square root.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func FPSqrt(a, fpcr V) V {
	x := FPUnpack(a, fpcr)
	if nan, ok := FPProcessNaNs(fpcr, x); ok {
		return nan
	}

	switch {
	case x.class == FPClassZero:
		return FPSign(Zeros(x.w), x.neg)
	case x.neg:
		return FPDefaultNaN(x.w)
	case x.class == FPClassInf:
		return FPInfinity(false, x.w)
	}

	return FPRoundValue(NewFloat().Sqrt(x.f), x.w, fpcr, FPRoundingMode(fpcr))
}

// FPCompareEQ tells whether a equals b; a NaN equals nothing.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func FPCompareEQ(a, b, fpcr V) bool {
	c, ok := FPCompareOf(a, b, fpcr)

	return ok && c == 0
}

// FPCompareGE tells whether a >= b.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func FPCompareGE(a, b, fpcr V) bool {
	c, ok := FPCompareOf(a, b, fpcr)

	return ok && c >= 0
}

// FPCompareGT tells whether a > b.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func FPCompareGT(a, b, fpcr V) bool {
	c, ok := FPCompareOf(a, b, fpcr)

	return ok && c > 0
}

// FPCompareOf compares a and b, and tells whether neither is a NaN.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func FPCompareOf(a, b, fpcr V) (int, bool) {
	x, y := FPUnpack(a, fpcr), FPUnpack(b, fpcr)
	if x.IsNaNClass() || y.IsNaNClass() {
		return 0, false
	}

	return FPCompareValue(x, y), true
}

// FPRoundInt rounds the float to an integral float in a rounding mode.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func FPRoundInt(a, fpcr V, mode int, _ bool) V {
	x := FPUnpack(a, fpcr)
	if nan, ok := FPProcessNaNs(fpcr, x); ok {
		return nan
	}

	switch x.class {
	case FPClassInf:
		return FPInfinity(x.neg, x.w)
	case FPClassZero:
		return FPSign(Zeros(x.w), x.neg)
	}

	r := RoundSigned(x.f, mode)
	if r.Sign() == 0 {
		return FPSign(Zeros(x.w), x.neg)
	}

	return FPRoundValue(r, x.w, fpcr, RoundNearest)
}

// FPRoundIntN rounds the float to an integral float that fits a signed integer of n bits;
// a NaN, an infinity or a value out of range gives -2^(n-1).
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
//   - 2026-12-19 10:31: quantized matrices, Q1_0, SWAR decoders, var blocks
func FPRoundIntN(a, fpcr V, mode, n int) V {
	var (
		x   = FPUnpack(a, fpcr)
		low = NewFloat().Neg(NewFloat().SetMantExp(NewFloat().SetInt64(1), n-1))
	)

	if x.IsNaNClass() || x.class == FPClassInf {
		return FPRoundValue(low, x.w, fpcr, RoundNearest)
	}

	if x.class == FPClassZero {
		return FPSign(Zeros(x.w), x.neg)
	}

	r := RoundSigned(x.f, mode)
	if r.Cmp(low) < 0 || r.Cmp(NewFloat().Neg(low)) >= 0 {
		return FPRoundValue(low, x.w, fpcr, RoundNearest)
	}

	if r.Sign() == 0 {
		return FPSign(Zeros(x.w), x.neg)
	}

	return FPRoundValue(r, x.w, fpcr, RoundNearest)
}

// RoundSigned rounds a value to an integer in a rounding mode.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
//   - 2026-12-19 10:31: quantized matrices, Q1_0, SWAR decoders, var blocks
func RoundSigned(f *big.Float, mode int) *big.Float {
	var (
		neg = f.Signbit()
		r   = RoundIntMode(NewFloat().Abs(f), mode, neg)
	)

	if neg {
		r.Neg(r)
	}

	return r
}

// FPToFixed gives the float times 2^fbits as an integer of w bits, rounded in a rounding
// mode and saturated, unsigned or signed; a NaN gives 0.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
//
//nolint:revive // the arguments of FPToFixed of the pseudocode
func FPToFixed(a V, fbits int, unsigned bool, fpcr V, mode, w int) V {
	x := FPUnpack(a, fpcr)

	var v *big.Int

	switch x.class {
	case FPClassQNaN, FPClassSNaN:
		return Zeros(w)
	case FPClassInf:
		v = new(big.Int).Lsh(big.NewInt(1), uint(w+1))
		if x.neg {
			v.Neg(v)
		}
	default:
		v, _ = RoundSigned(NewFloat().SetMantExp(x.f, fbits), mode).Int(nil)
	}

	out, _ := SatQ(IntV(v, v.Sign() < 0), w, unsigned)

	return out
}

// FixedToFP gives the integer of the bits, unsigned or signed, divided by 2^fbits, as a
// float of w bits rounded in a rounding mode.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
//
//nolint:revive // the arguments of FixedToFP of the pseudocode
func FixedToFP(a V, fbits int, unsigned bool, fpcr V, mode, w int) V {
	v := NewFloat().SetInt(IntOf(ArmInt(a, unsigned)))
	if v.Sign() == 0 {
		return Zeros(w)
	}

	return FPRoundValue(NewFloat().SetMantExp(v, -fbits), w, fpcr, mode)
}

// FPConvert converts the float to a float of w bits, rounded by FPCR.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func FPConvert(a, fpcr V, w int) V {
	return FPConvertK(FPUnpack(a, fpcr), FPKindOf(w), fpcr, FPRoundingMode(fpcr))
}

// FPConvertMode converts the float to a float of w bits in a rounding mode.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func FPConvertMode(a, fpcr V, mode, w int) V {
	return FPConvertK(FPUnpack(a, fpcr), FPKindOf(w), fpcr, mode)
}

// FPConvertBF converts a single-precision float to bfloat16, rounded by FPCR.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func FPConvertBF(a, fpcr V, _ ...int) V {
	return FPConvertK(FPUnpack(a, fpcr), KBF16, fpcr, FPRoundingMode(fpcr))
}

// FPConvertK converts an unpacked float to format k in a rounding mode.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func FPConvertK(x ArmFloat, k Kind, fpcr V, mode int) V {
	w := KindBits(k)

	switch x.class {
	case FPClassQNaN, FPClassSNaN:
		return FPConvertNaNK(x, k, fpcr)
	case FPClassInf:
		l := LayoutOf(k)

		return FPSign(Stored(new(big.Int).Lsh(Mask(l.exp), uint(l.mant-1)), w, KU), x.neg)
	case FPClassZero:
		return FPSign(Zeros(w), x.neg)
	}

	return FPRoundK(x.f, k, fpcr, mode)
}
