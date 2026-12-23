package internal

import (
	"math/big"
)

// The steps of the estimates of Arm: the 9-bit estimate of 1/a for a 9-bit a, and the
// limits of the estimates.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
const (
	EstBits      = 9
	EstLow       = 256
	EstHigh      = 512
	EstRecipNum  = 1 << 19
	EstRSqrtNum  = 1 << 28
	EstRSqrtLow  = 128
	EstFracBits  = 52
	EstFracTop   = 44
	EstFracDrop  = 8
	EstThreeHalf = 3
	EstTopBits   = 2
	EstTwoBits   = 2
	EstRSqrtDiv  = 2
)

// The parts of the float formats that the estimates use: the bits of the fraction, the
// exponent bias doubled less one (recip) and the exponent bias tripled less one (rsqrt).
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
const (
	EstRecipBias16  = 29
	EstRecipBias32  = 253
	EstRecipBias64  = 2045
	EstRSqrtBias16  = 44
	EstRSqrtBias32  = 380
	EstRSqrtBias64  = 3068
	EstTinyRecip16  = -16
	EstTinyRecip32  = -128
	EstTinyRecip64  = -1024
	EstHugeRecip16  = 14
	EstHugeRecip32  = 126
	EstHugeRecip64  = 1022
	EstUnsignedBits = 32
)

// RecipEstimate gives the 9-bit estimate of 1/a for a in [256, 512): a is 0.5 <= a < 1
// in steps of 1/512.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func RecipEstimate(a int) int {
	a = a*Radix + 1
	b := EstRecipNum / a

	return (b + 1) / Radix
}

// RecipSqrtEstimate gives the 9-bit estimate of 1/sqrt(a) for a in [128, 512): below 256
// a is 0.25 <= a < 0.5 in steps of 1/512, else 0.5 <= a < 1 in steps of 1/256.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func RecipSqrtEstimate(a int) int {
	if a < EstLow {
		a = a*Radix + 1
	} else {
		a = (a>>1)<<1 + 1
		a *= Radix
	}

	b := EstHigh
	for a*(b+1)*(b+1) < EstRSqrtNum {
		b++
	}

	return (b + 1) / Radix
}

// UnsignedRecipEstimate gives the estimate of 1/x of an unsigned fixed-point x in
// [0.5, 1): URECPE.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func UnsignedRecipEstimate(x V) V {
	if x.Bits(x.w).Bit(x.w-1) == 0 {
		return Ones(x.w)
	}

	e := RecipEstimate(Slice(x, x.w-1, x.w-EstBits).Int())

	return Concat(Stored(big.NewInt(int64(e)), EstBits, KU), Zeros(x.w-EstBits))
}

// UnsignedRSqrtEstimate gives the estimate of 1/sqrt(x) of an unsigned fixed-point x in
// [0.25, 1): URSQRTE.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func UnsignedRSqrtEstimate(x V) V {
	if Slice(x, x.w-1, x.w-EstTopBits).Int() == 0 {
		return Ones(x.w)
	}

	e := RecipSqrtEstimate(Slice(x, x.w-1, x.w-EstBits).Int())

	return Concat(Stored(big.NewInt(int64(e)), EstBits, KU), Zeros(x.w-EstBits))
}

// EstFraction gives the fraction of a float, left-aligned in 52 bits, and its biased
// exponent.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func EstFraction(x ArmFloat) (*big.Int, int) {
	var (
		l    = LayoutOf(x.k)
		frac = new(big.Int).And(x.bits, Mask(l.mant-1))
		exp  = new(big.Int).Rsh(x.bits, uint(l.mant-1))
	)

	exp.And(exp, Mask(l.exp))

	return frac.Lsh(frac, uint(EstFracBits-l.mant+1)), int(exp.Int64())
}

// EstOverflows tells whether 1/x of a tiny x overflows to infinity, not to the largest
// finite float, in the rounding mode of FPCR.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func EstOverflows(neg bool, fpcr V) bool {
	switch FPRoundingMode(fpcr) {
	case FPRounding_POSINF:
		return !neg
	case FPRounding_NEGINF:
		return neg
	case FPRounding_ZERO:
		return false
	}

	return true
}

// FPRecipEstimate gives the estimate of 1/x: FRECPE.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func FPRecipEstimate(a, fpcr V) V {
	x := FPUnpack(a, fpcr)
	if nan, ok := FPProcessNaNs(fpcr, x); ok {
		return nan
	}

	if out, ok := FPRecipSpecial(x, fpcr); ok {
		return out
	}

	_, _, bias := EstRecipLimits(x.w)

	frac, exp := EstFraction(x)
	if exp == 0 {
		if frac.Bit(EstFracBits-1) == 0 {
			exp = -1

			frac.Lsh(frac, EstTwoBits)
		} else {
			frac.Lsh(frac, 1)
		}

		frac.And(frac, Mask(EstFracBits))
	}

	var (
		scaled = int(new(big.Int).Rsh(frac, EstFracTop).Int64()) | EstLow
		est    = big.NewInt(int64(RecipEstimate(scaled) & (EstLow - 1)))
		rexp   = bias - exp
	)

	out := new(big.Int).Lsh(est, EstFracTop)

	switch rexp {
	case 0:
		out.SetBit(out, EstFracBits, 1)
		out.Rsh(out, 1)
	case -1:
		out.SetBit(out, EstFracBits, 1)
		out.Rsh(out, EstTwoBits)

		rexp = 0
	}

	return EstPack(x, rexp, out)
}

// FPRecipSpecial gives 1/x of an infinity, a zero, a float so tiny that 1/x overflows and
// a float so huge that 1/x flushes to zero, and tells whether x is one of them.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func FPRecipSpecial(x ArmFloat, fpcr V) (V, bool) {
	var (
		tiny, huge, _ = EstRecipLimits(x.w)
		mag           = NewFloat().Abs(x.f)
		one           = NewFloat().SetInt64(1)
	)

	switch {
	case x.class == FPClassInf:
		return FPSign(Zeros(x.w), x.neg), true
	case x.class == FPClassZero:
		return FPInfinity(x.neg, x.w), true
	case mag.Cmp(NewFloat().SetMantExp(one, tiny)) < 0:
		if EstOverflows(x.neg, fpcr) {
			return FPInfinity(x.neg, x.w), true
		}

		return FPMaxNormal(x.neg, x.w), true
	case FlushToZero(fpcr, x.w) && mag.Cmp(NewFloat().SetMantExp(one, huge)) >= 0:
		return FPSign(Zeros(x.w), x.neg), true
	}

	return Zeros(x.w), false
}

// EstRecipLimits gives, for a float of w bits, the exponent below which 1/x overflows,
// the exponent at and above which 1/x flushes to zero, and the bias of the result.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func EstRecipLimits(w int) (int, int, int) {
	switch w {
	case WordBits:
		return EstTinyRecip16, EstHugeRecip16, EstRecipBias16
	case QwordBits:
		return EstTinyRecip64, EstHugeRecip64, EstRecipBias64
	}

	return EstTinyRecip32, EstHugeRecip32, EstRecipBias32
}

// EstPack gives a float of the sign and width of x, of a biased exponent and a fraction
// left-aligned in 52 bits.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func EstPack(x ArmFloat, exp int, frac *big.Int) V {
	var (
		l   = LayoutOf(x.k)
		bex = new(big.Int).And(big.NewInt(int64(exp)), Mask(l.exp))
		out = new(big.Int).Lsh(bex, uint(l.mant-1))
	)

	out.Or(out, new(big.Int).Rsh(frac, uint(EstFracBits-l.mant+1)))

	return FPSign(Stored(out, x.w, KU), x.neg)
}

// FPRSqrtEstimate gives the estimate of 1/sqrt(x): FRSQRTE.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func FPRSqrtEstimate(a, fpcr V) V {
	x := FPUnpack(a, fpcr)
	if nan, ok := FPProcessNaNs(fpcr, x); ok {
		return nan
	}

	switch {
	case x.class == FPClassZero:
		return FPInfinity(x.neg, x.w)
	case x.neg:
		return FPDefaultNaN(x.w)
	case x.class == FPClassInf:
		return Zeros(x.w)
	}

	frac, exp := EstFraction(x)
	if exp == 0 {
		for frac.Bit(EstFracBits-1) == 0 {
			frac.Lsh(frac, 1)

			exp--
		}

		frac.Lsh(frac, 1)
		frac.And(frac, Mask(EstFracBits))
	}

	scaled := int(new(big.Int).Rsh(frac, EstFracTop).Int64()) | EstLow
	if exp&1 == 1 {
		scaled = int(new(big.Int).Rsh(frac, EstFracTop+1).Int64()) | EstRSqrtLow
	}

	var (
		est  = big.NewInt(int64(RecipSqrtEstimate(scaled) & (EstLow - 1)))
		rexp = DivFloor(EstRSqrtBias(x.w)-exp, Radix)
	)

	return EstPack(x, rexp, new(big.Int).Lsh(est, EstFracTop))
}

// EstRSqrtBias gives the bias of the result of FRSQRTE for a float of w bits.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func EstRSqrtBias(w int) int {
	switch w {
	case WordBits:
		return EstRSqrtBias16
	case QwordBits:
		return EstRSqrtBias64
	}

	return EstRSqrtBias32
}

// FPRecipStepFused gives 2 - a*b, rounded once: FRECPS.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func FPRecipStepFused(a, b, fpcr V) V {
	return FPStepFused(a, b, fpcr, 1)
}

// FPRSqrtStepFused gives (3 - a*b)/2, rounded once: FRSQRTS.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func FPRSqrtStepFused(a, b, fpcr V) V {
	return FPStepFused(a, b, fpcr, EstRSqrtDiv)
}

// FPStepFused gives (2 - a*b) or (3 - a*b)/2 when div is 2; infinity times zero gives 2
// or 1.5.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func FPStepFused(a, b, fpcr V, div int64) V {
	x, y := FPUnpack(FPNeg(a), fpcr), FPUnpack(b, fpcr)
	if nan, ok := FPProcessNaNs(fpcr, x, y); ok {
		return nan
	}

	var (
		base = NewFloat().SetInt64(2 + div - 1)
		two  = NewFloat().Quo(base, NewFloat().SetInt64(div))
	)

	switch {
	case x.class == FPClassInf && y.class == FPClassZero,
		x.class == FPClassZero && y.class == FPClassInf:
		return FPRoundValue(two, x.w, fpcr, RoundNearest)
	case x.class == FPClassInf || y.class == FPClassInf:
		return FPInfinity(x.neg != y.neg, x.w)
	}

	sum := NewFloat().Add(base, NewFloat().Mul(x.f, y.f))
	sum.Quo(sum, NewFloat().SetInt64(div))

	if sum.Sign() == 0 {
		return FPExactZero(fpcr, x.w)
	}

	return FPRoundValue(sum, x.w, fpcr, FPRoundingMode(fpcr))
}

// FPRecpX gives the float with its exponent inverted and no fraction: FRECPX.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func FPRecpX(a, fpcr V) V {
	x := FPUnpack(a, fpcr)
	if nan, ok := FPProcessNaNs(fpcr, x); ok {
		return nan
	}

	var (
		l   = LayoutOf(x.k)
		exp = new(big.Int).And(new(big.Int).Rsh(x.bits, uint(l.mant-1)), Mask(l.exp))
	)

	if exp.Sign() == 0 {
		exp = new(big.Int).Sub(Mask(l.exp), big.NewInt(1))
	} else {
		exp.Xor(exp, Mask(l.exp))
	}

	return FPSign(Stored(exp.Lsh(exp, uint(l.mant-1)), x.w, KU), x.neg)
}
