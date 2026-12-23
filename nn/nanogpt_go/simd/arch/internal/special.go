package internal

import (
	"math"
	"math/big"
	"math/bits"
)

// MXCSR gives the control and status register of SSE: its default value, as the Go
// equivalents do not change it.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func MXCSR() V {
	return Stored(big.NewInt(MXCSRDefault), DwordBits, KU)
}

// The bits of the fields of MXCSR: denormals are zero, and flush to zero.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
const (
	MXCSRDAZ = 6
	MXCSRFZ  = 15
)

// FieldDAZ gives the field DAZ of MXCSR.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func FieldDAZ(x V) V {
	return x.Bit(MXCSRDAZ)
}

// FieldFZ gives the field FZ of MXCSR.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func FieldFZ(x V) V {
	return x.Bit(MXCSRFZ)
}

// FloatKindOf gives the format of the float that x holds: its kind when that is a float
// format, else the usual format of its width.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func FloatKindOf(x V) Kind {
	if x.IsStored() && IsFloat(x.k) && KindBits(x.k) <= x.w {
		return x.k
	}

	if x.r != nil && IsFloat(x.r.format) {
		return x.r.format
	}

	if k := FloatKindFor(KU, x.w); k != KU {
		return k
	}

	return KF32
}

// FloatBits gives the bits of the float that x holds, its format and the layout.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func FloatBits(x V) (uint64, Kind, Layout) {
	k := FloatKindOf(x)

	return x.Encode(KindBits(k), k).Uint64(), k, LayoutOf(k)
}

// FieldExp gives the biased exponent of a float.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func FieldExp(x V) V {
	u, _, l := FloatBits(x)

	return N(int(u>>(l.mant-1)&MaxExpMask) & (1<<l.exp - 1))
}

// FieldFraction gives the fraction of a float, without the hidden bit.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func FieldFraction(x V) V {
	u, _, l := FloatBits(x)

	return IntV(new(big.Int).SetUint64(u&(1<<(l.mant-1)-1)), false)
}

// FieldSign gives the sign bit of a float.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func FieldSign(x V) V {
	u, _, l := FloatBits(x)

	return N(int(u >> (l.mant - 1 + l.exp) & 1))
}

// IsSNaN tells whether x is a signaling NaN: a stored NaN without the quiet bit.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func IsSNaN(x V) V {
	u, _, l := FloatBits(x)
	if !x.IsStored() {
		return N(0)
	}

	var (
		e    = u >> (l.mant - 1) & (1<<l.exp - 1)
		frac = u & (1<<(l.mant-1) - 1)
	)

	return Bool(e == 1<<l.exp-1 && frac != 0 && frac>>(l.Frac()-1) == 0)
}

// IsQNaN tells whether x is a quiet NaN.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func IsQNaN(x V) V {
	return Bool(IsNaN(x).B() && !IsSNaN(x).B())
}

// ConvertExpFP16 gives the exponent of a half-precision float as a float (VGETEXPPH).
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func ConvertExpFP16(x V) V {
	return GetExp(x, KF16)
}

// ConvertExpFP32 gives the exponent of a single-precision float as a float (VGETEXPPS).
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func ConvertExpFP32(x V) V {
	return GetExp(x, KF32)
}

// ConvertExpFP64 gives the exponent of a double-precision float as a float (VGETEXPPD).
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func ConvertExpFP64(x V) V {
	return GetExp(x, KF64)
}

// GetExp gives floor(log2(|x|)) of a float of format k as a float: a NaN for a NaN,
// minus infinity for a zero, infinity for an infinity.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func GetExp(x V, k Kind) V {
	r := RealOfV(ReadAs(x, k, KindBits(k)))

	switch {
	case r.nan:
		return RealV(r)
	case r.f.Sign() == 0:
		return RealV(&Real{f: NewFloat().SetInf(true), nan: false, format: k, payload: 0})
	case r.f.IsInf():
		return RealV(&Real{f: NewFloat().SetInf(false), nan: false, format: k, payload: 0})
	}

	e := r.f.MantExp(nil) - 1

	return RealV(&Real{f: NewFloat().SetInt64(int64(e)), nan: false, format: k, payload: 0})
}

// The intervals of VGETMANT: [1, 2), [1/2, 2), [1/2, 1), [3/4, 3/2); the sign controls:
// the sign of the source, positive, a NaN for a negative source; and the bound 3/2.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
const (
	MantOneTwo       = 0
	MantHalfTwo      = 1
	MantHalfOne      = 2
	MantThreeQuarter = 3
	MantSignSrc      = 0
	MantSignNaN      = 2
	MantControlMask  = 3
	MantThreeHalves  = 1.5
)

// GetNormalizedMantissa gives the significand of a float normalized to the interval
// interv, with the sign that sc chooses (VGETMANTPS, VGETMANTPD).
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func GetNormalizedMantissa(x, sc, interv V) V {
	var (
		k    = FloatKindOf(x)
		r    = RealOfV(ReadAs(x, k, KindBits(k)))
		sign = sc.Int() & MantControlMask
	)

	switch {
	case r.nan:
		return RealV(r)
	case r.f.Signbit() && sign&MantSignNaN != 0:
		return RealV(NaNReal(k))
	}

	m := NewFloat().SetInt64(1)

	if !r.f.IsInf() && r.f.Sign() != 0 {
		NormalMant(m, r.f, interv.Int()&MantControlMask)
	}

	if r.f.Signbit() && sign == MantSignSrc {
		m.Neg(m)
	}

	return RealV(&Real{f: m, nan: false, format: k, payload: 0})
}

// NormalMant sets m to the magnitude of the significand of the finite float f that is not
// zero, normalized to an interval of VGETMANT.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func NormalMant(m, f *big.Float, interv int) {
	e := f.MantExp(m) - 1
	m.Abs(m)
	m.SetMantExp(m, 1)

	switch interv {
	case MantHalfTwo:
		if e&1 != 0 {
			m.SetMantExp(m, -1)
		}
	case MantHalfOne:
		m.SetMantExp(m, -1)
	case MantThreeQuarter:
		if m.Cmp(NewFloat().SetFloat64(MantThreeHalves)) >= 0 {
			m.SetMantExp(m, -1)
		}
	}
}

// GetNormalizedMantissaFP16 gives the significand of a half-precision float normalized
// to the interval norm, with the sign that sign chooses (VGETMANTPH).
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func GetNormalizedMantissaFP16(x, norm, sign V) V {
	return GetNormalizedMantissa(x, sign, norm)
}

// The classes of VFPCLASS: the bit of each class in the immediate.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
const (
	ClassQNaN = 1 << iota
	ClassPosZero
	ClassNegZero
	ClassPosInf
	ClassNegInf
	ClassDenormal
	ClassNegative
	ClassSNaN
)

// CheckFPClass gives 1 when the float x of format k is in one of the classes of imm8.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func CheckFPClass(x, imm8 V, k Kind) V {
	cls := FPClass(x.Encode(KindBits(k), k).Uint64(), LayoutOf(k))

	return Bool(cls&imm8.Int() != 0)
}

// FPClass gives the classes of VFPCLASS of the float bits u of layout l.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func FPClass(u uint64, l Layout) int {
	var (
		e    = u >> (l.mant - 1) & (1<<l.exp - 1)
		frac = u & (1<<(l.mant-1) - 1)
		neg  = u>>(l.mant-1+l.exp)&1 == 1
		top  = uint64(1)<<l.exp - 1
		cls  = 0
	)

	switch {
	case e == top && frac != 0:
		return IfInt(frac>>(l.Frac()-1) == 1, ClassQNaN, ClassSNaN)
	case e == top:
		return IfInt(neg, ClassNegInf, ClassPosInf)
	case e == 0 && frac == 0:
		return IfInt(neg, ClassNegZero, ClassPosZero)
	case e == 0:
		cls = ClassDenormal
	}

	if neg {
		cls |= ClassNegative
	}

	return cls
}

// CheckFPClass_FP16 classifies a half-precision float.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func CheckFPClass_FP16(x, imm8 V) V {
	return CheckFPClass(x, imm8, KF16)
}

// CheckFPClass_FP32 classifies a single-precision float.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func CheckFPClass_FP32(x, imm8 V) V {
	return CheckFPClass(x, imm8, KF32)
}

// CheckFPClass_FP64 classifies a double-precision float.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func CheckFPClass_FP64(x, imm8 V) V {
	return CheckFPClass(x, imm8, KF64)
}

// SIGNED_DWORD_SATURATE limits x to a signed doubleword.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func SIGNED_DWORD_SATURATE(x V) V {
	return Saturate32(x)
}

// UNSIGNED_DWORD_SATURATE limits x to an unsigned doubleword.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func UNSIGNED_DWORD_SATURATE(x V) V {
	return SaturateU32(x)
}

// Int gives x read as a signed integer.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func Int(x V) V {
	return Signed(x)
}

// Truncate64 gives the low quadword of x.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func Truncate64(x V) V {
	return ZeroExtend(x, QwordBits)
}

// TRUNCATE rounds a float toward zero; an integer stays as it is.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func TRUNCATE(x V) V {
	if IsReal(x) {
		return RoundTo(x, RoundZero)
	}

	return Num(x)
}

// NearbyInt rounds x to an integer value in the mode of MXCSR (to nearest).
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func NearbyInt(x V) V {
	return RoundTo(x, RoundNearest)
}

// RoundToNearestEven rounds x to an integer value, ties to even.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func RoundToNearestEven(x V) V {
	return RoundTo(x, RoundNearest)
}

// MOD2 gives the remainder of the division of the polynomials a by p over GF(2).
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func MOD2(a, p V) V {
	var (
		n = new(big.Int).Set(IntOf(Num(a)))
		d = IntOf(Num(p))
	)

	for n.BitLen() >= d.BitLen() && d.Sign() != 0 {
		n.Xor(n, new(big.Int).Lsh(d, uint(n.BitLen()-d.BitLen())))
	}

	return IntV(n, false)
}

// Parity gives 1 when x has an odd number of set bits.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func Parity(x V) V {
	ones := 0
	for _, w := range IntOf(Num(x)).Bits() {
		ones += bits.OnesCount64(uint64(w))
	}

	return N(ones & 1)
}

// GFMul multiplies two elements of GF(2^8) of AES (modulo x^8+x^4+x^3+x+1).
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func GFMul(a, b byte) byte {
	var p byte

	for range ByteBits {
		if b&1 != 0 {
			p ^= a
		}

		carry := a & AESHighBit
		a <<= 1

		if carry != 0 {
			a ^= AESPoly
		}

		b >>= 1
	}

	return p
}

// The field of AES: the top bit of a byte, the low byte of the modulus, the power that
// gives the inverse (a^254), and the constants of the affine map of the S-box and of its
// inverse.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
const (
	AESHighBit   = 0x80
	AESPoly      = 0x1B
	AESInvPower  = 254
	AESAffine    = 0x63
	AESInvAffine = 0x05
)

// GFInverse gives the inverse of a in GF(2^8) of AES; 0 for 0.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func GFInverse(a byte) byte {
	out := byte(1)
	for range AESInvPower {
		out = GFMul(out, a)
	}

	if a == 0 {
		return 0
	}

	return out
}

// Inverse gives the inverse of a byte in GF(2^8) of AES.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func Inverse(x V) V {
	return N(int(GFInverse(byte(x.Int() & math.MaxUint8))))
}

// SBox gives the AES S-box of a byte.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func SBox(b byte) byte {
	x := GFInverse(b)

	out := x ^ AESAffine
	for _, r := range [...]int{1, 2, 3, 4} {
		out ^= bits.RotateLeft8(x, r)
	}

	return out
}

// InvSBox gives the inverse AES S-box of a byte.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func InvSBox(b byte) byte {
	in := byte(AESInvAffine)
	for _, r := range [...]int{1, 3, 6} {
		in ^= bits.RotateLeft8(b, r)
	}

	return GFInverse(in)
}

// AESState gives the 16 bytes of an AES state, byte 0 in bits 7..0.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func AESState(x V) [16]byte {
	var out [16]byte

	ToBytes(x, out[:], KU)

	return out
}

// AESValue gives the value of an AES state.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func AESValue(s [16]byte) V {
	return FromBytes(s[:], KU)
}

// The AES state has 4 rows and 4 columns; byte r+4c is row r of column c.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
const (
	AESRows = 4
)

// ShiftRows rotates row r of the AES state left by r columns.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func ShiftRows(x V) V {
	return AESShift(x, 1)
}

// InvShiftRows rotates row r of the AES state right by r columns.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func InvShiftRows(x V) V {
	return AESShift(x, AESRows-1)
}

// AESShift rotates row r of the AES state left by dir*r columns.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func AESShift(x V, dir int) V {
	var (
		in  = AESState(x)
		out [16]byte
	)

	for r := range AESRows {
		for c := range AESRows {
			out[r+AESRows*c] = in[r+AESRows*((c+dir*r)%AESRows)]
		}
	}

	return AESValue(out)
}

// SubBytes applies the S-box to each byte of the AES state.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func SubBytes(x V) V {
	return AESMap(x, SBox)
}

// InvSubBytes applies the inverse S-box to each byte of the AES state.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func InvSubBytes(x V) V {
	return AESMap(x, InvSBox)
}

// AESMap applies f to each byte of the AES state.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func AESMap(x V, f func(byte) byte) V {
	s := AESState(x)
	for i := range s {
		s[i] = f(s[i])
	}

	return AESValue(s)
}

// MixColumns multiplies each column of the AES state by the matrix of MixColumns.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func MixColumns(x V) V {
	return AESMix(x, [4]byte{2, 3, 1, 1})
}

// InvMixColumns multiplies each column of the AES state by the matrix of InvMixColumns.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func InvMixColumns(x V) V {
	return AESMix(x, [4]byte{14, 11, 13, 9})
}

// AESMix multiplies each column of the AES state by the circulant matrix of row m.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func AESMix(x V, m [4]byte) V {
	var (
		in  = AESState(x)
		out [16]byte
	)

	for c := range AESRows {
		for r := range AESRows {
			var b byte
			for k := range AESRows {
				b ^= GFMul(m[(k-r+AESRows)%AESRows], in[k+AESRows*c])
			}

			out[r+AESRows*c] = b
		}
	}

	return AESValue(out)
}

// SubWord applies the S-box to each byte of a doubleword.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func SubWord(x V) V {
	u := uint32(IntOf(Num(x)).Uint64() & math.MaxUint32)

	var out uint32

	for i := range AESRows {
		out |= uint32(SBox(byte(u>>(ByteBits*i)&math.MaxUint8))) << (ByteBits * i)
	}

	return Stored(new(big.Int).SetUint64(uint64(out)), DwordBits, KU)
}

// RotWord rotates a doubleword right by one byte.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func RotWord(x V) V {
	u := bits.RotateLeft32(uint32(IntOf(Num(x)).Uint64()&math.MaxUint32), -ByteBits)

	return Stored(new(big.Int).SetUint64(uint64(u)), DwordBits, KU)
}

// DAZ gives a stored denormal float as a zero of its sign, as RCPPS and RSQRTPS read their
// inputs; other values stay as they are.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func DAZ(x V) V {
	if !IS_DENORMAL(x).B() {
		return x
	}

	sign := new(big.Int).Lsh(big.NewInt(1), uint(x.w-1))

	return Stored(new(big.Int).And(x.n, sign), x.w, x.k)
}

// FTZ gives a computed float below the smallest normal float of its format as a zero of
// its sign, as RCPPS and RSQRTPS write their results; other values stay as they are.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func FTZ(x V) V {
	r := Num(x).r
	if r == nil || r.nan || r.f.IsInf() || !IsFloat(r.format) || r.f.Sign() == 0 {
		return x
	}

	l := LayoutOf(r.format)
	if r.f.MantExp(nil)-1 >= l.emin {
		return x
	}

	zero := NewFloat()
	if r.f.Signbit() {
		zero.Neg(zero)
	}

	return RealV(&Real{f: zero, nan: false, format: r.format, payload: 0})
}
