package internal

import (
	"math/big"
)

// ReadAs gives the number that x holds as type k of w bits: stored bits read as a float
// of format k, a signed integer (k signed) or an unsigned integer (KU); a computed
// number as it is.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func ReadAs(x V, k Kind, w int) V {
	if !x.IsStored() {
		return Num(x)
	}

	return Num(Stored(x.Bits(w), w, k))
}

// The rounding of a conversion of a float to an integer: in the mode of MXCSR (to
// nearest), or toward zero (the _Truncate conversions).
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
const (
	ConvertRound    = 0
	ConvertTruncate = 1
)

// ToInt converts a float to an integer of w bits, signed when k is: a NaN or a value
// out of range gives the integer indefinite of x86 (the smallest signed integer, or all
// ones for an unsigned integer).
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func ToInt(x V, w int, k Kind, mode int) V {
	var (
		r      = RealOfV(x)
		lo, hi = new(big.Int), Mask(w)
		bad    = Mask(w)
	)

	if IsSigned(k) {
		lo, hi = SignedRange(w)
		bad = new(big.Int).Lsh(big.NewInt(1), uint(w-1))
	}

	if r.nan || r.f.IsInf() {
		return Stored(bad, w, k)
	}

	rounding := RoundNearest
	if mode == ConvertTruncate {
		rounding = RoundZero
	}

	n, _ := RealOfV(RoundTo(RealV(r), rounding)).f.Int(nil)
	if n.Cmp(lo) < 0 || n.Cmp(hi) > 0 {
		return Stored(bad, w, k)
	}

	return Stored(n, w, k)
}

// ToBF16 converts a single-precision float to a bfloat16 as VCVTNEPS2BF16 does: to
// nearest even, a subnormal input as zero, a NaN kept and made quiet.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func ToBF16(x V) V {
	var (
		bits = ReadAs(x, KF32, DwordBits)
		r    = RealOfV(bits)
	)

	if x.IsStored() {
		u := x.Bits(DwordBits).Uint64()

		switch {
		case r.nan:
			return Word(u>>BF16Shift|BF16Quiet, KBF16)
		case u>>F32MantBits&F32ExpMask == 0:
			return Word(u>>BF16Shift&BF16Sign, KBF16)
		}
	}

	return AsFloat(bits, KBF16)
}

// Word gives the stored word u of kind k.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func Word(u uint64, k Kind) V {
	return Stored(new(big.Int).SetUint64(u), WordBits, k)
}

// The bits of a single-precision float that ToBF16 uses: the shift to the bfloat16, its
// quiet bit and sign bit, the bits of the significand and the mask of the exponent.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
const (
	BF16Shift   = 16
	BF16Quiet   = 0x40
	BF16Sign    = 0x8000
	F32MantBits = 23
	F32ExpMask  = 0xFF
)

// Convert_FP16_To_Int8 converts a half-precision float to a signed byte, to nearest.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func Convert_FP16_To_Int8(x V) V {
	return ToInt(ReadAs(x, KF16, WordBits), ByteBits, KS8, ConvertRound)
}

// Convert_FP16_To_Int8_Truncate converts a half-precision float to a signed byte, toward zero.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func Convert_FP16_To_Int8_Truncate(x V) V {
	return ToInt(ReadAs(x, KF16, WordBits), ByteBits, KS8, ConvertTruncate)
}

// Convert_FP16_To_Int16 converts a half-precision float to a signed word, to nearest.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func Convert_FP16_To_Int16(x V) V {
	return ToInt(ReadAs(x, KF16, WordBits), WordBits, KS16, ConvertRound)
}

// Convert_FP16_To_Int16_Truncate converts a half-precision float to a signed word, toward zero.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func Convert_FP16_To_Int16_Truncate(x V) V {
	return ToInt(ReadAs(x, KF16, WordBits), WordBits, KS16, ConvertTruncate)
}

// Convert_FP16_To_Int32 converts a half-precision float to a signed doubleword, to nearest.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func Convert_FP16_To_Int32(x V) V {
	return ToInt(ReadAs(x, KF16, WordBits), DwordBits, KS32, ConvertRound)
}

// Convert_FP16_To_Int32_Truncate converts a half-precision float to a signed doubleword, toward
// zero.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func Convert_FP16_To_Int32_Truncate(x V) V {
	return ToInt(ReadAs(x, KF16, WordBits), DwordBits, KS32, ConvertTruncate)
}

// Convert_FP16_To_Int64 converts a half-precision float to a signed quadword, to nearest.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func Convert_FP16_To_Int64(x V) V {
	return ToInt(ReadAs(x, KF16, WordBits), QwordBits, KS64, ConvertRound)
}

// Convert_FP16_To_Int64_Truncate converts a half-precision float to a signed quadword, toward
// zero.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func Convert_FP16_To_Int64_Truncate(x V) V {
	return ToInt(ReadAs(x, KF16, WordBits), QwordBits, KS64, ConvertTruncate)
}

// Convert_FP16_To_UInt8 converts a half-precision float to an unsigned byte, to nearest.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func Convert_FP16_To_UInt8(x V) V {
	return ToInt(ReadAs(x, KF16, WordBits), ByteBits, KU, ConvertRound)
}

// Convert_FP16_To_UInt8_Truncate converts a half-precision float to an unsigned byte, toward zero.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func Convert_FP16_To_UInt8_Truncate(x V) V {
	return ToInt(ReadAs(x, KF16, WordBits), ByteBits, KU, ConvertTruncate)
}

// Convert_FP16_To_UInt16 converts a half-precision float to an unsigned word, to nearest.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func Convert_FP16_To_UInt16(x V) V {
	return ToInt(ReadAs(x, KF16, WordBits), WordBits, KU, ConvertRound)
}

// Convert_FP16_To_UInt16_Truncate converts a half-precision float to an unsigned word, toward
// zero.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func Convert_FP16_To_UInt16_Truncate(x V) V {
	return ToInt(ReadAs(x, KF16, WordBits), WordBits, KU, ConvertTruncate)
}

// Convert_FP16_To_UInt32 converts a half-precision float to an unsigned doubleword, to nearest.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func Convert_FP16_To_UInt32(x V) V {
	return ToInt(ReadAs(x, KF16, WordBits), DwordBits, KU, ConvertRound)
}

// Convert_FP16_To_UInt32_Truncate converts a half-precision float to an unsigned doubleword,
// toward zero.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func Convert_FP16_To_UInt32_Truncate(x V) V {
	return ToInt(ReadAs(x, KF16, WordBits), DwordBits, KU, ConvertTruncate)
}

// Convert_FP16_To_UInt64 converts a half-precision float to an unsigned quadword, to nearest.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func Convert_FP16_To_UInt64(x V) V {
	return ToInt(ReadAs(x, KF16, WordBits), QwordBits, KU, ConvertRound)
}

// Convert_FP16_To_UInt64_Truncate converts a half-precision float to an unsigned quadword, toward
// zero.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func Convert_FP16_To_UInt64_Truncate(x V) V {
	return ToInt(ReadAs(x, KF16, WordBits), QwordBits, KU, ConvertTruncate)
}

// Convert_FP32_To_Int8 converts a single-precision float to a signed byte, to nearest.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func Convert_FP32_To_Int8(x V) V {
	return ToInt(ReadAs(x, KF32, DwordBits), ByteBits, KS8, ConvertRound)
}

// Convert_FP32_To_Int8_Truncate converts a single-precision float to a signed byte, toward zero.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func Convert_FP32_To_Int8_Truncate(x V) V {
	return ToInt(ReadAs(x, KF32, DwordBits), ByteBits, KS8, ConvertTruncate)
}

// Convert_FP32_To_Int16 converts a single-precision float to a signed word, to nearest.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func Convert_FP32_To_Int16(x V) V {
	return ToInt(ReadAs(x, KF32, DwordBits), WordBits, KS16, ConvertRound)
}

// Convert_FP32_To_Int16_Truncate converts a single-precision float to a signed word, toward zero.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func Convert_FP32_To_Int16_Truncate(x V) V {
	return ToInt(ReadAs(x, KF32, DwordBits), WordBits, KS16, ConvertTruncate)
}

// Convert_FP32_To_Int32 converts a single-precision float to a signed doubleword, to nearest.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func Convert_FP32_To_Int32(x V) V {
	return ToInt(ReadAs(x, KF32, DwordBits), DwordBits, KS32, ConvertRound)
}

// Convert_FP32_To_Int32_Truncate converts a single-precision float to a signed doubleword, toward
// zero.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func Convert_FP32_To_Int32_Truncate(x V) V {
	return ToInt(ReadAs(x, KF32, DwordBits), DwordBits, KS32, ConvertTruncate)
}

// Convert_FP32_To_Int64 converts a single-precision float to a signed quadword, to nearest.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func Convert_FP32_To_Int64(x V) V {
	return ToInt(ReadAs(x, KF32, DwordBits), QwordBits, KS64, ConvertRound)
}

// Convert_FP32_To_Int64_Truncate converts a single-precision float to a signed quadword, toward
// zero.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func Convert_FP32_To_Int64_Truncate(x V) V {
	return ToInt(ReadAs(x, KF32, DwordBits), QwordBits, KS64, ConvertTruncate)
}

// Convert_FP32_To_UInt8 converts a single-precision float to an unsigned byte, to nearest.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func Convert_FP32_To_UInt8(x V) V {
	return ToInt(ReadAs(x, KF32, DwordBits), ByteBits, KU, ConvertRound)
}

// Convert_FP32_To_UInt8_Truncate converts a single-precision float to an unsigned byte, toward
// zero.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func Convert_FP32_To_UInt8_Truncate(x V) V {
	return ToInt(ReadAs(x, KF32, DwordBits), ByteBits, KU, ConvertTruncate)
}

// Convert_FP32_To_UInt16 converts a single-precision float to an unsigned word, to nearest.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func Convert_FP32_To_UInt16(x V) V {
	return ToInt(ReadAs(x, KF32, DwordBits), WordBits, KU, ConvertRound)
}

// Convert_FP32_To_UInt16_Truncate converts a single-precision float to an unsigned word, toward
// zero.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func Convert_FP32_To_UInt16_Truncate(x V) V {
	return ToInt(ReadAs(x, KF32, DwordBits), WordBits, KU, ConvertTruncate)
}

// Convert_FP32_To_UInt32 converts a single-precision float to an unsigned doubleword, to nearest.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func Convert_FP32_To_UInt32(x V) V {
	return ToInt(ReadAs(x, KF32, DwordBits), DwordBits, KU, ConvertRound)
}

// Convert_FP32_To_UInt32_Truncate converts a single-precision float to an unsigned doubleword,
// toward zero.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func Convert_FP32_To_UInt32_Truncate(x V) V {
	return ToInt(ReadAs(x, KF32, DwordBits), DwordBits, KU, ConvertTruncate)
}

// Convert_FP32_To_UInt64 converts a single-precision float to an unsigned quadword, to nearest.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func Convert_FP32_To_UInt64(x V) V {
	return ToInt(ReadAs(x, KF32, DwordBits), QwordBits, KU, ConvertRound)
}

// Convert_FP32_To_UInt64_Truncate converts a single-precision float to an unsigned quadword,
// toward zero.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func Convert_FP32_To_UInt64_Truncate(x V) V {
	return ToInt(ReadAs(x, KF32, DwordBits), QwordBits, KU, ConvertTruncate)
}

// Convert_FP64_To_Int8 converts a double-precision float to a signed byte, to nearest.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func Convert_FP64_To_Int8(x V) V {
	return ToInt(ReadAs(x, KF64, QwordBits), ByteBits, KS8, ConvertRound)
}

// Convert_FP64_To_Int8_Truncate converts a double-precision float to a signed byte, toward zero.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func Convert_FP64_To_Int8_Truncate(x V) V {
	return ToInt(ReadAs(x, KF64, QwordBits), ByteBits, KS8, ConvertTruncate)
}

// Convert_FP64_To_Int16 converts a double-precision float to a signed word, to nearest.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func Convert_FP64_To_Int16(x V) V {
	return ToInt(ReadAs(x, KF64, QwordBits), WordBits, KS16, ConvertRound)
}

// Convert_FP64_To_Int16_Truncate converts a double-precision float to a signed word, toward zero.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func Convert_FP64_To_Int16_Truncate(x V) V {
	return ToInt(ReadAs(x, KF64, QwordBits), WordBits, KS16, ConvertTruncate)
}

// Convert_FP64_To_Int32 converts a double-precision float to a signed doubleword, to nearest.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func Convert_FP64_To_Int32(x V) V {
	return ToInt(ReadAs(x, KF64, QwordBits), DwordBits, KS32, ConvertRound)
}

// Convert_FP64_To_Int32_Truncate converts a double-precision float to a signed doubleword, toward
// zero.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func Convert_FP64_To_Int32_Truncate(x V) V {
	return ToInt(ReadAs(x, KF64, QwordBits), DwordBits, KS32, ConvertTruncate)
}

// Convert_FP64_To_Int64 converts a double-precision float to a signed quadword, to nearest.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func Convert_FP64_To_Int64(x V) V {
	return ToInt(ReadAs(x, KF64, QwordBits), QwordBits, KS64, ConvertRound)
}

// Convert_FP64_To_Int64_Truncate converts a double-precision float to a signed quadword, toward
// zero.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func Convert_FP64_To_Int64_Truncate(x V) V {
	return ToInt(ReadAs(x, KF64, QwordBits), QwordBits, KS64, ConvertTruncate)
}

// Convert_FP64_To_UInt8 converts a double-precision float to an unsigned byte, to nearest.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func Convert_FP64_To_UInt8(x V) V {
	return ToInt(ReadAs(x, KF64, QwordBits), ByteBits, KU, ConvertRound)
}

// Convert_FP64_To_UInt8_Truncate converts a double-precision float to an unsigned byte, toward
// zero.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func Convert_FP64_To_UInt8_Truncate(x V) V {
	return ToInt(ReadAs(x, KF64, QwordBits), ByteBits, KU, ConvertTruncate)
}

// Convert_FP64_To_UInt16 converts a double-precision float to an unsigned word, to nearest.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func Convert_FP64_To_UInt16(x V) V {
	return ToInt(ReadAs(x, KF64, QwordBits), WordBits, KU, ConvertRound)
}

// Convert_FP64_To_UInt16_Truncate converts a double-precision float to an unsigned word, toward
// zero.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func Convert_FP64_To_UInt16_Truncate(x V) V {
	return ToInt(ReadAs(x, KF64, QwordBits), WordBits, KU, ConvertTruncate)
}

// Convert_FP64_To_UInt32 converts a double-precision float to an unsigned doubleword, to nearest.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func Convert_FP64_To_UInt32(x V) V {
	return ToInt(ReadAs(x, KF64, QwordBits), DwordBits, KU, ConvertRound)
}

// Convert_FP64_To_UInt32_Truncate converts a double-precision float to an unsigned doubleword,
// toward zero.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func Convert_FP64_To_UInt32_Truncate(x V) V {
	return ToInt(ReadAs(x, KF64, QwordBits), DwordBits, KU, ConvertTruncate)
}

// Convert_FP64_To_UInt64 converts a double-precision float to an unsigned quadword, to nearest.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func Convert_FP64_To_UInt64(x V) V {
	return ToInt(ReadAs(x, KF64, QwordBits), QwordBits, KU, ConvertRound)
}

// Convert_FP64_To_UInt64_Truncate converts a double-precision float to an unsigned quadword,
// toward zero.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func Convert_FP64_To_UInt64_Truncate(x V) V {
	return ToInt(ReadAs(x, KF64, QwordBits), QwordBits, KU, ConvertTruncate)
}

// Convert_Int8_To_FP16 converts a signed byte to a half-precision float.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func Convert_Int8_To_FP16(x V) V {
	return AsFloat(ReadAs(x, KS8, ByteBits), KF16)
}

// Convert_Int8_To_FP32 converts a signed byte to a single-precision float.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func Convert_Int8_To_FP32(x V) V {
	return AsFloat(ReadAs(x, KS8, ByteBits), KF32)
}

// Convert_Int8_To_FP64 converts a signed byte to a double-precision float.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func Convert_Int8_To_FP64(x V) V {
	return AsFloat(ReadAs(x, KS8, ByteBits), KF64)
}

// Convert_Int16_To_FP16 converts a signed word to a half-precision float.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func Convert_Int16_To_FP16(x V) V {
	return AsFloat(ReadAs(x, KS16, WordBits), KF16)
}

// Convert_Int16_To_FP32 converts a signed word to a single-precision float.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func Convert_Int16_To_FP32(x V) V {
	return AsFloat(ReadAs(x, KS16, WordBits), KF32)
}

// Convert_Int16_To_FP64 converts a signed word to a double-precision float.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func Convert_Int16_To_FP64(x V) V {
	return AsFloat(ReadAs(x, KS16, WordBits), KF64)
}

// Convert_Int32_To_FP16 converts a signed doubleword to a half-precision float.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func Convert_Int32_To_FP16(x V) V {
	return AsFloat(ReadAs(x, KS32, DwordBits), KF16)
}

// Convert_Int32_To_FP32 converts a signed doubleword to a single-precision float.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func Convert_Int32_To_FP32(x V) V {
	return AsFloat(ReadAs(x, KS32, DwordBits), KF32)
}

// Convert_Int32_To_FP64 converts a signed doubleword to a double-precision float.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func Convert_Int32_To_FP64(x V) V {
	return AsFloat(ReadAs(x, KS32, DwordBits), KF64)
}

// Convert_Int64_To_FP16 converts a signed quadword to a half-precision float.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func Convert_Int64_To_FP16(x V) V {
	return AsFloat(ReadAs(x, KS64, QwordBits), KF16)
}

// Convert_Int64_To_FP32 converts a signed quadword to a single-precision float.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func Convert_Int64_To_FP32(x V) V {
	return AsFloat(ReadAs(x, KS64, QwordBits), KF32)
}

// Convert_Int64_To_FP64 converts a signed quadword to a double-precision float.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func Convert_Int64_To_FP64(x V) V {
	return AsFloat(ReadAs(x, KS64, QwordBits), KF64)
}

// Convert_UInt8_To_FP16 converts an unsigned byte to a half-precision float.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func Convert_UInt8_To_FP16(x V) V {
	return AsFloat(ReadAs(x, KU, ByteBits), KF16)
}

// Convert_UInt8_To_FP32 converts an unsigned byte to a single-precision float.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func Convert_UInt8_To_FP32(x V) V {
	return AsFloat(ReadAs(x, KU, ByteBits), KF32)
}

// Convert_UInt8_To_FP64 converts an unsigned byte to a double-precision float.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func Convert_UInt8_To_FP64(x V) V {
	return AsFloat(ReadAs(x, KU, ByteBits), KF64)
}

// Convert_UInt16_To_FP16 converts an unsigned word to a half-precision float.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func Convert_UInt16_To_FP16(x V) V {
	return AsFloat(ReadAs(x, KU, WordBits), KF16)
}

// Convert_UInt16_To_FP32 converts an unsigned word to a single-precision float.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func Convert_UInt16_To_FP32(x V) V {
	return AsFloat(ReadAs(x, KU, WordBits), KF32)
}

// Convert_UInt16_To_FP64 converts an unsigned word to a double-precision float.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func Convert_UInt16_To_FP64(x V) V {
	return AsFloat(ReadAs(x, KU, WordBits), KF64)
}

// Convert_UInt32_To_FP16 converts an unsigned doubleword to a half-precision float.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func Convert_UInt32_To_FP16(x V) V {
	return AsFloat(ReadAs(x, KU, DwordBits), KF16)
}

// Convert_UInt32_To_FP32 converts an unsigned doubleword to a single-precision float.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func Convert_UInt32_To_FP32(x V) V {
	return AsFloat(ReadAs(x, KU, DwordBits), KF32)
}

// Convert_UInt32_To_FP64 converts an unsigned doubleword to a double-precision float.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func Convert_UInt32_To_FP64(x V) V {
	return AsFloat(ReadAs(x, KU, DwordBits), KF64)
}

// Convert_UInt64_To_FP16 converts an unsigned quadword to a half-precision float.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func Convert_UInt64_To_FP16(x V) V {
	return AsFloat(ReadAs(x, KU, QwordBits), KF16)
}

// Convert_UInt64_To_FP32 converts an unsigned quadword to a single-precision float.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func Convert_UInt64_To_FP32(x V) V {
	return AsFloat(ReadAs(x, KU, QwordBits), KF32)
}

// Convert_UInt64_To_FP64 converts an unsigned quadword to a double-precision float.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func Convert_UInt64_To_FP64(x V) V {
	return AsFloat(ReadAs(x, KU, QwordBits), KF64)
}

// Convert_FP16_To_FP32 converts a half-precision float to a single-precision float.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func Convert_FP16_To_FP32(x V) V {
	return AsFloat(ReadAs(x, KF16, WordBits), KF32)
}

// Convert_FP16_To_FP64 converts a half-precision float to a double-precision float.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func Convert_FP16_To_FP64(x V) V {
	return AsFloat(ReadAs(x, KF16, WordBits), KF64)
}

// Convert_FP32_To_FP16 converts a single-precision float to a half-precision float.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func Convert_FP32_To_FP16(x V) V {
	return AsFloat(ReadAs(x, KF32, DwordBits), KF16)
}

// Convert_FP32_To_FP64 converts a single-precision float to a double-precision float.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func Convert_FP32_To_FP64(x V) V {
	return AsFloat(ReadAs(x, KF32, DwordBits), KF64)
}

// Convert_FP64_To_FP16 converts a double-precision float to a half-precision float.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func Convert_FP64_To_FP16(x V) V {
	return AsFloat(ReadAs(x, KF64, QwordBits), KF16)
}

// Convert_FP64_To_FP32 converts a double-precision float to a single-precision float.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func Convert_FP64_To_FP32(x V) V {
	return AsFloat(ReadAs(x, KF64, QwordBits), KF32)
}

// Convert_FP32_To_BF16 converts a single-precision float to a bfloat16.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func Convert_FP32_To_BF16(x V) V {
	return ToBF16(x)
}

// Convert_BF16_To_FP32 converts a bfloat16 to a single-precision float.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func Convert_BF16_To_FP32(x V) V {
	return AsFloat(ReadAs(x, KBF16, WordBits), KF32)
}

// Convert_FP32_To_FP16_Rounding converts a single-precision float to a half-precision
// float in the rounding mode of the immediate of VCVTPS2PH: bits 1..0, or to nearest
// (the mode of MXCSR) when bit 2 is set.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func Convert_FP32_To_FP16_Rounding(x, imm V) V {
	mode := imm.Int() & RoundMode
	if imm.Int()&RoundMXCSR != 0 {
		mode = RoundNearest
	}

	r := RealOfV(ReadAs(x, KF32, DwordBits))

	return Stored(EncodeRealMode(r, KF16, WordBits, mode), WordBits, KF16)
}
