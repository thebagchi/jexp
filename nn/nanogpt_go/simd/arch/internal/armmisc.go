package internal

import (
	"math/big"
)

// The operations that the decode of an Arm instruction picks and its pseudocode tests.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
const (
	CompareOp_EQ = iota
	CompareOp_GE
	CompareOp_GT
	CompareOp_LE
	CompareOp_LT
)

// The counts of CLS, CLZ and CNT.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
const (
	CountOp_CLS = iota
	CountOp_CLZ
	CountOp_CNT
)

// The logical operations of the immediate forms.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
const (
	LogicalOp_AND = iota
	LogicalOp_EOR
	LogicalOp_ORR
)

// The memory operations of the loads and stores.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
const (
	MemOp_LOAD = iota
	MemOp_STORE
	MemOp_PREFETCH
)

// The access types of a memory access: a vector access, or a normal one.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
const (
	AccType_VEC    = 0
	AccType_NORMAL = 1
)

// The bitwise selects BIF, BIT, BSL and EOR.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
const (
	VBitOp_VBIF = iota
	VBitOp_VBIT
	VBitOp_VBSL
	VBitOp_VEOR
)

// The operations of Reduce.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
const (
	ReduceOp_FMINNUM = iota
	ReduceOp_FMAXNUM
	ReduceOp_FMIN
	ReduceOp_FMAX
	ReduceOp_FADD
	ReduceOp_ADD
)

// The sizes of the matrix multiplies: a 2x2 result of 32-bit elements, of rows of 8 bytes
// (MatMulAdd) or of 4 bfloat16 values (BFMatMulAdd), and the bits of a bfloat16.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
const (
	MatRows    = 2
	MatBytes   = 8
	MatBF16    = 4
	MatPairs   = 2
	MatElem    = 32
	BF16Bits   = 16
	MatLanes   = MatRows * MatRows
	MatPerPair = 2
)

// IsMerging tells whether a scalar FP result merges into the old register (FPCR.NEP):
// never without FEAT_AFP.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func IsMerging(_ V) bool {
	return false
}

// Reduce gives the reduction of the elements of esize bits of x by op, as a tree of pairs:
// the low half and the high half, each reduced.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func Reduce(op int, x V, esize int, _ ...bool) V {
	if x.w == esize {
		return x
	}

	var (
		half = x.w / 2
		hi   = Reduce(op, Slice(x, x.w-1, half), esize)
		lo   = Reduce(op, Slice(x, half-1, 0), esize)
		fpcr = Zeros(ArmCtlBits)
	)

	switch op {
	case ReduceOp_FMINNUM:
		return FPMinNum(lo, hi, fpcr)
	case ReduceOp_FMAXNUM:
		return FPMaxNum(lo, hi, fpcr)
	case ReduceOp_FMIN:
		return FPMin(lo, hi, fpcr)
	case ReduceOp_FMAX:
		return FPMax(lo, hi, fpcr)
	case ReduceOp_FADD:
		return FPAdd(lo, hi, fpcr)
	}

	return Fit(IntV(new(big.Int).Add(lo.Bits(esize), hi.Bits(esize)), false), esize)
}

// MatMulAdd gives addend plus the 2x2 product of the rows of 8 bytes of op1 and of op2
// (op2 transposed), each byte unsigned or signed: SMMLA, UMMLA, USMMLA.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
//   - 2026-12-19 10:31: quantized matrices, Q1_0, SWAR decoders, var blocks
//
//nolint:revive // the arguments of MatMulAdd of the pseudocode
func MatMulAdd(addend, op1, op2 V, unsigned1, unsigned2 bool) V {
	out := addend

	for i := range MatRows {
		for j := range MatRows {
			sum := IntOf(UInt(Elem(addend, MatRows*i+j, MatElem)))

			for k := range MatBytes {
				var (
					a = IntOf(
						ArmInt(
							Elem(op1, MatBytes*i+k, ByteBits),
							unsigned1,
						),
					)
					b = IntOf(
						ArmInt(
							Elem(op2, MatBytes*j+k, ByteBits),
							unsigned2,
						),
					)
				)
				sum.Add(sum, new(big.Int).Mul(a, b))
			}

			out = SetElem(out, MatRows*i+j, MatElem, IntV(sum, sum.Sign() < 0))
		}
	}

	return out
}

// BFWiden gives a bfloat16 as the single-precision float of the same value.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func BFWiden(x V) V {
	return Concat(Fit(x, BF16Bits), Zeros(BF16Shift))
}

// BFMulAdd gives addend + a*b of bfloat16 a and b, rounded once: BFMLALB, BFMLALT.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func BFMulAdd(addend, a, b, fpcr V) V {
	return FPMulAdd(addend, BFWiden(a), BFWiden(b), fpcr)
}

// BFFixed gives FPCR as the bfloat16 dot products use it: flush to zero, default NaN.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func BFFixed(fpcr V) V {
	return fpcr.Set(FPCRFZ, FPCRFZ, N(1)).Set(FPCRDN, FPCRDN, N(1))
}

// BFDotAdd gives sum + (a1*a2 + b1*b2) of bfloat16 values, rounded at each step to odd,
// with denormals flushed to zero and the default NaN: BFDOT.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
//
//nolint:revive // the arguments of BFDotAdd of the pseudocode
func BFDotAdd(sum, a1, b1, a2, b2, fpcr V) V {
	var (
		fixed = BFFixed(fpcr)
		pa    = FPMulMode(BFWiden(a1), BFWiden(a2), fixed, FPRounding_ODD)
		pb    = FPMulMode(BFWiden(b1), BFWiden(b2), fixed, FPRounding_ODD)
		prod  = FPAddMode(pa, pb, fixed, FPRounding_ODD)
	)

	return FPAddMode(sum, prod, fixed, FPRounding_ODD)
}

// BFMatMulAdd gives acc plus the 2x2 product of the rows of 4 bfloat16 values of op1 and
// of op2 (op2 transposed), by BFDotAdd on pairs: BFMMLA.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func BFMatMulAdd(acc, op1, op2 V) V {
	var (
		out  = acc
		fpcr = Zeros(ArmCtlBits)
	)

	for i := range MatRows {
		for j := range MatRows {
			sum := Elem(acc, MatRows*i+j, MatElem)

			for k := range MatPairs {
				var (
					a1 = Elem(op1, MatBF16*i+MatPerPair*k, BF16Bits)
					b1 = Elem(op1, MatBF16*i+MatPerPair*k+1, BF16Bits)
					a2 = Elem(op2, MatBF16*j+MatPerPair*k, BF16Bits)
					b2 = Elem(op2, MatBF16*j+MatPerPair*k+1, BF16Bits)
				)

				sum = BFDotAdd(sum, a1, b1, a2, b2, fpcr)
			}

			out = SetElem(out, MatRows*i+j, MatElem, sum)
		}
	}

	return out
}
