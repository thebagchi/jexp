package internal

import (
	"math"
	"math/big"
	"math/rand/v2"
	"testing"
)

// The values that the FP tests mix in with the random ones: the bits of zeros,
// infinities, NaNs, denormals and the extremes of single precision.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
const (
	TestPosZero  = 0x00000000
	TestNegZero  = 0x80000000
	TestPosInf   = 0x7F800000
	TestNegInf   = 0xFF800000
	TestQNaN     = 0x7FC12345
	TestSNaN     = 0x7F812345
	TestDenormal = 0x00012345
	TestMaxF32   = 0x7F7FFFFF
	TestOne      = 0x3F800000
	TestRounds   = 20000
	TestSeed     = 1
)

// F32 gives the stored bits of a single-precision float.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func F32(u uint32) V {
	return Stored(new(big.Int).SetUint64(uint64(u)), DwordBits, KU)
}

// F64 gives the stored bits of a double-precision float.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func F64(u uint64) V {
	return Stored(new(big.Int).SetUint64(u), QwordBits, KU)
}

// FPOperands gives the operands of the FP tests: the special values, then random bits.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func FPOperands(r *rand.Rand) []uint32 {
	special := []uint32{
		TestPosZero, TestNegZero, TestPosInf, TestNegInf, TestDenormal, TestMaxF32,
		TestOne,
	}

	out := make([]uint32, 0, len(special)+TestRounds)
	out = append(out, special...)

	for range TestRounds {
		// Bit 30 is the top bit of the exponent: half of the floats are large.
		out = append(out, r.Uint32()&^(1<<30)|r.Uint32N(2)<<30)
	}

	return out
}

// SameF32 tells whether the bits are the float of Go, or a NaN when it is a NaN.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func SameF32(got V, want float32) bool {
	g := uint32(got.Bits(DwordBits).Uint64() & math.MaxUint32)
	if math.IsNaN(float64(want)) {
		return math.IsNaN(float64(math.Float32frombits(g)))
	}

	return g == math.Float32bits(want)
}

// TestFPArith compares FPAdd, FPSub, FPMul, FPDiv and FPMulAdd of single precision with
// the arithmetic of Go, which rounds to nearest even like FPCR zero.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func TestFPArith(t *testing.T) {
	t.Parallel()

	var (
		r    = rand.New(rand.NewPCG(TestSeed, TestSeed))
		ops  = FPOperands(r)
		fpcr = Zeros(ArmCtlBits)
		bad  = 0
	)

	for i := range len(ops) - 2 {
		a, b, c := ops[i], ops[i+1], ops[i+2]

		var (
			fa  = math.Float32frombits(a)
			fb  = math.Float32frombits(b)
			fc  = math.Float32frombits(c)
			fma = float32(math.FMA(float64(fa), float64(fb), float64(fc)))
		)

		checks := []struct {
			got  V
			want float32
		}{
			{FPAdd(F32(a), F32(b), fpcr), fa + fb},
			{FPSub(F32(a), F32(b), fpcr), fa - fb},
			{FPMul(F32(a), F32(b), fpcr), fa * fb},
			{FPDiv(F32(a), F32(b), fpcr), fa / fb},
			{FPMulAdd(F32(c), F32(a), F32(b), fpcr), fma},
			{FPSqrt(F32(a), fpcr), float32(math.Sqrt(float64(fa)))},
		}

		for k, ch := range checks {
			// Go may fuse a*b of the FMA check differently when the product is huge.
			prod := float64(fa * fb)
			if k == len(checks)-2 && !math.IsInf(prod, 0) && math.Abs(prod) > 1e30 {
				continue
			}

			if !SameF32(ch.got, ch.want) {
				bad++
				if bad < 10 {
					const msg = "op %d of %08x %08x %08x: got %s, want %08x"

					got := ch.got.Bits(DwordBits).Text(16)
					t.Errorf(msg, k, a, b, c, got, math.Float32bits(ch.want))
				}
			}
		}
	}
}

// TestFPDouble compares FPMulAdd of double precision with math.FMA.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func TestFPDouble(t *testing.T) {
	t.Parallel()

	var (
		r    = rand.New(rand.NewPCG(TestSeed, TestSeed))
		fpcr = Zeros(ArmCtlBits)
	)

	for range TestRounds {
		a, b, c := r.Uint64()>>2, r.Uint64(), r.Uint64()>>1|1<<61

		var (
			fa   = math.Float64frombits(a)
			fb   = math.Float64frombits(b)
			want = math.FMA(fa, fb, math.Float64frombits(c))
		)

		got := FPMulAdd(F64(c), F64(a), F64(b), fpcr).Bits(QwordBits).Uint64()

		if math.IsNaN(want) {
			continue
		}

		if got != math.Float64bits(want) {
			t.Fatalf("fma %016x %016x %016x: got %016x, want %016x", a, b, c, got,
				math.Float64bits(want))
		}
	}
}

// TestFPSpecial checks the NaN, zero and flush rules of Arm.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func TestFPSpecial(t *testing.T) {
	t.Parallel()

	var (
		fpcr = Zeros(ArmCtlBits)
		dn   = fpcr.Set(FPCRDN, FPCRDN, N(1))
		fz   = fpcr.Set(FPCRFZ, FPCRFZ, N(1))
		down = fpcr.Set(FPCRRMode+1, FPCRRMode, N(2))
	)

	cases := []struct {
		name string
		got  V
		want uint64
	}{
		{"qnan+snan", FPAdd(F32(TestQNaN), F32(TestSNaN), fpcr), 0x7FC12345},
		{"snan first", FPAdd(F32(TestOne), F32(TestSNaN), fpcr), 0x7FC12345},
		{"dn", FPAdd(F32(TestQNaN), F32(TestOne), dn), 0x7FC00000},
		{"inf-inf", FPAdd(F32(TestPosInf), F32(TestNegInf), fpcr), 0x7FC00000},
		{"x-x down", FPSub(F32(TestOne), F32(TestOne), down), 0x80000000},
		{"fz in", FPAdd(F32(TestDenormal), F32(TestPosZero), fz), 0},
		{"max -0 +0", FPMax(F32(TestNegZero), F32(TestPosZero), fpcr), 0},
		{"min -0 +0", FPMin(F32(TestNegZero), F32(TestPosZero), fpcr), 0x80000000},
		{"maxnum qnan", FPMaxNum(F32(TestQNaN), F32(TestOne), fpcr), TestOne},
		{"mulx inf 0", FPMulX(F32(TestNegInf), F32(TestPosZero), fpcr), 0xC0000000},
		{"frecpe 1", FPRecipEstimate(F32(TestOne), fpcr), 0x3F7F8000},
		{"frsqrte 1", FPRSqrtEstimate(F32(TestOne), fpcr), 0x3F7F8000},
		{"frsqrte 4", FPRSqrtEstimate(F32(0x40800000), fpcr), 0x3EFF8000},
		{"frecps 1 1", FPRecipStepFused(F32(TestOne), F32(TestOne), fpcr), TestOne},
		{"frsqrts 1 1", FPRSqrtStepFused(F32(TestOne), F32(TestOne), fpcr), TestOne},
		{"frecpx 1", FPRecpX(F32(TestOne), fpcr), 0x40000000},
		{
			"fcvtzs inf",
			FPToFixed(F32(TestPosInf), 0, false, fpcr, RoundZero, DwordBits),
			0x7FFFFFFF,
		},
		{"fcvtzu -1", FPToFixed(F32(0xBF800000), 0, true, fpcr, RoundZero, DwordBits), 0},
		{"fcvt h", FPConvert(F32(TestOne), fpcr, WordBits), 0x3C00},
		{"bfcvt", FPConvertBF(F32(0x3F808000), fpcr), 0x3F80},
		{"urecpe", UnsignedRecipEstimate(F32(0x80000000)), 0xFF800000},
	}

	for _, c := range cases {
		if got := c.got.Bits(c.got.w).Uint64(); got != c.want {
			t.Errorf("%s: got %x, want %x", c.name, got, c.want)
		}
	}
}
