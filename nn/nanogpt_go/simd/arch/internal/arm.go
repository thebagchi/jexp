package internal

import (
	"math"
	"math/big"
	"math/bits"
)

// The registers of an Arm core: 32 vector registers of 128 bits, 32 general registers of
// 64 bits (number 31 reads as zero), and FPCR and FPSR of 32 bits.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
const (
	ArmRegs     = 32
	ArmRegMask  = ArmRegs - 1
	ArmVBits    = 128
	ArmXBits    = 64
	ArmHalfBits = 64
	ArmCtlBits  = 32
)

// The bit of FPSR that a saturation sets, and the fields of FPCR.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
const (
	FPSRQC    = 27
	FPCRAH    = 1
	FPCRFZ16  = 19
	FPCRRMode = 22
	FPCRFZ    = 24
	FPCRDN    = 25
)

// ArmState is the state of an Arm core that the pseudocode of an instruction reads and
// writes: the vector registers, the general registers, the stack pointer, FPCR, FPSR and
// the memory, byte by byte.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
type ArmState struct {
	v    [ArmRegs]V
	x    [ArmRegs]V
	sp   V
	fpcr V
	fpsr V
	mem  map[uint64]byte
}

// NewArmState gives a core with every register zero, FPCR zero (round to nearest, no
// flush to zero, no default NaN) and no memory.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func NewArmState() *ArmState {
	s := &ArmState{
		v: [ArmRegs]V{}, x: [ArmRegs]V{},
		sp: Vec(ArmXBits, KU), fpcr: Vec(ArmCtlBits, KU), fpsr: Vec(ArmCtlBits, KU),
		mem: map[uint64]byte{},
	}

	for i := range ArmRegs {
		s.v[i] = Vec(ArmVBits, KU)
		s.x[i] = Vec(ArmXBits, KU)
	}

	return s
}

// V gives vector register n: V[n].
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func (s *ArmState) V(n int) V {
	return s.v[n&ArmRegMask]
}

// SetV sets vector register n to x, zero-extended: V[n] = x.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func (s *ArmState) SetV(n int, x V) {
	s.v[n&ArmRegMask] = Fit(x, ArmVBits)
}

// VPart gives part of vector register n: the register for part 0, its upper half for
// part 1. Vpart[n, part].
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func (s *ArmState) VPart(n, part int) V {
	if part == 0 {
		return s.V(n)
	}

	return s.V(n).Get(ArmVBits-1, ArmHalfBits)
}

// SetVPart sets part of vector register n: for part 0 the register, zero-extended; for
// part 1 its upper half, keeping the lower half. Vpart[n, part] = x.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func (s *ArmState) SetVPart(n, part int, x V) {
	if part == 0 {
		s.SetV(n, x)

		return
	}

	s.v[n&ArmRegMask] = s.V(n).Set(ArmVBits-1, ArmHalfBits, Fit(x, ArmHalfBits))
}

// X gives general register n, or zero for register 31: X[n].
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func (s *ArmState) X(n int) V {
	return s.x[n&ArmRegMask]
}

// SetX sets general register n to x, zero-extended; register 31 takes nothing. X[n] = x.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func (s *ArmState) SetX(n int, x V) {
	if n&ArmRegMask != ArmRegMask {
		s.x[n&ArmRegMask] = Fit(x, ArmXBits)
	}
}

// SP gives the stack pointer: SP[].
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func (s *ArmState) SP() V {
	return s.sp
}

// SetSP sets the stack pointer: SP[] = x.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func (s *ArmState) SetSP(x V) {
	s.sp = Fit(x, ArmXBits)
}

// Mem gives size bytes of memory from the address, little-endian: Mem[address, size].
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func (s *ArmState) Mem(address V, size int) V {
	var (
		at  = address.Bits(ArmXBits).Uint64()
		out = new(big.Int)
	)

	for i := size - 1; i >= 0; i-- {
		out.Lsh(out, ByteBits)
		out.Or(out, big.NewInt(int64(s.mem[at+uint64(i)])))
	}

	return Stored(out, size*ByteBits, KU)
}

// SetMem sets size bytes of memory from the address to x, little-endian:
// Mem[address, size] = x.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func (s *ArmState) SetMem(address V, size int, x V) {
	var (
		at = address.Bits(ArmXBits).Uint64()
		b  = x.Bits(size * ByteBits)
	)

	for i := range size {
		part := new(big.Int).Rsh(b, uint(i*ByteBits))
		s.mem[at+uint64(i)] = byte(part.Uint64() & math.MaxUint8)
	}
}

// MapBytes puts the bytes into memory from the address.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func (s *ArmState) MapBytes(at uint64, b []byte) {
	for i, c := range b {
		s.mem[at+uint64(i)] = c
	}
}

// ReadBytes gives len(b) bytes of memory from the address in b.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func (s *ArmState) ReadBytes(at uint64, b []byte) {
	for i := range b {
		b[i] = s.mem[at+uint64(i)]
	}
}

// FPCR gives FPCR: FPCR[].
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func (s *ArmState) FPCR() V {
	return s.fpcr
}

// SetFPCR sets FPCR.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func (s *ArmState) SetFPCR(x V) {
	s.fpcr = Fit(x, ArmCtlBits)
}

// FPSR gives FPSR.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func (s *ArmState) FPSR() V {
	return s.fpsr
}

// SetQC sets the saturation bit of FPSR: FPSR.QC = '1'.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func (s *ArmState) SetQC() {
	s.fpsr = s.fpsr.Set(FPSRQC, FPSRQC, N(1))
}

// Fit gives the low w bits of x as stored bits: a narrower x is zero-extended, an integer
// is taken in two's complement.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func Fit(x V, w int) V {
	return Stored(x.Bits(w), w, KU)
}

// Elem gives element e of size bits of x: Elem[x, e, size].
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func Elem(x V, e, size int) V {
	return Fit(x.Get(e*size+size-1, e*size), size)
}

// SetElem gives x with element e of size bits set to val: Elem[x, e, size] = val.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func SetElem(x V, e, size int, val V) V {
	return x.Set(e*size+size-1, e*size, Fit(val, size))
}

// SetSlice gives x with bits hi..lo set to val: x<hi:lo> = val.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func SetSlice(x V, hi, lo int, val V) V {
	return x.Set(hi, lo, Fit(val, hi-lo+1))
}

// Slice gives bits hi..lo of x, of an integer in two's complement: x<hi:lo>.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func Slice(x V, hi, lo int) V {
	return Fit(Stored(x.Bits(hi+1), hi+1, KU).Get(hi, lo), hi-lo+1)
}

// Bin gives the bits of a bit string of the pseudocode: '0101'.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func Bin(s string) V {
	n, _ := new(big.Int).SetString("0"+s, Radix)

	return Stored(n, len(s), KU)
}

// Zeros gives w bits of zero.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func Zeros(w int) V {
	return Vec(w, KU)
}

// Ones gives w bits of one.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func Ones(w int) V {
	return Stored(Mask(w), w, KU)
}

// Concat gives the bits of a above the bits of b: a:b.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func Concat(a, b V) V {
	out := new(big.Int).Lsh(a.Bits(a.w), uint(b.w))

	return Stored(out.Or(out, b.Bits(b.w)), a.w+b.w, KU)
}

// Replicate gives n copies of x side by side.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func Replicate(x V, n int) V {
	out := Zeros(0)
	for range n {
		out = Concat(out, x)
	}

	return out
}

// UInt gives the bits as an unsigned integer.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func UInt(x V) V {
	return IntV(x.Bits(x.w), false)
}

// SInt gives the bits as a signed integer.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func SInt(x V) V {
	n := x.Bits(x.w)
	if x.w > 0 && n.Bit(x.w-1) == 1 {
		n.Sub(n, new(big.Int).Lsh(big.NewInt(1), uint(x.w)))
	}

	return IntV(n, true)
}

// ArmInt gives the bits as an unsigned or a signed integer: Int(x, unsigned).
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func ArmInt(x V, unsigned bool) V { //nolint:revive // the argument of Int of the pseudocode
	if unsigned {
		return UInt(x)
	}

	return SInt(x)
}

// ArmShl shifts an integer left by n, or right (rounding down) when n is negative.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func ArmShl(x V, n int) V {
	v := IntOf(Num(x))
	if n >= 0 {
		return IntV(new(big.Int).Lsh(v, uint(n)), v.Sign() < 0)
	}

	return IntV(new(big.Int).Rsh(v, uint(-n)), v.Sign() < 0)
}

// ArmShr shifts an integer right by n, rounding down.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func ArmShr(x V, n int) V {
	return ArmShl(x, -n)
}

// ArmNot gives the bits inverted: NOT(x).
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func ArmNot(x V) V {
	return Stored(new(big.Int).Xor(x.Bits(x.w), Mask(x.w)), x.w, KU)
}

// ArmAnd gives a AND b, ArmOr a OR b, ArmEor a EOR b: bits of the width of the wider.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func ArmAnd(a, b V) V {
	w := max(a.w, b.w)

	return Stored(new(big.Int).And(a.Bits(w), b.Bits(w)), w, KU)
}

// ArmOr gives a OR b.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func ArmOr(a, b V) V {
	w := max(a.w, b.w)

	return Stored(new(big.Int).Or(a.Bits(w), b.Bits(w)), w, KU)
}

// ArmEor gives a EOR b.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func ArmEor(a, b V) V {
	w := max(a.w, b.w)

	return Stored(new(big.Int).Xor(a.Bits(w), b.Bits(w)), w, KU)
}

// LSL gives the bits shifted left by n, LSR shifted right, both in the width of x.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func LSL(x V, n int) V {
	return Fit(IntV(new(big.Int).Lsh(x.Bits(x.w), uint(n)), false), x.w)
}

// LSR gives the bits shifted right by n.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func LSR(x V, n int) V {
	return Stored(new(big.Int).Rsh(x.Bits(x.w), uint(n)), x.w, KU)
}

// ROR gives the bits rotated right by n, ROL rotated left.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func ROR(x V, n int) V {
	if x.w == 0 {
		return x
	}

	n %= x.w

	return ArmOr(LSR(x, n), LSL(x, x.w-n))
}

// ROL gives the bits rotated left by n.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func ROL(x V, n int) V {
	if x.w == 0 {
		return x
	}

	return ROR(x, x.w-n%x.w)
}

// ArmZeroExtend gives x zero-extended to w bits.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func ArmZeroExtend(x V, w int) V {
	return Fit(x, w)
}

// ArmSignExtend gives x sign-extended to w bits.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func ArmSignExtend(x V, w int) V {
	return Fit(SInt(x), w)
}

// BitReverse gives the bits in reverse order.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func BitReverse(x V) V {
	return ReverseBits(x, x.w)
}

// BitCount gives the number of bits set.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func BitCount(x V) int {
	n := 0
	for _, word := range x.Bits(x.w).Bits() {
		n += bits.OnesCount64(uint64(word))
	}

	return n
}

// CountLeadingZeroBits gives the number of zero bits above the highest bit set.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func CountLeadingZeroBits(x V) int {
	return x.w - x.Bits(x.w).BitLen()
}

// CountLeadingSignBits gives the number of bits below the top bit that equal it.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func CountLeadingSignBits(x V) int {
	return CountLeadingZeroBits(ArmEor(LSR(x, 1), Fit(x, x.w-1))) - 1
}

// IsZero tells whether every bit is zero.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func IsZero(x V) bool {
	return x.Bits(x.w).Sign() == 0
}

// ArmAbs gives the absolute value of an integer.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func ArmAbs(x V) V {
	return IntV(new(big.Int).Abs(IntOf(Num(x))), false)
}

// ArmMin gives the smaller integer, ArmMax the larger.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func ArmMin(a, b V) V {
	if IntOf(Num(a)).Cmp(IntOf(Num(b))) <= 0 {
		return a
	}

	return b
}

// ArmMax gives the larger integer.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func ArmMax(a, b V) V {
	if IntOf(Num(a)).Cmp(IntOf(Num(b))) >= 0 {
		return a
	}

	return b
}

// SatQ saturates an integer to n bits, unsigned or signed, and tells whether it did.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func SatQ(x V, n int, unsigned bool) (V, bool) { //nolint:revive // as SatQ of the pseudocode
	if unsigned {
		return UnsignedSatQ(x, n)
	}

	return SignedSatQ(x, n)
}

// SignedSatQ saturates an integer to a signed integer of n bits, and tells whether it did.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func SignedSatQ(x V, n int) (V, bool) {
	lo, hi := SignedRange(n)

	return Clamp(x, n, lo, hi)
}

// UnsignedSatQ saturates an integer to an unsigned integer of n bits, and tells whether
// it did.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func UnsignedSatQ(x V, n int) (V, bool) {
	return Clamp(x, n, new(big.Int), Mask(n))
}

// Clamp gives the integer, held between lo and hi, in n bits, and tells whether it was
// outside.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func Clamp(x V, n int, lo, hi *big.Int) (V, bool) {
	v := IntOf(Num(x))

	switch {
	case v.Cmp(lo) < 0:
		return Fit(IntV(lo, true), n), true
	case v.Cmp(hi) > 0:
		return Fit(IntV(hi, false), n), true
	}

	return Fit(IntV(v, v.Sign() < 0), n), false
}

// PolynomialMult gives the carry-less product of a and b, of their widths added.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func PolynomialMult(a, b V) V {
	var (
		x   = a.Bits(a.w)
		y   = b.Bits(b.w)
		out = new(big.Int)
	)

	for i := range b.w {
		if y.Bit(i) == 1 {
			out.Xor(out, new(big.Int).Lsh(x, uint(i)))
		}
	}

	return Stored(out, a.w+b.w, KU)
}

// DivFloor gives a/b rounded down, ModFloor the remainder that has the sign of b: DIV and
// MOD of the pseudocode.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func DivFloor(a, b int) int {
	q := a / b
	if (a%b != 0) && ((a < 0) != (b < 0)) {
		q--
	}

	return q
}

// ModFloor gives a MOD b.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func ModFloor(a, b int) int {
	return a - b*DivFloor(a, b)
}

// Pow2 gives 2^n as an integer.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func Pow2(n int) V {
	return IntV(new(big.Int).Lsh(big.NewInt(1), uint(max(n, 0))), false)
}

// ArmWidth gives the width of the result of an operation on a and b: the wider of the
// stored ones, or 0 when both are computed integers.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func ArmWidth(a, b V) int {
	return max(a.w, b.w)
}

// ArmExact gives an integer result, kept in the width w when w is not 0: the arithmetic of
// bits is modulo 2^w.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func ArmExact(n *big.Int, w int) V {
	if w > 0 {
		return Fit(IntV(n, n.Sign() < 0), w)
	}

	return IntV(n, n.Sign() < 0)
}

// ArmAdd gives a + b: of integers exact, of bits modulo 2^width.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func ArmAdd(a, b V) V {
	return ArmExact(new(big.Int).Add(IntOf(Num(a)), IntOf(Num(b))), ArmWidth(a, b))
}

// ArmSub gives a - b: of integers exact, of bits modulo 2^width.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func ArmSub(a, b V) V {
	return ArmExact(new(big.Int).Sub(IntOf(Num(a)), IntOf(Num(b))), ArmWidth(a, b))
}

// ArmMul gives a * b: of integers exact, of bits modulo 2^width.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func ArmMul(a, b V) V {
	return ArmExact(new(big.Int).Mul(IntOf(Num(a)), IntOf(Num(b))), ArmWidth(a, b))
}

// ArmDiv gives a DIV b, rounded down; DivMod of big rounds so that the remainder is not
// negative, one more than rounding down when b is negative.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func ArmDiv(a, b V) V {
	q, m := new(big.Int).DivMod(IntOf(Num(a)), IntOf(Num(b)), new(big.Int))
	if m.Sign() != 0 && IntOf(Num(b)).Sign() < 0 {
		q.Sub(q, big.NewInt(1))
	}

	return ArmExact(q, 0)
}

// ArmMod gives a MOD b, of the sign of b.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func ArmMod(a, b V) V {
	return ArmSub(a, ArmMul(b, ArmDiv(a, b)))
}

// ArmNeg gives -a as an integer.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func ArmNeg(a V) V {
	return ArmExact(new(big.Int).Neg(IntOf(Num(a))), 0)
}

// ArmPow gives a^b as an integer.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func ArmPow(a, b V) V {
	return ArmExact(new(big.Int).Exp(IntOf(Num(a)), IntOf(Num(b)), nil), 0)
}

// ArmCmp compares a and b as integers, stored bits unsigned: -1, 0 or +1.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func ArmCmp(a, b V) int {
	return IntOf(Num(a)).Cmp(IntOf(Num(b)))
}

// IfBool gives yes when cond holds, else no: the ?: operator of truth values.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func IfBool(cond, yes, no bool) bool { //nolint:revive // the ?: operator of the pseudocode
	if cond {
		return yes
	}

	return no
}
