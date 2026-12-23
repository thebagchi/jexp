package internal

import (
	"math/big"
)

// IsReal tells whether a number is a float.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func IsReal(x V) bool {
	return Num(x).r != nil
}

// IntOf gives the integer of a value for an integer operation: the number of an
// integer, the bits of stored bits, or the bits of a float in its format.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func IntOf(x V) *big.Int {
	switch {
	case x.IsStored():
		return x.n
	case x.r != nil:
		return EncodeReal(x.r, x.r.format, KindBits(x.r.format))
	case x.n == nil:
		return new(big.Int)
	}

	return x.n
}

// Joined gives the result of an integer operation on a and b: signed when one of them
// is, and an address when one of them is.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func Joined(n *big.Int, a, b V) V {
	out := IntV(n, a.signed || b.signed || IsStoredSigned(a) || IsStoredSigned(b))
	out.mem = a.mem

	if out.mem == nil {
		out.mem = b.mem
	}

	return out
}

// IsStoredSigned tells whether stored bits read as a signed integer.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func IsStoredSigned(x V) bool {
	return x.IsStored() && IsSigned(x.k) && KindBits(x.k) == x.w
}

// RealOp applies an exact float operation; a NaN operand gives a NaN. The result has
// the format of the operands.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func RealOp(a, b V, op func(z, x, y *big.Float) *big.Float, nan func(x, y *big.Float) bool) V {
	var (
		x, y   = RealOfV(a), RealOfV(b)
		format = JoinFormat(x.format, y.format)
	)

	switch {
	case x.nan || y.nan:
		return RealV(PickNaN(x, y).WithFormat(format))
	case nan(x.f, y.f):
		return RealV(NaNReal(format))
	}

	return RealV(&Real{f: op(NewFloat(), x.f, y.f), nan: false, format: format, payload: 0})
}

// PickNaN gives the NaN that an operation on x and y gives, as SSE and AVX do: the first
// operand when it is a NaN, else the second.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func PickNaN(x, y *Real) *Real {
	if x.nan {
		return x
	}

	return y
}

// JoinFormat gives the format of the result of an operation on floats of formats f and
// g: the format of the one that has one, the wider when both have.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func JoinFormat(f, g Kind) Kind {
	switch {
	case !IsFloat(f):
		return g
	case !IsFloat(g) || KindBits(f) >= KindBits(g):
		return f
	}

	return g
}

// Round gives a computed float rounded to its format, as an instruction rounds the
// result of each operation; other values stay as they are.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func Round(x V) V {
	if x.r == nil || !IsFloat(x.r.format) {
		return x
	}

	return RealV(Rounded(x.r, x.r.format))
}

// Add gives a + b, rounded to the format of the operands.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func Add(a, b V) V {
	return Round(AddExact(a, b))
}

// Sub gives a - b, rounded to the format of the operands.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func Sub(a, b V) V {
	return Round(SubExact(a, b))
}

// Mul gives a * b, rounded to the format of the operands.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func Mul(a, b V) V {
	return Round(MulExact(a, b))
}

// Div gives a / b, rounded to the format of the operands.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func Div(a, b V) V {
	return Round(DivExact(a, b))
}

// AddExact gives a + b exactly: the operations of the fused instructions do not round.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func AddExact(a, b V) V {
	if IsReal(a) || IsReal(b) {
		return RealOp(a, b, (*big.Float).Add, func(x, y *big.Float) bool {
			return x.IsInf() && y.IsInf() && x.Signbit() != y.Signbit()
		})
	}

	x, y := Num(a), Num(b)

	return Joined(new(big.Int).Add(x.n, y.n), x, y)
}

// SubExact gives a - b exactly.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func SubExact(a, b V) V {
	if IsReal(a) || IsReal(b) {
		return RealOp(a, b, (*big.Float).Sub, func(x, y *big.Float) bool {
			return x.IsInf() && y.IsInf() && x.Signbit() == y.Signbit()
		})
	}

	x, y := Num(a), Num(b)

	return Joined(new(big.Int).Sub(x.n, y.n), x, y)
}

// MulExact gives a * b exactly.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func MulExact(a, b V) V {
	if IsReal(a) || IsReal(b) {
		return RealOp(a, b, (*big.Float).Mul, func(x, y *big.Float) bool {
			return x.IsInf() && y.Sign() == 0 || y.IsInf() && x.Sign() == 0
		})
	}

	x, y := Num(a), Num(b)

	return Joined(new(big.Int).Mul(x.n, y.n), x, y)
}

// DivExact gives a / b exactly: a float quotient, or an integer quotient toward zero.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func DivExact(a, b V) V {
	if IsReal(a) || IsReal(b) {
		return RealOp(a, b, (*big.Float).Quo, func(x, y *big.Float) bool {
			return x.Sign() == 0 && y.Sign() == 0 || x.IsInf() && y.IsInf()
		})
	}

	x, y := Num(a), Num(b)
	if y.n.Sign() == 0 {
		return N(0)
	}

	return Joined(new(big.Int).Quo(x.n, y.n), x, y)
}

// Mod gives the remainder of a / b, with the sign of a.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func Mod(a, b V) V {
	x, y := Num(a), Num(b)
	if x.r != nil || y.r != nil || y.n.Sign() == 0 {
		return N(0)
	}

	return Joined(new(big.Int).Rem(x.n, y.n), x, y)
}

// Neg gives -a.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func Neg(a V) V {
	x := Num(a)
	if x.r != nil {
		r := x.r

		return RealV(
			&Real{
				f:       NewFloat().Neg(r.f),
				nan:     r.nan,
				format:  r.format,
				payload: r.payload,
			},
		)
	}

	return IntV(new(big.Int).Neg(x.n), true)
}

// Shift gives the shift count of a value, at most MaxShift.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func Shift(b V) uint {
	n := Num(b)
	if n.r != nil || n.n.Sign() < 0 {
		return 0
	}

	if !n.n.IsInt64() {
		return MaxShift
	}

	return uint(min(max(n.n.Int64(), 0), MaxShift))
}

// MaxShift is the largest shift count; larger counts shift every bit out.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
const (
	MaxShift = 4096
)

// Shl gives a << b.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func Shl(a, b V) V {
	x := Num(a)

	return Joined(new(big.Int).Lsh(IntOf(x), Shift(b)), x, N(0))
}

// Shr gives a >> b: arithmetic for a signed value.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func Shr(a, b V) V {
	x := Num(a)

	return Joined(new(big.Int).Rsh(IntOf(x), Shift(b)), x, N(0))
}

// And gives the bitwise and of a and b.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func And(a, b V) V {
	return Joined(new(big.Int).And(IntOf(a), IntOf(b)), a, b)
}

// Or gives the bitwise or of a and b.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func Or(a, b V) V {
	return Joined(new(big.Int).Or(IntOf(a), IntOf(b)), a, b)
}

// Xor gives the bitwise exclusive or of a and b.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func Xor(a, b V) V {
	return Joined(new(big.Int).Xor(IntOf(a), IntOf(b)), a, b)
}

// Not gives the bitwise not of a: of its width when it is stored, else of the infinite
// two's complement.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func Not(a V) V {
	if a.IsStored() {
		return Stored(new(big.Int).Xor(a.n, Mask(a.w)), a.w, KU)
	}

	return IntV(new(big.Int).Not(IntOf(a)), true)
}

// LogicalNot gives 1 when a is zero, else 0.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func LogicalNot(a V) V {
	return Bool(!a.B())
}

// Compare compares two numbers: -1, 0 or 1, and false when one of them is a NaN.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func Compare(a, b V) (int, bool) {
	if IsReal(a) || IsReal(b) {
		x, y := RealOfV(a), RealOfV(b)
		if x.nan || y.nan {
			return 0, false
		}

		return x.f.Cmp(y.f), true
	}

	return Num(a).n.Cmp(Num(b).n), true
}

// Eq gives a == b; a NaN is not equal to anything.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func Eq(a, b V) V {
	c, ok := Compare(a, b)

	return Bool(ok && c == 0)
}

// Ne gives a != b.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func Ne(a, b V) V {
	c, ok := Compare(a, b)

	return Bool(!ok || c != 0)
}

// Lt gives a < b.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func Lt(a, b V) V {
	c, ok := Compare(a, b)

	return Bool(ok && c < 0)
}

// Le gives a <= b.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func Le(a, b V) V {
	c, ok := Compare(a, b)

	return Bool(ok && c <= 0)
}

// Gt gives a > b.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func Gt(a, b V) V {
	c, ok := Compare(a, b)

	return Bool(ok && c > 0)
}

// Ge gives a >= b.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func Ge(a, b V) V {
	c, ok := Compare(a, b)

	return Bool(ok && c >= 0)
}

// Cmp applies the compare predicate op: one of the _CMP_ predicates of the floats, or
// CmpIntBase plus an _MM_CMPINT_ predicate of the integers. Bit 4 of a float predicate
// only chooses whether a quiet NaN signals, which does not change the result.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func Cmp(a, op, b V) V {
	p := op.Int()
	if p >= CmpIntBase {
		return CmpInt(a, p-CmpIntBase, b)
	}

	c, ord := Compare(a, b)

	return Bool(CmpFloat(c, ord, p&CmpPredMask))
}

// CmpFloat applies a _CMP_ predicate without the signaling bit to the result c of a
// compare, ordered (ord) or not: bit 2 negates the predicate, bit 3 makes the relations
// true when the floats are unordered.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func CmpFloat(c int, ord bool, p int) bool {
	switch {
	case p&CmpNegate != 0:
		return !CmpFloat(c, ord, p&^CmpNegate)
	case p == CmpUNORD:
		return !ord
	case p == CmpFALSE:
		return false
	case !ord:
		return p&CmpUnordTrue != 0
	}

	return Relation(c, p&CmpRelMask)
}

// Relation applies a relation of the _CMP_ predicates (CmpEQ, CmpLT, CmpLE) to the result
// c of a compare.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func Relation(c, rel int) bool {
	switch rel {
	case CmpEQ:
		return c == 0
	case CmpLT:
		return c < 0
	}

	return c <= 0
}

// The _CMP_ predicates of the floats without the signaling bit.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
const (
	CmpEQ = iota
	CmpLT
	CmpLE
	CmpUNORD
	CmpNEQ
	CmpNLT
	CmpNLE
	CmpORD
	CmpEQUQ
	CmpNGE
	CmpNGT
	CmpFALSE
	CmpNEQOQ
	CmpGE
	CmpGT
	CmpTRUE
)

// CmpPredMask is the mask of a _CMP_ predicate without the signaling bit; the bit that
// negates a predicate, the bit that makes its relation true for unordered floats, and the
// mask of the relation.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
const (
	CmpPredMask  = 15
	CmpNegate    = 4
	CmpUnordTrue = 8
	CmpRelMask   = 3
)

// CmpInt applies an _MM_CMPINT_ predicate.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func CmpInt(a V, p int, b V) V {
	c, _ := Compare(a, b)

	switch p {
	case CmpIntEQ:
		return Bool(c == 0)
	case CmpIntLT:
		return Bool(c < 0)
	case CmpIntLE:
		return Bool(c <= 0)
	case CmpIntFALSE:
		return N(0)
	case CmpIntNE:
		return Bool(c != 0)
	case CmpIntNLT:
		return Bool(c >= 0)
	case CmpIntNLE:
		return Bool(c > 0)
	}

	return N(1)
}

// The _MM_CMPINT_ predicates, after CmpIntBase.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
const (
	CmpIntEQ = iota
	CmpIntLT
	CmpIntLE
	CmpIntFALSE
	CmpIntNE
	CmpIntNLT
	CmpIntNLE
	CmpIntTRUE
)

// CmpIntBase is the code of the first _MM_CMPINT_ predicate for Cmp, after the _CMP_
// predicates.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
const (
	CmpIntBase = 64
)
