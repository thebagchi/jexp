// Package internal is the runtime that the Go equivalents of the intrinsics of package
// simd use: the values, operators and helpers of the pseudocode of the Intel Intrinsics
// Guide and of the Arm architecture.
//
// No benchmark: the models do not use package simd/arch (go list -deps ./gpt).
package internal

import (
	"math/big"
)

// Kind is how stored bits read in arithmetic: KU for unsigned integers (and bits with no
// type), a signed integer of a width, or a float format.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
type Kind uint8

// The kinds.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
const (
	KU Kind = iota
	KS8
	KS16
	KS32
	KS64
	KF16
	KBF16
	KF32
	KF64
)

// KindBits gives the width of a kind, or 0 for KU.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func KindBits(k Kind) int {
	switch k {
	case KS8:
		return ByteBits
	case KS16, KF16, KBF16:
		return WordBits
	case KS32, KF32:
		return DwordBits
	case KS64, KF64:
		return QwordBits
	case KU:
	}

	return 0
}

// The widths of the integers and floats of the pseudocode.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
const (
	ByteBits  = 8
	WordBits  = 16
	DwordBits = 32
	QwordBits = 64
)

// IsFloat tells whether the kind is a float format.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func IsFloat(k Kind) bool {
	return k == KF16 || k == KBF16 || k == KF32 || k == KF64
}

// IsSigned tells whether the kind is a signed integer.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func IsSigned(k Kind) bool {
	return k == KS8 || k == KS16 || k == KS32 || k == KS64
}

// V is a value of the pseudocode. A stored value (w > 0) is w bits in n, whose slices
// read as kind k when they have its width. A computed integer (w == 0, r == nil) is the
// exact value n, signed when it comes from a signed operand. A computed float is the
// exact value r. An address also points into a memory.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
type V struct {
	n      *big.Int
	r      *Real
	w      int
	k      Kind
	signed bool
	mem    *Mem
}

// N gives the integer value of a Go integer.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func N(x int) V {
	return V{n: big.NewInt(int64(x)), r: nil, w: 0, k: KU, signed: x < 0, mem: nil}
}

// Hex gives the integer value of a hexadecimal or binary constant of any size.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func Hex(s string) V {
	n, ok := new(big.Int).SetString(s, 0)
	if !ok {
		n = new(big.Int)
	}

	return V{n: n, r: nil, w: 0, k: KU, signed: false, mem: nil}
}

// IntV gives a computed integer.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func IntV(n *big.Int, signed bool) V {
	return V{n: n, r: nil, w: 0, k: KU, signed: signed, mem: nil}
}

// RealV gives a computed float.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func RealV(r *Real) V {
	return V{n: nil, r: r, w: 0, k: KU, signed: false, mem: nil}
}

// Stored gives w stored bits of kind k.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func Stored(n *big.Int, w int, k Kind) V {
	return V{n: new(big.Int).And(n, Mask(w)), r: nil, w: w, k: k, signed: false, mem: nil}
}

// Var gives a new variable of the pseudocode: no bits yet, no kind.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func Var() V {
	return Stored(new(big.Int), 0, KU)
}

// Vec gives a stored value of width w and kind k, all zero: the result of an intrinsic.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func Vec(w int, k Kind) V {
	return Stored(new(big.Int), w, k)
}

// Mask gives the integer with the low w bits set.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func Mask(w int) *big.Int {
	m := new(big.Int).Lsh(big.NewInt(1), uint(max(w, 0)))

	return m.Sub(m, big.NewInt(1))
}

// Width gives the number of bits of a stored value (MAX is Width()-1).
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func (v V) Width() int {
	return v.w
}

// IsStored tells whether the value is stored bits.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func (v V) IsStored() bool {
	return v.r == nil && v.w > 0
}

// Get gives bits hi..lo of the value; they read as the kind of the value when they
// have its width.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func (v V) Get(hi, lo int) V {
	return v.GetK(hi, lo, v.k)
}

// GetK gives bits hi..lo of the value, which read as kind k when they have its width.
// A lane of a signed kind reads as signed: the data gives some vectors of signed bytes the
// element type of signed quadwords.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func (v V) GetK(hi, lo int, k Kind) V {
	if hi < lo || lo < 0 {
		return Stored(new(big.Int), 0, k)
	}

	bits := new(big.Int).Rsh(v.Bits(max(v.w, hi+1)), uint(lo))

	if w := hi - lo + 1; IsSigned(k) && KindBits(k) != w {
		k = SignedKind(w, k)
	}

	return Stored(bits, hi-lo+1, k)
}

// SignedKind gives the signed kind of w bits, or k when there is none.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func SignedKind(w int, k Kind) Kind {
	for _, s := range []Kind{KS8, KS16, KS32, KS64} {
		if KindBits(s) == w {
			return s
		}
	}

	return k
}

// Bit gives bit i of the value.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func (v V) Bit(i int) V {
	return v.Get(i, i)
}

// Set gives the value with bits hi..lo set to x, written in the kind of the value when
// it is a float of that width.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func (v V) Set(hi, lo int, x V) V {
	return v.SetK(hi, lo, x, v.k)
}

// SetK gives the value with bits hi..lo set to x, a float written in format k when k is
// a float of that width. A variable with no kind takes the kind of a float or of a
// signed integer that fills it.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func (v V) SetK(hi, lo int, x V, k Kind) V {
	if hi < lo || lo < 0 {
		return v
	}

	var (
		w    = hi - lo + 1
		bits = x.Encode(w, k)
		out  = new(big.Int).Set(v.Bits(max(v.w, hi+1)))
	)

	out.AndNot(out, new(big.Int).Lsh(Mask(w), uint(lo)))
	out.Or(out, new(big.Int).Lsh(bits, uint(lo)))

	kind := v.k
	if kind == KU {
		kind = x.KindFor(w)
	}

	return Stored(out, max(v.w, hi+1), kind)
}

// SetBit gives the value with bit i set to x.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func (v V) SetBit(i int, x V) V {
	return v.Set(i, i, x)
}

// KindFor gives the kind that a variable with no kind takes when x fills w of its bits:
// the format of a float, a signed integer of width w, or KU.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func (v V) KindFor(w int) Kind {
	switch {
	case v.r != nil:
		return FloatKindFor(v.r.format, w)
	case v.IsStored() && KindBits(v.k) == w:
		return v.k
	case v.signed:
		for _, k := range []Kind{KS8, KS16, KS32, KS64} {
			if KindBits(k) == w {
				return k
			}
		}
	}

	return KU
}

// FloatKindFor gives the format of a float written in w bits: its own format when it
// has that width, else the usual format of the width.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func FloatKindFor(format Kind, w int) Kind {
	if KindBits(format) == w {
		return format
	}

	switch w {
	case WordBits:
		return KF16
	case DwordBits:
		return KF32
	case QwordBits:
		return KF64
	}

	return KU
}

// Bits gives the bits of the value as an unsigned integer of w bits: stored bits, the
// two's complement of an integer, or the encoding of a float in its format.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func (v V) Bits(w int) *big.Int {
	switch {
	case v.r != nil:
		return EncodeReal(v.r, FloatKindFor(v.r.format, w), w)
	case v.n == nil:
		return new(big.Int)
	}

	return new(big.Int).And(v.n, Mask(w))
}

// Encode gives the bits of the value for a field of w bits whose kind is k: a float
// rounds to format k (when k is a float of width w) or to the format of the width.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func (v V) Encode(w int, k Kind) *big.Int {
	if v.r != nil {
		format := v.r.format
		if IsFloat(k) && KindBits(k) == w {
			format = k
		}

		return EncodeReal(v.r, FloatKindFor(format, w), w)
	}

	return v.Bits(w)
}

// Num gives the value for arithmetic: stored bits of a float or signed kind with its
// width read as that kind, other stored bits as an unsigned integer, a computed value as
// it is.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func Num(v V) V {
	if !v.IsStored() {
		if v.n == nil && v.r == nil {
			return N(0)
		}

		return v
	}

	switch {
	case IsFloat(v.k) && KindBits(v.k) == v.w:
		return RealV(DecodeReal(v.n, v.k))
	case IsSigned(v.k) && KindBits(v.k) == v.w:
		n := new(big.Int).Set(v.n)
		if n.Bit(v.w-1) == 1 {
			n.Sub(n, new(big.Int).Lsh(big.NewInt(1), uint(v.w)))
		}

		return V{n: n, r: nil, w: 0, k: KU, signed: true, mem: v.mem}
	}

	return V{n: new(big.Int).Set(v.n), r: nil, w: 0, k: KU, signed: false, mem: v.mem}
}

// Int gives the value as a Go integer: an index or a count.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func (v V) Int() int {
	x := Num(v)
	if x.r != nil {
		return int(x.r.Int64())
	}

	return int(x.n.Int64())
}

// B tells whether the value is not zero: a condition.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func (v V) B() bool {
	x := Num(v)
	if x.r != nil {
		return x.r.nan || x.r.f.Sign() != 0
	}

	return x.n.Sign() != 0
}

// Bool gives 1 for true and 0 for false.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func Bool(b bool) V { //nolint:revive // b is a truth value of the pseudocode, not a flag
	if b {
		return N(1)
	}

	return N(0)
}

// If gives yes when the condition holds, else no.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func If(cond bool, yes, no V) V { //nolint:revive // the ?: operator of the pseudocode
	if cond {
		return yes
	}

	return no
}

// IfInt gives yes when the condition holds, else no.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func IfInt(cond bool, yes, no int) int { //nolint:revive // the ?: operator of the pseudocode
	if cond {
		return yes
	}

	return no
}
