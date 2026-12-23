package internal

import (
	"math/big"
	"math/bits"
)

// The fields of the immediate of PCMPxSTRx: words (else bytes), signed elements, the
// aggregation, the polarity, and the choice of the output (the most significant index,
// or a mask of elements).
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
const (
	StrWords     = 1
	StrSigned    = 2
	StrAggShift  = 2
	StrPolShift  = 4
	StrMostSig   = 0x40
	StrFieldMask = 3
)

// The aggregations of PCMPxSTRx.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
const (
	StrEqualAny = iota
	StrRanges
	StrEqualEach
	StrEqualOrdered
)

// The polarities of PCMPxSTRx.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
const (
	StrPositive = iota
	StrNegative
	StrMaskedPositive
	StrMaskedNegative
)

// The bits and the bytes of a string of PCMPxSTRx.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
const (
	StrBits  = 128
	StrBytes = 16
)

// StrResult is the result of PCMPxSTRx: IntRes2 (a bit for each element of b), the
// number of elements, and the lengths of the strings.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
type StrResult struct {
	res  uint
	n    int
	lenA int
	lenB int
}

// StrOperand is a string operand of PCMPxSTRx: its value and its length (ImplicitLen
// when it ends at its first zero element).
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
type StrOperand struct {
	x      V
	length int
}

// StrCompare is a comparison of PCMPxSTRx: the elements of the strings, their number,
// the lengths of the strings and the aggregation.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
type StrCompare struct {
	ea, eb     []int64
	n          int
	lenA, lenB int
	agg        int
}

// StrElems gives the elements of a string as the immediate imm of PCMPxSTRx chooses:
// bytes or words, signed or unsigned.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func StrElems(x V, imm int) []int64 {
	var (
		n   = StrBytes >> (imm & StrWords)
		w   = StrBits / n
		raw = x.Bits(StrBits)
		out = make([]int64, n)
	)

	for i := range n {
		e := new(big.Int).Rsh(raw, uint(i*w))
		e.And(e, Mask(w))

		v := e.Int64()
		if imm&StrSigned != 0 && v>>(w-1) != 0 {
			v -= 1 << w
		}

		out[i] = v
	}

	return out
}

// StrLen gives the length of a string: up to its first zero element (la < 0), or the
// absolute value of la limited to n.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func StrLen(elems []int64, la int) int {
	if la >= 0 {
		return min(la, len(elems))
	}

	for i, e := range elems {
		if e == 0 {
			return i
		}
	}

	return len(elems)
}

// PCmpStr compares the strings a and b as PCMPxSTRx does with the immediate imm.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func PCmpStr(a, b StrOperand, imm int) StrResult {
	var (
		ea, eb = StrElems(a.x, imm), StrElems(b.x, imm)
		c      = StrCompare{
			ea:   ea,
			eb:   eb,
			n:    len(ea),
			lenA: StrLen(ea, AbsLen(a.length)),
			lenB: StrLen(eb, AbsLen(b.length)),
			agg:  imm >> StrAggShift & StrFieldMask,
		}
		out = StrResult{res: 0, n: c.n, lenA: c.lenA, lenB: c.lenB}
	)

	for j := range c.n {
		if c.Hit(j) {
			out.res |= 1 << j
		}
	}

	switch imm >> StrPolShift & StrFieldMask {
	case StrNegative:
		out.res ^= uint(1)<<c.n - 1
	case StrMaskedNegative:
		out.res ^= uint(1)<<out.lenB - 1
	}

	return out
}

// Hit gives bit j of IntRes1: the aggregation of the matches for element j of b.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func (c StrCompare) Hit(j int) bool {
	switch c.agg {
	case StrEqualAny:
		return c.AnyMatch(j)
	case StrRanges:
		return c.InRange(j)
	case StrEqualEach:
		return c.Match(j, j)
	}

	return c.Ordered(j)
}

// AnyMatch tells whether element j of b matches any element of a.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func (c StrCompare) AnyMatch(j int) bool {
	for i := range c.n {
		if c.Match(i, j) {
			return true
		}
	}

	return false
}

// InRange tells whether element j of b is in any range of a (pairs of elements).
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func (c StrCompare) InRange(j int) bool {
	for i := 0; i+1 < c.n; i += 2 {
		if c.Match(i, j) && c.Match(i+1, j) {
			return true
		}
	}

	return false
}

// Ordered tells whether the string a occurs in b at element j.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func (c StrCompare) Ordered(j int) bool {
	for k := 0; j+k < c.n; k++ {
		if !c.Match(k, j+k) {
			return false
		}
	}

	return true
}

// Match gives BoolRes[i][j]: element i of a against element j of b, with the results for
// elements past the ends.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func (c StrCompare) Match(i, j int) bool {
	validA, validB := i < c.lenA, j < c.lenB

	switch {
	case validA && validB:
		return c.Compare(i, j)
	case validA:
		return false
	case validB:
		return c.agg == StrEqualOrdered
	}

	return c.agg == StrEqualEach || c.agg == StrEqualOrdered
}

// Compare compares element i of a with element j of b: a bound of a range (the even
// elements of a are lower bounds) or an equality.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func (c StrCompare) Compare(i, j int) bool {
	switch {
	case c.agg != StrRanges:
		return c.ea[i] == c.eb[j]
	case i&1 == 0:
		return c.eb[j] >= c.ea[i]
	}

	return c.eb[j] <= c.ea[i]
}

// AbsLen gives the length of an explicit string, which counts its absolute value; an
// implicit length stays below zero.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func AbsLen(l int) int {
	if l == ImplicitLen {
		return l
	}

	return max(l, -l)
}

// ImplicitLen is the length of a string that ends at its first zero element: below every
// explicit length (an int32).
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
const (
	ImplicitLen = -1 << 40
)

// Index gives the index output: the least or most significant bit of the result, or the
// number of elements when it has none.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func (r StrResult) Index(imm int) V {
	switch {
	case r.res == 0:
		return N(r.n)
	case imm&StrMostSig != 0:
		return N(bits.Len(r.res) - 1)
	}

	return N(bits.TrailingZeros(r.res))
}

// Mask gives the mask output: the bits of the result, or each bit as a whole element.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func (r StrResult) Mask(imm int) V {
	if imm&StrMostSig == 0 {
		return Stored(new(big.Int).SetUint64(uint64(r.res)), StrBits, KU)
	}

	var (
		w   = StrBits / r.n
		out = new(big.Int)
	)

	for j := range r.n {
		if r.res>>j&1 != 0 {
			out.Or(out, new(big.Int).Lsh(Mask(w), uint(j*w)))
		}
	}

	return Stored(out, StrBits, KU)
}

// The flags of PCMPxSTRx: CF, ZF, SF, OF, and the A condition (CF and ZF clear).
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
const (
	StrFlagC = iota
	StrFlagZ
	StrFlagS
	StrFlagO
	StrFlagA
)

// Flag gives a flag of the result.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func (r StrResult) Flag(f int) V {
	switch f {
	case StrFlagC:
		return Bool(r.res != 0)
	case StrFlagZ:
		return Bool(r.lenB < r.n)
	case StrFlagS:
		return Bool(r.lenA < r.n)
	case StrFlagO:
		return Bool(r.res&1 != 0)
	}

	return Bool(r.res == 0 && r.lenB == r.n)
}

// IStr compares two strings that end at a zero element.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func IStr(a, b, imm V) StrResult {
	return PCmpStr(
		StrOperand{x: a, length: ImplicitLen},
		StrOperand{x: b, length: ImplicitLen},
		imm.Int(),
	)
}

// The places of the arguments of PCMPESTRx: the string a and its length, the string b
// and its length, and the immediate.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
const (
	EStrA = iota
	EStrLenA
	EStrB
	EStrLenB
	EStrImm
)

// EStr compares two strings of explicit lengths: the arguments of PCMPESTRx.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func EStr(args []V) StrResult {
	var (
		a = StrOperand{x: args[EStrA], length: Signed(args[EStrLenA]).Int()}
		b = StrOperand{x: args[EStrB], length: Signed(args[EStrLenB]).Int()}
	)

	return PCmpStr(a, b, args[EStrImm].Int())
}

// PCMPISTRI gives the index of PCMPISTRI.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func PCMPISTRI(a, b, imm V) V {
	return IStr(a, b, imm).Index(imm.Int())
}

// PCMPISTRM gives the mask of PCMPISTRM.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func PCMPISTRM(a, b, imm V) V {
	return IStr(a, b, imm).Mask(imm.Int())
}

// PCMPISTRA gives the A condition of PCMPISTRI.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func PCMPISTRA(a, b, imm V) V {
	return IStr(a, b, imm).Flag(StrFlagA)
}

// PCMPISTRC gives CF of PCMPISTRI.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func PCMPISTRC(a, b, imm V) V {
	return IStr(a, b, imm).Flag(StrFlagC)
}

// PCMPISTRO gives OF of PCMPISTRI.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func PCMPISTRO(a, b, imm V) V {
	return IStr(a, b, imm).Flag(StrFlagO)
}

// PCMPISTRS gives SF of PCMPISTRI.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func PCMPISTRS(a, b, imm V) V {
	return IStr(a, b, imm).Flag(StrFlagS)
}

// PCMPISTRZ gives ZF of PCMPISTRI.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func PCMPISTRZ(a, b, imm V) V {
	return IStr(a, b, imm).Flag(StrFlagZ)
}

// PCMPESTRI gives the index of PCMPESTRI; its arguments are a, la, b, lb and imm.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func PCMPESTRI(args ...V) V {
	return EStr(args).Index(args[EStrImm].Int())
}

// PCMPESTRM gives the mask of PCMPESTRM; its arguments are a, la, b, lb and imm.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func PCMPESTRM(args ...V) V {
	return EStr(args).Mask(args[EStrImm].Int())
}

// PCMPESTRA gives the A condition of PCMPESTRI; its arguments are a, la, b, lb and imm.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func PCMPESTRA(args ...V) V {
	return EStr(args).Flag(StrFlagA)
}

// PCMPESTRC gives CF of PCMPESTRI; its arguments are a, la, b, lb and imm.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func PCMPESTRC(args ...V) V {
	return EStr(args).Flag(StrFlagC)
}

// PCMPESTRO gives OF of PCMPESTRI; its arguments are a, la, b, lb and imm.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func PCMPESTRO(args ...V) V {
	return EStr(args).Flag(StrFlagO)
}

// PCMPESTRS gives SF of PCMPESTRI; its arguments are a, la, b, lb and imm.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func PCMPESTRS(args ...V) V {
	return EStr(args).Flag(StrFlagS)
}

// PCMPESTRZ gives ZF of PCMPESTRI; its arguments are a, la, b, lb and imm.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func PCMPESTRZ(args ...V) V {
	return EStr(args).Flag(StrFlagZ)
}
