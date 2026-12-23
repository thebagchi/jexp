package x86

import (
	"fmt"
	"io"
	"regexp"
)

// The kinds of the other C functions of a unit: AltUntied has the pad parameter, so that
// the result has a register of its own; AltAcc has the accumulator c of an FMA first, so
// that the result is in c (the 231 form, c = a*b + c).
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
const (
	AltUntied = "u"
	AltAcc    = "c"
	AccParam  = "c"
)

// FMARe matches the FMA intrinsics, with or without a mask: fmadd, fmsub, fnmadd,
// fnmsub, fmaddsub, fmsubadd, and the complex fmadd and fcmadd.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
var (
	FMARe = regexp.MustCompile(`^_mm\d*_(mask[z3]?_)?f(c)?n?m(add|sub)(sub|add)?_`)
)

// Alt is another C function of a unit, of a kind.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
type Alt struct {
	base *Unit
	unit *Unit
	kind string
}

// AltUnits gives the other C functions of the units: an untied one for each unit with a
// vector result and a vector parameter, and one with c first for each FMA.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func AltUnits(units []*Unit) []Alt {
	var alts []Alt

	for _, u := range units {
		if IsVecType(u.in.ret.ctype) && VecParam(u.in) {
			alt := *u
			alt.fn, alt.pad = u.fn+AltUntied, true
			alts = append(alts, Alt{base: u, unit: &alt, kind: AltUntied})
		}

		if c := ParamIndex(u.in, AccParam); c >= 0 && FMARe.MatchString(u.in.name) {
			alt := *u
			alt.fn, alt.order = u.fn+AltAcc, FirstOrder(len(u.in.params), c)
			alts = append(alts, Alt{base: u, unit: &alt, kind: AltAcc})
		}
	}

	return alts
}

// VecParam tells whether the intrinsic has a parameter in a vector register.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func VecParam(in *Intrinsic) bool {
	for _, p := range in.params {
		if !p.IsImm() && IsVecType(p.ctype) {
			return true
		}
	}

	return false
}

// ParamIndex gives the index of the vector parameter with the name, or -1.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func ParamIndex(in *Intrinsic, name string) int {
	for i, p := range in.params {
		if p.name == name && !p.IsImm() && IsVecType(p.ctype) {
			return i
		}
	}

	return -1
}

// FirstOrder gives the order of n parameters with parameter first at the front.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func FirstOrder(n, first int) []int {
	order := []int{first}

	for i := range n {
		if i != first {
			order = append(order, i)
		}
	}

	return order
}

// PickAlts gives each unit the shape of its other C function where that is better: one
// instruction, with the result in a register of its own (AltUntied) or in c (AltAcc).
// The unit takes the place of its parameters from the other function. It writes the
// number of units of each kind to the log.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func PickAlts(
	log io.Writer,
	alts []Alt,
	code map[string]*Compiled,
	shapes map[string]*Shape,
) {
	picked := map[string]int{}

	for _, a := range alts {
		base := shapes[a.base.fn]
		if !Replaceable(a.base, base) {
			continue
		}

		c := code[a.unit.fn]
		if c == nil || c.err != "" {
			continue
		}

		sh := ShapeOf(a.unit, c)
		if !Better(a, base, &sh) {
			continue
		}

		a.base.pad, a.base.order = a.unit.pad, a.unit.order
		shapes[a.base.fn] = &sh
		picked[a.kind]++
	}

	_, _ = fmt.Fprintf(
		log,
		"intel: %d results in a register of their own, %d FMA results in c\n",
		picked[AltUntied],
		picked[AltAcc],
	)
}

// Replaceable tells whether the shape of a unit can take the shape of another C function:
// it has a macro, its registers are not fixed, and no other function replaced it.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func Replaceable(u *Unit, sh *Shape) bool {
	return sh != nil && sh.why == "" && !sh.literal && !u.pad && u.order == nil
}

// Better tells whether the shape sh of the other C function a is better than the shape
// base of its unit.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func Better(a Alt, base, sh *Shape) bool {
	if sh.why != "" || sh.literal || len(sh.core) != 1 || len(sh.core) > len(base.core) {
		return false
	}

	switch a.kind {
	case AltUntied:
		_, baseTied := base.holders[Key(base.result)]
		_, tied := sh.holders[Key(sh.result)]

		return baseTied && !tied
	case AltAcc:
		return ToAcc(a, base, sh)
	}

	return false
}

// ToAcc tells whether the shape sh puts the result in c, and the shape base does not.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func ToAcc(a Alt, base, sh *Shape) bool {
	var (
		c            = ParamIndex(a.base.in, AccParam)
		was, onC     = base.holders[Key(base.result)]
		holder, tied = sh.holders[Key(sh.result)]
	)

	return tied && holder == c && (!onC || was != c)
}
