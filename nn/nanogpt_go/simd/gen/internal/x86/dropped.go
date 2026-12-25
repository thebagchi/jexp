package x86

import (
	"context"
	"fmt"
	"maps"
	"slices"
	"strconv"
	"strings"

	"github.com/thebagchi/jexp/nn/nanogpt_go/simd/gen/internal/core"
)

// The compiler can drop a parameter of an intrinsic from its code. A value of an
// immediate can make the instruction simpler: _mm_shuffle_pd(a, b, 3) is unpckhpd b, a
// without the immediate, and _mm256_permute2f128_ps(a, b, 5) uses only a. The compiler
// can also be wrong: gcc-13 compiles _mm_mask3_fmadd_sd(a, b, c, k) to c*b + c. A macro of
// such code does not take the parameter, and does the wrong thing for the other values.
// The generator compiles these units again with other values of the immediates and with
// clang-14 (see Retries), and gives no macro to a unit that still drops a parameter.

// ImmRetryValues are the values of the immediates for a retry, tried in order. 49
// (0x31) takes the high half of both sources of vperm2f128; 1 is the first value that
// keeps the immediate of shufpd.
//
// Revisions:
//   - 2026-12-25 15:30: initial creation
const (
	ImmRetryValues = "49,1,2,4"
)

// Retry is one more compile of the units whose code drops a parameter: the compiler and
// the values of the immediates.
//
// Revisions:
//   - 2026-12-25 15:30: initial creation
type Retry struct {
	compiler string
	values   string
}

// Retries gives the retries in order: gcc-13 with other immediates, then clang-14 with the
// first and with the other immediates.
//
// Revisions:
//   - 2026-12-25 15:30: initial creation
func Retries() []Retry {
	return []Retry{
		{compiler: core.CompilerGCC, values: ImmRetryValues},
		{compiler: core.CompilerClang, values: ImmValues},
		{compiler: core.CompilerClang, values: ImmRetryValues},
	}
}

// Dropped gives the parameters of the intrinsic that the code of the shape does not use.
// The rounding, the SAE and the scale of a gather are not in the list: a macro takes them
// by name, not by value.
//
// Revisions:
//   - 2026-12-25 15:30: initial creation
func Dropped(u *Unit, sh *Shape) []string {
	var out []string

	for i, p := range u.in.params {
		if !UsesParam(u, sh, i) {
			out = append(out, p.name)
		}
	}

	return out
}

// UsesParam tells whether the code of the shape uses parameter i of the intrinsic: a
// register that holds it, or the value of an immediate (also as the number of a tile
// register). A shape with fixed registers is checked only for its immediates: its
// instructions can use a register that they do not name (maskmovdqu writes at DI).
//
// Revisions:
//   - 2026-12-25 15:30: initial creation
func UsesParam(u *Unit, sh *Shape, i int) bool {
	p := u.in.params[i]

	switch {
	case IsRoundParam(p) || p.immType == ImmScale:
		return true
	case p.IsImm():
		return HasImm(sh.core, int64(ImmValueOf(u, p)))
	case sh.literal:
		return true
	}

	for reg, at := range sh.holders {
		if at == i && Mentions(sh.core, reg) {
			return true
		}
	}

	return false
}

// ImmValueOf gives the value of an immediate parameter in the code: the value that the
// oracle gave it, or for the two parts of the immediate of getmant, the whole immediate.
//
// Revisions:
//   - 2026-12-25 15:30: initial creation
func ImmValueOf(u *Unit, p Param) int {
	if p.immType != ImmMantNorm && p.immType != ImmMantSign {
		return u.imms[p.name]
	}

	var norm, sign int

	for _, q := range u.in.params {
		switch q.immType {
		case ImmMantNorm:
			norm = u.imms[q.name]
		case ImmMantSign:
			sign = u.imms[q.name]
		}
	}

	return sign<<MantSignShift | norm
}

// HasImm tells whether an instruction of the list has the immediate v, or the tile
// register with the number v.
//
// Revisions:
//   - 2026-12-25 15:30: initial creation
func HasImm(list []Ins, v int64) bool {
	for _, ins := range list {
		for _, op := range ins.ops {
			tile := op.kind == OpReg && op.reg.class == ClassTile
			if op.kind == OpImm && op.imm == v || tile && int64(op.reg.num) == v {
				return true
			}
		}
	}

	return false
}

// NamedInstrs tells whether each instruction of the shape is one that the Intel data names
// for the intrinsic (or its VEX form). A retry must give such code: other values can make
// code that uses the parameter and is still wrong for other values, as vpextrd $1 for
// _mm256_extract_epi32(a, 1).
//
// Revisions:
//   - 2026-12-25 15:30: initial creation
func NamedInstrs(u *Unit, sh *Shape) bool {
	names := make([]string, 0, len(u.in.instrs))
	for _, x := range u.in.instrs {
		names = append(names, strings.ToLower(x.name))
	}

	for _, ins := range sh.core {
		if !slices.Contains(names, ins.mnem) &&
			!slices.Contains(names, strings.TrimPrefix(ins.mnem, "v")) {
			return false
		}
	}

	return true
}

// UnitState is the part of a unit that a retry changes, and the shape of the unit before
// the retries.
//
// Revisions:
//   - 2026-12-25 15:30: initial creation
type UnitState struct {
	compiler string
	imms     map[string]int
	pad      bool
	order    []int
	shape    *Shape
}

// Dropping gives the units of the list whose shape has a macro and drops a parameter.
//
// Revisions:
//   - 2026-12-25 15:30: initial creation
func (g *Gen) Dropping(units []*Unit) []*Unit {
	var out []*Unit

	for _, u := range units {
		if sh := g.shapes[u.fn]; sh != nil && sh.why == "" && len(Dropped(u, sh)) > 0 {
			out = append(out, u)
		}
	}

	return out
}

// Failed gives the units of the list that a retry did not fix: no shape, a shape without a
// macro, a parameter that the code drops, or an instruction that the Intel data does not
// name.
//
// Revisions:
//   - 2026-12-25 15:30: initial creation
func (g *Gen) Failed(units []*Unit) []*Unit {
	var out []*Unit

	for _, u := range units {
		sh := g.shapes[u.fn]
		if sh == nil || sh.why != "" || len(Dropped(u, sh)) > 0 || !NamedInstrs(u, sh) {
			out = append(out, u)
		}
	}

	return out
}

// RetryDropped compiles again the units whose code drops a parameter, with each retry in
// turn until the code of a unit is right. A unit that no retry fixes gets back its
// compiler, its immediates and its shape, with the reason why it has no macro; then
// SplitDropped tries to give it one macro for each value of the immediate. It gives the
// code of the functions of the retries and of the splits.
//
// Revisions:
//   - 2026-12-25 15:30: initial creation
//   - 2026-12-25 16:00: SplitDropped
func (g *Gen) RetryDropped(ctx context.Context) map[string]*Compiled {
	var (
		code  = map[string]*Compiled{}
		lost  = g.Dropping(g.units)
		saved = map[string]UnitState{}
	)

	for _, u := range lost {
		saved[u.fn] = UnitState{
			compiler: u.compiler, imms: u.imms, pad: u.pad, order: u.order,
			shape: g.shapes[u.fn],
		}
	}

	found := len(lost)

	for k, r := range Retries() {
		if len(lost) == 0 {
			break
		}

		for _, u := range lost {
			u.compiler, u.pad, u.order = r.compiler, saved[u.fn].pad, saved[u.fn].order
			u.imms = map[string]int{}
			AssignImmsFrom(u, r.values)
			delete(g.shapes, u.fn)
		}

		maps.Copy(code, g.Compile(ctx, "retry"+strconv.Itoa(k), lost))
		lost = g.Failed(lost)
	}

	for _, u := range lost {
		g.Restore(u, saved[u.fn])
	}

	_, _ = fmt.Fprintf(
		g.log,
		"intel: %d units drop a parameter, %d of them right after a retry\n",
		found,
		found-len(lost),
	)

	maps.Copy(code, g.SplitDropped(ctx, lost))

	return code
}

// Restore gives a unit back its state before the retries, and gives its shape the reason
// why it has no macro.
//
// Revisions:
//   - 2026-12-25 15:30: initial creation
func (g *Gen) Restore(u *Unit, s UnitState) {
	u.compiler, u.imms, u.pad, u.order = s.compiler, s.imms, s.pad, s.order

	sh := *s.shape
	sh.why = "the code of the compilers does not use " + strings.Join(Dropped(u, &sh), ", ")
	g.shapes[u.fn] = &sh
}

// SplitBits is the width of the widest immediate that SplitDropped splits: at most
// 2^SplitBits macros for one intrinsic.
//
// Revisions:
//   - 2026-12-25 16:00: initial creation
const (
	SplitBits = 3
)

// SplitParam gives the immediate of a unit whose value the compiler puts into the
// instruction (_mm_prefetch(p, 3) is prefetcht0, 2 is prefetcht1): the only parameter that
// the code drops, the only immediate of the intrinsic besides a rounding or a scale, and
// with a width of at most SplitBits in the Intel data.
//
// Revisions:
//   - 2026-12-25 16:00: initial creation
func SplitParam(u *Unit, sh *Shape) (Param, bool) {
	var (
		dropped = Dropped(u, sh)
		found   Param
		imms    int
	)

	if len(dropped) != 1 {
		return found, false
	}

	for _, p := range u.in.params {
		if p.IsImm() && !IsRoundParam(p) && p.immType != ImmScale {
			found = p
			imms++
		}
	}

	ok := imms == 1 && found.name == dropped[0] && found.immWidth > 0 &&
		found.immWidth <= SplitBits

	return found, ok
}

// SplitUnits gives one unit for each value of the immediate p of the unit: the function
// name of the unit with v and the value, and split set to the name of p.
//
// Revisions:
//   - 2026-12-25 16:00: initial creation
func SplitUnits(u *Unit, p Param) []*Unit {
	out := make([]*Unit, 0, 1<<p.immWidth)

	for v := range 1 << p.immWidth {
		s := *u
		s.fn, s.split, s.imms = u.fn+"v"+strconv.Itoa(v), p.name, map[string]int{p.name: v}
		out = append(out, &s)
	}

	return out
}

// SplitRight tells whether the code of each split unit is right: a shape with a macro,
// only the instructions that the Intel data names, and all the parameters but the
// immediate of the split (its value is in the instruction, not an operand).
//
// Revisions:
//   - 2026-12-25 16:00: initial creation
func (g *Gen) SplitRight(units []*Unit) bool {
	for _, s := range units {
		sh := g.shapes[s.fn]
		if sh == nil || sh.why != "" || !NamedInstrs(s, sh) ||
			!slices.Equal(Dropped(s, sh), []string{s.split}) {
			return false
		}
	}

	return true
}

// SplitDropped gives one macro for each value of the immediate to the units of the list
// that SplitParam takes: it compiles a unit for each value, and when the code of each is
// right (SplitRight), it puts the units after their unit in g.units, else it drops their
// shapes. A unit keeps its shape without a macro. It gives the code of the functions.
//
// Revisions:
//   - 2026-12-25 16:00: initial creation
func (g *Gen) SplitDropped(ctx context.Context, lost []*Unit) map[string]*Compiled {
	var (
		splits = map[string][]*Unit{}
		all    []*Unit
	)

	for _, u := range lost {
		if p, ok := SplitParam(u, g.shapes[u.fn]); ok {
			splits[u.fn] = SplitUnits(u, p)
			all = append(all, splits[u.fn]...)
		}
	}

	if len(all) == 0 {
		return nil
	}

	var (
		code  = g.Compile(ctx, "split", all)
		units = make([]*Unit, 0, len(g.units)+len(all))
		done  = 0
	)

	for _, u := range g.units {
		units = append(units, u)

		switch s := splits[u.fn]; {
		case s != nil && g.SplitRight(s):
			units = append(units, s...)
			done++
		case s != nil:
			for _, x := range s {
				delete(g.shapes, x.fn)
			}
		}
	}

	g.units = units
	_, _ = fmt.Fprintf(g.log, "intel: %d units with one macro for each value\n", done)

	return code
}
