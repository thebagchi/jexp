package internal

import (
	"cmp"
	"slices"
	"strings"
	"time"
)

// Loop is a loop of a function: the instructions First to Last (indices into the
// instructions of the function). A branch at Last goes back to First. Depth is the number
// of loops around it (0: an outer loop); Inner tells that no loop is inside it.
//
// Revisions:
//   - 2026-12-23 00:19: initial creation
type Loop struct {
	First int
	Last  int
	Depth int
	Inner bool
}

// Counts are the kinds of the instructions of a loop, one time each instruction: Checks
// are the branches to a call of runtime.panic (bounds checks), Words the instructions that
// DecodeWord decoded.
//
// Revisions:
//   - 2026-12-23 00:19: initial creation
type Counts struct {
	Insts    int
	Loads    int
	Stores   int
	Vector   int
	Float    int
	Int      int
	Branches int
	Calls    int
	Checks   int
	Unknown  int
	Words    int
}

// FindLoops gives the loops of f, one for each branch back (to the same or an earlier
// instruction), first the loops that start first; of two loops with the same start, the
// longer one comes first. Two branches back to the same instruction make two loops, the
// shorter one inside the other: the shorter one is often the path that runs most.
//
//	loops := p.FindLoops(f)
//
// Revisions:
//   - 2026-12-23 00:19: initial creation
func (p Patterns) FindLoops(f Func) []Loop {
	var (
		index = make(map[uint64]int, len(f.Insts))
		loops []Loop
	)

	for i, in := range f.Insts {
		index[in.Addr] = i
	}

	for i, in := range f.Insts {
		t, ok := p.Target(in.Addr, in.Text)
		if first, inside := index[t]; ok && inside && first <= i {
			loops = append(loops, Loop{First: first, Last: i, Depth: 0, Inner: true})
		}
	}

	slices.SortFunc(loops, func(a, b Loop) int {
		return cmp.Or(cmp.Compare(a.First, b.First), cmp.Compare(b.Last, a.Last))
	})

	return Nest(loops)
}

// Nest sets Depth and Inner of each loop.
//
//	loops = Nest(loops)
//
// Revisions:
//   - 2026-12-23 00:19: initial creation
func Nest(loops []Loop) []Loop {
	for i := range loops {
		for j := range loops {
			if i != j && loops[j].Contains(loops[i]) {
				loops[i].Depth++
				loops[j].Inner = false
			}
		}
	}

	return loops
}

// Contains tells if the loop b is inside l.
//
//	l.Contains(b)
//
// Revisions:
//   - 2026-12-23 00:19: initial creation
func (l Loop) Contains(b Loop) bool {
	return l.First <= b.First && b.Last <= l.Last && (l.First != b.First || l.Last != b.Last)
}

// Flat gives the time of the samples in the loop.
//
//	t := l.Flat(f)
//
// Revisions:
//   - 2026-12-23 00:19: initial creation
func (l Loop) Flat(f Func) time.Duration {
	var t time.Duration

	for _, in := range f.Insts[l.First : l.Last+1] {
		t += in.Flat
	}

	return t
}

// Count counts the kinds of the instructions of the loop l of f.
//
//	c := p.Count(f, l)
//
// Revisions:
//   - 2026-12-23 00:19: initial creation
func (p Patterns) Count(f Func, l Loop) Counts {
	var c Counts

	for i := l.First; i <= l.Last; i++ {
		k := p.KindOf(f.Insts[i].Text)
		c = c.Add(k)

		if f.Insts[i].Word {
			c.Words++
		}

		if k.Has(KindBranch) && p.IsCheck(f, l, i) {
			c.Checks++
		}
	}

	return c
}

// Add gives c with one more instruction of the kind k.
//
//	c = c.Add(KindVector | KindLoad)
//
// Revisions:
//   - 2026-12-23 00:19: initial creation
func (c Counts) Add(k Kind) Counts {
	c.Insts++

	if k.Has(KindLoad) {
		c.Loads++
	}

	if k.Has(KindStore) {
		c.Stores++
	}

	switch {
	case k.Has(KindVector):
		c.Vector++
	case k.Has(KindFloat):
		c.Float++
	case k.Has(KindBranch):
		c.Branches++
	case k.Has(KindCall):
		c.Calls++
	case k.Has(KindUnknown):
		c.Unknown++
	default:
		c.Int++
	}

	return c
}

// IsCheck tells if the branch at the instruction i of f goes out of the loop l to a call
// of runtime.panic (a bounds check of Go) in at most PanicReach instructions, with no
// return, branch or other call before it.
//
//	p.IsCheck(f, l, i)
//
// Revisions:
//   - 2026-12-23 00:19: initial creation
func (p Patterns) IsCheck(f Func, l Loop, i int) bool {
	t, _ := p.Target(f.Insts[i].Addr, f.Insts[i].Text)

	j := slices.IndexFunc(f.Insts, func(in Inst) bool {
		return in.Addr == t
	})
	if j < 0 || (j >= l.First && j <= l.Last) {
		return false
	}

	for _, next := range f.Insts[j:min(j+PanicReach, len(f.Insts))] {
		if strings.HasPrefix(next.Text, PanicCall) {
			return true
		}

		if op, _ := SplitInst(
			next.Text,
		); op == ReturnOp ||
			p.KindOf(next.Text) != KindInt {
			return false
		}
	}

	return false
}
