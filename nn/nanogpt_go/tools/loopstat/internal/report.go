package internal

import (
	"bufio"
	"cmp"
	"fmt"
	"io"
	"regexp"
	"slices"
	"strings"
	"time"
)

// The parts of the report: a loop shows its HotInsts instructions with the most samples;
// a function name keeps the last ShortParts parts of its path; an assembly function has a
// source file that ends in AsmSuffix.
//
// Revisions:
//   - 2026-12-23 00:19: initial creation
const (
	HotInsts   = 3
	Percent    = 100
	ShortParts = 2
	AsmSuffix  = ".s:"
	AVXWarning = "  warning: the disassembler of Go does not decode AVX (VEX) instructions"
)

// Reporter writes the report of the loops of the functions: Min is the least time of a
// loop that it shows; Show adds each instruction of each loop.
//
// Revisions:
//   - 2026-12-23 00:19: initial creation
type Reporter struct {
	W    io.Writer
	P    Patterns
	Min  time.Duration
	Show bool
}

// Report writes the loops of the functions of d with the most samples.
//
//	err := Report(os.Stdout, d, opt)
//
// Revisions:
//   - 2026-12-23 00:19: initial creation
func Report(out io.Writer, d Disasm, o Options) error {
	funcs, err := HotFuncs(d, o)
	if err != nil {
		return err
	}

	amd64 := false

	if o.bin != "" {
		if err := DecodeFuncs(funcs, o.bin); err != nil {
			return err
		}

		amd64 = IsAMD64(o.bin)
	}

	var (
		w = bufio.NewWriter(out)
		r = Reporter{
			W:    w,
			P:    NewPatterns(),
			Min:  time.Duration(float64(d.Total) * o.least / Percent),
			Show: o.show,
		}
	)

	_, _ = fmt.Fprintf(w, "total %v\n", d.Total)

	for _, f := range funcs {
		_, _ = fmt.Fprintf(w, "\n%s  %v  %.1f%%\n", ShortName(f.Name), f.Flat,
			Share(f.Flat, d.Total))

		if amd64 && IsAsm(f) {
			_, _ = fmt.Fprintln(w, AVXWarning)
		}

		r.Loops(f)
	}

	if err := w.Flush(); err != nil {
		return fmt.Errorf("write the report: %w", err)
	}

	return nil
}

// HotFuncs gives the functions of d that match o.match and that have at least o.least % of
// the time, at most o.top of them, the most samples first.
//
//	funcs, err := HotFuncs(d, opt)
//
// Revisions:
//   - 2026-12-23 00:19: initial creation
func HotFuncs(d Disasm, o Options) ([]Func, error) {
	re, err := regexp.Compile(o.match)
	if err != nil {
		return nil, fmt.Errorf("-func: %w", err)
	}

	funcs := slices.DeleteFunc(slices.Clone(d.Funcs), func(f Func) bool {
		return !re.MatchString(f.Name) || Share(f.Flat, d.Total) < o.least
	})

	slices.SortStableFunc(funcs, func(a, b Func) int {
		return cmp.Compare(b.Flat, a.Flat)
	})

	return funcs[:min(o.top, len(funcs))], nil
}

// IsAsm tells if the code of f is in an assembly file (.s).
//
//	IsAsm(f)
//
// Revisions:
//   - 2026-12-23 00:19: initial creation
func IsAsm(f Func) bool {
	return slices.ContainsFunc(f.Insts, func(in Inst) bool {
		return strings.Contains(in.Source, AsmSuffix)
	})
}

// Loops writes the loops of f that have at least r.Min of the time: the counts of each
// kind and the instructions with the most samples (each instruction with r.Show).
//
//	r.Loops(f)
//
// Revisions:
//   - 2026-12-23 00:19: initial creation
func (r Reporter) Loops(f Func) {
	for _, l := range r.P.FindLoops(f) {
		flat := l.Flat(f)
		if flat < r.Min {
			continue
		}

		var (
			c     = r.P.Count(f, l)
			first = f.Insts[l.First]
		)

		_, _ = fmt.Fprintf(
			r.W,
			"%sloop %x-%x  %d instructions  %v  %.1f%% of the function%s\n",
			strings.Repeat(
				"  ",
				l.Depth+1,
			),
			first.Addr,
			f.Insts[l.Last].Addr,
			c.Insts,
			flat,
			Share(flat, f.Flat),
			InnerMark(l),
		)
		_, _ = fmt.Fprintf(r.W, "      %s\n", c)

		r.Hot(f, l)

		if r.Show {
			r.Insts(f, l)
		}
	}
}

// Hot writes the HotInsts instructions of the loop l with the most samples, each one with
// the instruction before it (a sample often comes at the instruction after the one that
// waits).
//
//	r.Hot(f, l)
//
// Revisions:
//   - 2026-12-23 00:19: initial creation
func (r Reporter) Hot(f Func, l Loop) {
	var (
		flat  = l.Flat(f)
		order = make([]int, 0, l.Last-l.First+1)
	)

	for i := l.First; i <= l.Last; i++ {
		order = append(order, i)
	}

	slices.SortStableFunc(order, func(a, b int) int {
		return cmp.Compare(f.Insts[b].Flat, f.Insts[a].Flat)
	})

	for _, i := range order[:min(HotInsts, len(order))] {
		var (
			in   = f.Insts[i]
			prev = f.Insts[max(i-1, l.First)]
		)

		if i == l.First {
			prev = f.Insts[l.Last]
		}

		_, _ = fmt.Fprintf(r.W, "      hot %x  %v %.1f%%  %s  (after %s)  %s\n", in.Addr,
			in.Flat, Share(in.Flat, flat), in.Text, prev.Text, in.Source)
	}
}

// Insts writes each instruction of the loop l: the time, the kind and the text.
//
//	r.Insts(f, l)
//
// Revisions:
//   - 2026-12-23 00:19: initial creation
func (r Reporter) Insts(f Func, l Loop) {
	for _, in := range f.Insts[l.First : l.Last+1] {
		_, _ = fmt.Fprintf(
			r.W,
			"      %8v  %-3s %x  %s  %s\n",
			in.Flat,
			r.P.KindOf(in.Text),
			in.Addr,
			in.Text,
			in.Source,
		)
	}
}

// InnerMark gives " inner" for a loop without a loop inside it.
//
//	InnerMark(l) // " inner"
//
// Revisions:
//   - 2026-12-23 00:19: initial creation
func InnerMark(l Loop) string {
	if l.Inner {
		return " inner"
	}

	return ""
}

// Share gives part as a percentage of all (0 when all is 0).
//
//	Share(time.Second, 4*time.Second) // 25
//
// Revisions:
//   - 2026-12-23 00:19: initial creation
func Share(part, all time.Duration) float64 {
	if all == 0 {
		return 0
	}

	return float64(part) * Percent / float64(all)
}

// ShortName gives the last 2 parts of the path of a function name.
//
//	ShortName("github.com/a/simd/algo/internal.Dot") // "algo/internal.Dot"
//
// Revisions:
//   - 2026-12-23 00:19: initial creation
func ShortName(name string) string {
	parts := strings.Split(name, "/")

	return strings.Join(parts[max(0, len(parts)-ShortParts):], "/")
}

// String gives the counts in one line.
//
//	c.String() // "loads 11  stores 0  vector 40 ..."
//
// Revisions:
//   - 2026-12-23 00:19: initial creation
func (c Counts) String() string {
	return fmt.Sprintf("loads %d  stores %d  vector %d  float %d  int %d  branches %d "+
		"(bounds checks %d)  calls %d  unknown %d  decoded words %d", c.Loads, c.Stores,
		c.Vector, c.Float, c.Int, c.Branches, c.Checks, c.Calls, c.Unknown, c.Words)
}

// KindName is the letter of a kind in the report.
//
// Revisions:
//   - 2026-12-23 00:19: initial creation
type KindName struct {
	Kind Kind
	Name string
}

// KindNames gives the letters of the kinds: V vector, F float, I int, B branch, C call,
// ? unknown, L load, S store.
//
//	names := KindNames()
//
// Revisions:
//   - 2026-12-23 00:19: initial creation
func KindNames() []KindName {
	return []KindName{
		{Kind: KindVector, Name: "V"},
		{Kind: KindFloat, Name: "F"},
		{Kind: KindInt, Name: "I"},
		{Kind: KindBranch, Name: "B"},
		{Kind: KindCall, Name: "C"},
		{Kind: KindUnknown, Name: "?"},
		{Kind: KindLoad, Name: "L"},
		{Kind: KindStore, Name: "S"},
	}
}

// String gives the letters of the kind.
//
//	(KindVector | KindLoad).String() // "VL"
//
// Revisions:
//   - 2026-12-23 00:19: initial creation
func (k Kind) String() string {
	var b strings.Builder

	for _, n := range KindNames() {
		if k.Has(n.Kind) {
			b.WriteString(n.Name)
		}
	}

	return b.String()
}
