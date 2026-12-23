package x86

import (
	"fmt"
	"io"
	"sort"
	"strconv"
	"strings"

	"github.com/thebagchi/jexp/nn/nanogpt_go/simd/gen/internal/core"
)

// MacrosOf gives the macros of the checks.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func MacrosOf(checks []MacroCheck) []Macro {
	out := make([]Macro, len(checks))
	for i, c := range checks {
		out[i] = c.macro
	}

	return out
}

// ReportChecks writes the number of macros that failed their check, and the reasons in
// the file.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func ReportChecks(log io.Writer, file string, bad map[string]string) {
	names := make([]string, 0, len(bad))
	for name := range bad {
		names = append(names, name)
	}

	sort.Strings(names)

	var b strings.Builder

	for _, name := range names {
		b.WriteString(name + ": " + bad[name] + "\n")
	}

	_ = core.WriteFile(file, []byte(b.String()))
	_, _ = fmt.Fprintf(log, "checks: %d macros failed (%s)\n", len(bad), file)
}

// Complete tells whether every core instruction has a Go form.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func Complete(cands []Cand) bool {
	if len(cands) == 0 {
		return false
	}

	for _, c := range cands {
		if c.mnem == "" {
			return false
		}
	}

	return true
}

// ReportChoice writes how many shapes have a Go form for every core instruction, and
// the Intel mnemonics that have none.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func ReportChoice(
	log io.Writer,
	units []*Unit,
	shapes map[string]*Shape,
	chosen map[string][]Cand,
) {
	var (
		full, partial, why int
		missing            = map[string]int{}
		whys               = map[string]int{}
	)

	for _, u := range units {
		sh := shapes[u.fn]
		if sh == nil {
			continue
		}

		if sh.why != "" || sh.code == nil {
			why++
			whys[core.FirstWords(sh.why)]++

			continue
		}

		for k, ins := range sh.core {
			if k >= len(chosen[u.fn]) || chosen[u.fn][k].mnem == "" {
				missing[ins.mnem]++
			}
		}

		if Complete(chosen[u.fn]) {
			full++
		} else {
			partial++
		}
	}

	_, _ = fmt.Fprintf(log, "go form: all %d, not all %d, no shape %d\n", full, partial, why)
	core.PrintCounts(log, whys)
	core.PrintCounts(log, missing)
}

// UnitsOf gives the oracle units of the intrinsics: one for each intrinsic that a
// compiler can expand (not the SVML library functions), and one more for the VEX form
// of an SSE intrinsic.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func UnitsOf(all []*Intrinsic) []*Unit {
	var units []*Unit

	for _, in := range all {
		if in.tech == "SVML" || HasType(in, "string literal") {
			continue
		}

		units = append(units, NewUnit(in, VariantBase, "F"+strconv.Itoa(len(units))))

		if in.vexEq {
			units = append(
				units,
				NewUnit(in, VariantVEX, "F"+strconv.Itoa(len(units))),
			)
		}
	}

	return units
}

// HasType tells whether a parameter of the intrinsic has the C type.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func HasType(in *Intrinsic, ctype string) bool {
	for _, p := range in.params {
		if p.ctype == ctype {
			return true
		}
	}

	return false
}

// Report writes the number of units with code, and the most common errors.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func Report(log io.Writer, units []*Unit, code map[string]*Compiled) {
	var (
		withCode, textOnly int
		errs               = map[string]int{}
		examples           = map[string][]string{}
	)

	for _, u := range units {
		c := code[u.fn]

		switch {
		case c == nil:
			errs["missing"]++
		case c.err != "":
			k := ErrorClass(c.err)
			errs[k]++

			if len(examples[k]) < ReportExamples {
				examples[k] = append(examples[k], u.in.name)
			}
		case c.code != nil:
			withCode++
		default:
			textOnly++
		}
	}

	_, _ = fmt.Fprintf(log, "with code %d, text only %d\n", withCode, textOnly)

	keys := make([]string, 0, len(errs))
	for k := range errs {
		keys = append(keys, k)
	}

	sort.Slice(keys, func(i, j int) bool {
		return errs[keys[i]] > errs[keys[j]]
	})

	for _, k := range keys {
		_, _ = fmt.Fprintf(
			log,
			"%6d %s\n       %s\n",
			errs[k],
			k,
			strings.Join(examples[k], " "),
		)
	}
}

// ErrorClass gives the error text without its file position, so that errors group.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func ErrorClass(msg string) string {
	for _, key := range []string{"error:", "warning:", "note:"} {
		if i := strings.Index(msg, key); i >= 0 {
			msg = msg[i:]

			break
		}
	}

	if len(msg) > ErrorWidth {
		msg = msg[:ErrorWidth]
	}

	return msg
}

// ErrorWidth is the number of characters of an error that the report shows.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
const (
	ErrorWidth = 90
)

// ReportExamples is the number of intrinsics that the report names for each error.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
const (
	ReportExamples = 6
)

// ShapeCode gives the machine code of core instruction k, or nil.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func ShapeCode(sh *Shape, k int) []byte {
	if sh.code == nil {
		return nil
	}

	return sh.code[k]
}
