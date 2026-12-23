package x86

import (
	"path/filepath"
	"strings"

	"github.com/thebagchi/jexp/nn/nanogpt_go/simd/gen/internal/core"
)

// SkippedFile is the list of the intrinsics that have no macro, in the directory of the
// facade.
//
// Revisions:
//   - 2026-12-18 00:17: initial creation
const (
	SkippedFile = "skipped.txt"
)

// BadMaskMoves gives the macros of the intrinsics that move a mask and have no KMOV: such a
// macro does not take a K register.
//
// Revisions:
//   - 2026-12-18 00:17: initial creation
func BadMaskMoves(checks []MacroCheck) map[string]string {
	bad := map[string]string{}

	for _, c := range checks {
		if IsKMov(c.macro.unit.in) && !strings.HasPrefix(c.macro.body[0], "KMOV") {
			bad[c.macro.name] = "moves a mask without KMOV: " + c.macro.body[0]
		}
	}

	return bad
}

// WriteSkipped writes the intrinsics that have no macro, with the reason, in the order of
// the Intel data.
//
// Revisions:
//   - 2026-12-18 00:17: initial creation
func (g *Gen) WriteSkipped(dir string, good []MacroCheck, bad map[string]string) error {
	var (
		b    strings.Builder
		done = map[string]bool{}
	)

	for _, c := range good {
		done[c.macro.unit.in.name] = true
	}

	b.WriteString("Intrinsics without a macro, and why (simd/gen writes this file)\n\n")

	for _, in := range g.all {
		if !done[in.name] {
			done[in.name] = true

			b.WriteString(in.name + ": " + g.WhySkipped(in, bad) + "\n")
		}
	}

	return core.WriteFile(filepath.Join(dir, SkippedFile), []byte(b.String()))
}

// WhySkipped gives the reason why an intrinsic has no macro.
//
// Revisions:
//   - 2026-12-18 00:17: initial creation
func (g *Gen) WhySkipped(in *Intrinsic, bad map[string]string) string {
	if in.tech == "SVML" {
		return "a function of the SVML library, not an instruction"
	}

	for _, u := range g.units {
		if u.in != in {
			continue
		}

		if why, ok := bad[MacroName(u)]; ok {
			return why
		}

		switch sh := g.shapes[u.fn]; {
		case sh == nil:
			return "the compiler does not have it"
		case sh.why != "":
			return sh.why
		}

		return "the assemblers do not have an instruction"
	}

	return "it has a parameter that a macro cannot take"
}
