package x86

import (
	"context"
	"fmt"
	"io"
	"path/filepath"
	"sort"
	"strconv"
	"strings"

	"github.com/thebagchi/jexp/nn/nanogpt_go/simd/gen/internal/core"
)

// The check of the CPU features. A macro must not need a feature that its comment does not
// name: a program that looks for AVX must not run an AVX2 instruction. GNU as can do the
// check: the directive .arch sets the features that an instruction may use.

// ExtraFeatures are the features that the code of an intrinsic can need although the Intel
// data does not name them, in the order of the tests.
//
// Revisions:
//   - 2026-12-18 00:17: initial creation
const (
	ExtraFeatures = "SSE3,SSSE3,SSE4.1,SSE4.2,AVX2,AVX512F,AVX512VL,AVX512BW,AVX512DQ," +
		"AVX512BW+AVX512DQ,AVX512VL+AVX512BW,AVX512VL+AVX512DQ,AVX512VL+AVX512BW+AVX512DQ"
)

// GasArch gives the name of a CPU feature of the Intel data in the directive .arch of GNU
// as, or "" for a feature that the check does not know.
//
// Revisions:
//   - 2026-12-18 00:17: initial creation
func GasArch(cpuid string) string {
	special := map[string]string{
		"AVX512_VBMI":     "avx512vbmi",
		"AVX512VPOPCNTDQ": "avx512_vpopcntdq",
		"AVX512IFMA52":    "avx512ifma",
		"BMI1":            "bmi",
		"PCLMULQDQ":       "pclmul",
		"AVX_VNNI":        "avx_vnni",
	}
	if name, ok := special[cpuid]; ok {
		return name
	}

	same := " SSE SSE2 SSE3 SSSE3 SSE4.1 SSE4.2 AVX AVX2 FMA F16C BMI2 LZCNT POPCNT AES SHA" +
		" ADX MMX MOVBE GFNI VAES VPCLMULQDQ AVX512F AVX512BW AVX512DQ AVX512VL AVX512CD" +
		" AVX512_VBMI2 AVX512_VNNI AVX512_BITALG AVX512_BF16 AVX512_VP2INTERSECT "
	if strings.Contains(same, " "+cpuid+" ") {
		return strings.ToLower(cpuid)
	}

	return ""
}

// ArchLines gives the directives that allow only the features of the intrinsic of a unit
// and the features of extra ("AVX2+FMA"), or false if the check does not know a feature.
//
// Revisions:
//   - 2026-12-18 00:17: initial creation
func ArchLines(u *Unit, extra string) (string, bool) {
	features := append([]string{}, u.in.cpuids...)
	if extra != "" {
		features = append(features, strings.Split(extra, "+")...)
	}

	if u.variant == VariantVEX {
		features = append(features, "AVX")
	}

	var b strings.Builder

	b.WriteString("\t.arch generic64\n\t.arch .nosse3\n")

	for _, f := range features {
		name := GasArch(f)
		if name == "" {
			return "", false
		}

		b.WriteString("\t.arch ." + name + "\n")
	}

	return b.String(), len(u.in.cpuids) > 0
}

// CheckFeatures finds the features that the code of each unit needs and the Intel data does
// not name, and puts them into the unit. It writes a report to the log.
//
// Revisions:
//   - 2026-12-18 00:17: initial creation
func (g *Gen) CheckFeatures(ctx context.Context) {
	var left []*Unit

	for _, u := range g.units {
		_, known := ArchLines(u, "")
		if sh := g.shapes[u.fn]; known && sh != nil && sh.why == "" && !sh.zig {
			left = append(left, u)
		}
	}

	checked := len(left)
	left = g.Rejected(ctx, left, "")
	counts := map[string]int{}

	for extra := range strings.SplitSeq(ExtraFeatures, ",") {
		if len(left) == 0 {
			break
		}

		rest := g.Rejected(ctx, left, extra)
		for _, u := range Others(left, rest) {
			u.needs = strings.ReplaceAll(extra, "+", ", ")
			counts["need "+u.needs+" too"]++
		}

		left = rest
	}

	for _, u := range left {
		u.needs = "a feature that the generator does not know"
		counts[u.needs+": "+u.in.name]++
	}

	_, _ = fmt.Fprintf(g.log, "features: %d units checked\n", checked)
	core.PrintCounts(g.log, counts)
}

// Others gives the units of all that are not in part.
//
// Revisions:
//   - 2026-12-18 00:17: initial creation
func Others(all, part []*Unit) []*Unit {
	var (
		in  = map[*Unit]bool{}
		out []*Unit
	)

	for _, u := range part {
		in[u] = true
	}

	for _, u := range all {
		if !in[u] {
			out = append(out, u)
		}
	}

	return out
}

// Rejected gives the units whose code the assembler rejects when it allows only the
// features of the Intel data and the features of extra.
//
// Revisions:
//   - 2026-12-18 00:17: initial creation
func (g *Gen) Rejected(ctx context.Context, units []*Unit, extra string) []*Unit {
	var src strings.Builder

	src.WriteString("\t.intel_syntax noprefix\n\t.text\n")

	for i, u := range units {
		arch, _ := ArchLines(u, extra)
		src.WriteString("G" + strconv.Itoa(i) + ":\n" + arch)

		for _, ins := range g.shapes[u.fn].core {
			src.WriteString("\t" + WrittenPrefix(ins) + RenderIntel(ins, nil) + "\n")
		}
	}

	run := AsmRun{
		dir: filepath.Join(g.o.Work(), "features"),
		cmd: []string{core.CompilerGCC},
		src: src.String(),
	}
	_, failed, _ := run.Run(ctx)

	var out []*Unit

	for i, u := range units {
		if failed["G"+strconv.Itoa(i)] {
			out = append(out, u)
		}
	}

	return out
}

// WrittenPrefix gives the encoding prefix ({vex}) that the compiler wrote before an instruction.
//
// Revisions:
//   - 2026-12-18 00:17: initial creation
func WrittenPrefix(ins Ins) string {
	if end := strings.Index(ins.text, "}"); strings.HasPrefix(ins.text, "{") && end > 0 {
		return ins.text[:end+1] + " "
	}

	return ""
}

// ReportMasks writes the macros that take a mask in a general register.
//
// Revisions:
//   - 2026-12-18 00:17: initial creation
func ReportMasks(log io.Writer, units []*Unit, shapes map[string]*Shape) {
	var names []string

	for _, u := range units {
		if sh := shapes[u.fn]; sh != nil && sh.why == "" && len(GeneralMasks(u, sh)) > 0 {
			names = append(names, u.in.name)
		}
	}

	sort.Strings(names)

	_, _ = fmt.Fprintf(log, "masks: %d units with a mask in a general register: %s\n",
		len(names), strings.Join(names, " "))
}
