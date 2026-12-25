package x86

import (
	"maps"
	"os"
	"path/filepath"
	"regexp"
	"slices"
	"sort"
	"strconv"
	"strings"

	"github.com/thebagchi/jexp/nn/nanogpt_go/simd/gen/internal/core"
)

// FeatureOf gives the CPU feature that names the header of an intrinsic: its first
// CPUID other than AVX512VL, or its family.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func FeatureOf(in *Intrinsic) string {
	for _, c := range in.cpuids {
		if c != "AVX512VL" {
			return c
		}
	}

	if len(in.cpuids) > 0 {
		return in.cpuids[0]
	}

	return in.tech
}

// FileOf gives the name of the header file of a feature: avx512_fp16 is avx512fp16.h.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func FileOf(feature string) string {
	r := strings.NewReplacer("_", "", "-", "", ".", "")

	return strings.ToLower(r.Replace(feature)) + ".h"
}

// ViewOf gives the template data of a macro.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
//   - 2026-12-18 00:17: Fix the SIMD generator and remove the Intel and Arm descriptions
//   - 2026-12-25 16:00: the note of a split unit
func ViewOf(m Macro) core.MacroView {
	var (
		in = m.unit.in
		c  = []string{
			in.name,
			"",
			"\t" + Signature(in),
			"\t" + strings.Join(in.cpuids, ", ") + ": " + InstrList(in),
		}
	)

	if notes := Notes(in); notes != "" {
		c = slices.Concat(core.Wrap(in.name+": "+notes, core.CommentWidth), c[1:])
	}

	if m.unit.needs != "" {
		c = append(c, "\tCAUTION: this code also needs "+m.unit.needs+".")
	}

	if s := m.unit.split; s != "" {
		c = append(c, "\t"+s+" is "+strconv.Itoa(m.unit.imms[s])+
			": the instruction depends on "+s+", so each value has its own macro")
	}

	for _, n := range m.notes {
		c = append(c, "\t"+n)
	}

	body := " " + m.body[0]
	if len(m.body) > 1 {
		body = " \\\n\t" + strings.Join(m.body, "; \\\n\t")
	}

	return core.NewMacroView(m.name, m.params, c, body)
}

// Signature gives the C declaration of an intrinsic.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func Signature(in *Intrinsic) string {
	params := make([]string, len(in.params))
	for i, p := range in.params {
		params[i] = p.ctype + " " + p.name
	}

	return in.ret.ctype + " " + in.name + "(" + strings.Join(params, ", ") + ")"
}

// InstrList gives the instructions that the Intel data names for an intrinsic.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func InstrList(in *Intrinsic) string {
	if len(in.instrs) == 0 {
		return "a sequence"
	}

	list := make([]string, len(in.instrs))
	for i, x := range in.instrs {
		list[i] = strings.ToLower(x.name) + " " + x.form
	}

	return strings.Join(list, "; ")
}

// Notes gives the notes of an intrinsic that the Intel data names in its description, in our
// words. The generator does not copy the descriptions: the terms of Intel do not allow it.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
//   - 2026-12-18 00:17: Fix the SIMD generator and remove the Intel and Arm descriptions
func Notes(in *Intrinsic) string {
	notes := map[string]string{
		"[round_note]": "The rounding parameter rounds to nearest, down, up or toward " +
			"zero: RN_SAE, RD_SAE, RU_SAE or RZ_SAE (0 to 3 in a BYTE macro); " +
			"the macro without _round rounds as MXCSR says.",

		"[round2_note]": "The rounding parameter is RN_SAE, RD_SAE, RU_SAE or RZ_SAE.",

		"[sae_note]": "Pass SAE as sae to suppress all floating-point exceptions.",

		"[round_imm_note]": "The rounding control is in bits 1:0 (0 nearest, 1 down, " +
			"2 up, 3 toward zero); bit 2 uses MXCSR instead; bit 3 suppresses " +
			"exceptions.",

		"[max_float_note]": "When both values are zero, or one is a NaN, the result is " +
			"the second value.",

		"[min_float_note]": "When both values are zero, or one is a NaN, the result is " +
			"the second value.",

		"[getmant_note]": "The result is the mantissa normalized to the interval " +
			"interv, with the sign chosen by sc.",

		"[fpclass_note]": "The bits of imm8 select the classes: 0x01 QNaN, 0x02 +0, " +
			"0x04 -0, 0x08 +Inf, 0x10 -Inf, 0x20 denormal, 0x40 negative finite, " +
			"0x80 SNaN.",

		"[strcmp_note]": "imm8 selects the data format, the compare, the polarity and " +
			"the output (the _SIDD_ constants).",
	}

	var out []string

	for _, key := range slices.Sorted(maps.Keys(notes)) {
		if strings.Contains(in.desc, key) {
			out = append(out, notes[key])
		}
	}

	return strings.Join(out, " ")
}

// WriteHeaders writes one header for each feature into dir, with the macros in the order
// of the Intel data.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func WriteHeaders(dir, version string, macros []Macro) error {
	if err := core.MakeDir(dir); err != nil {
		return err
	}

	if err := core.RemoveGlob(filepath.Join(dir, "*.h")); err != nil {
		return err
	}

	byFeature := map[string][]Macro{}

	for _, m := range macros {
		f := FeatureOf(m.unit.in)
		byFeature[f] = append(byFeature[f], m)
	}

	features := make([]string, 0, len(byFeature))
	for f := range byFeature {
		features = append(features, f)
	}

	sort.Strings(features)

	for _, f := range features {
		if err := WriteHeader(dir, f, version, byFeature[f]); err != nil {
			return err
		}
	}

	return nil
}

// WriteHeader writes the header of one feature.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
//   - 2026-12-19 10:31: quantized matrices, Q1_0, SWAR decoders, var blocks
//   - 2026-12-24 00:04: asmfmt, the format of the assembly files
func WriteHeader(dir, feature, version string, macros []Macro) error {
	views := make([]core.MacroView, 0, len(macros))
	for _, m := range macros {
		views = append(views, ViewOf(m))
	}

	var (
		compiler = core.CompilerGCC + " (" + core.CompilerClang + " for MMX)"
		h        = core.NewHeaderView(FileOf(feature), feature, views).
				From(version, compiler)
	)

	text, err := Render("header.h.tmpl", h)
	if err != nil {
		return err
	}

	return core.WriteOutput(filepath.Join(dir, h.File()), []byte(text))
}

// IntelVersion gives the version attribute of the Intel data file.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func IntelVersion(path string) string {
	f, err := os.Open(path)
	if err != nil {
		return ""
	}

	defer func() {
		_ = f.Close()
	}()

	head := make([]byte, VersionProbe)
	n, _ := f.Read(head)

	m := regexp.MustCompile(`version="([^"]+)"`).FindSubmatch(head[:n])
	if m == nil {
		return ""
	}

	return string(m[1])
}

// VersionProbe is the number of bytes at the start of the data file that hold its
// version.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
const (
	VersionProbe = 200
)

// SortChecks orders the macros as the units are ordered.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func SortChecks(checks []MacroCheck, units []*Unit) {
	at := map[*Unit]int{}
	for i, u := range units {
		at[u] = i
	}

	slices.SortFunc(
		checks,
		func(a, b MacroCheck) int {
			return at[a.macro.unit] - at[b.macro.unit]
		},
	)
}
