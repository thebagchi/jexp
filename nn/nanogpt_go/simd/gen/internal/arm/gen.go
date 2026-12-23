// Package arm is the NEON stage of the generator: it reads the intrinsic list of Arm,
// assembles the instruction of each intrinsic with the reference assembler, writes the
// Go assembler macros, and checks them.
//
// No benchmark: a tool of the developers, not a part of the models.
package arm

import (
	"bytes"
	"context"
	"fmt"
	"io"
	"path/filepath"
	"regexp"
	"sort"
	"strconv"
	"strings"

	"github.com/thebagchi/jexp/nn/nanogpt_go/simd/gen/internal/core"
)

// Macro is the macro of one NEON intrinsic: its form, the feature that names its
// header, its name, the Go form of its instruction (nil for a WORD macro), the machine
// word of a WORD macro, and its body.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
type Macro struct {
	form    *Form
	feature string
	name    string
	cand    *GoCand
	word    Word
	body    string
}

// Stage is the NEON stage of the generator: the forms, their reference machine code,
// the macros, and why each intrinsic without a macro has none.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
type Stage struct {
	o       core.Options
	log     io.Writer
	work    string
	forms   []*Form
	ref     [][]byte
	macros  []*Macro
	skipped map[string]string
	version string
}

// The features of the NEON intrinsics that need no extension, and the version of the
// Arm data.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
const (
	NEON = "neon"
)

// ArmRequiresRe matches the extensions that the reference assembler asks for.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
var (
	RequiresRe = regexp.MustCompile(`instruction requires: (.*)`)
	VersionRe  = regexp.MustCompile(`ddi0602/(\d{4}-\d{2})`)
)

// Arm writes the headers of the NEON intrinsics into out/arm/internal, with the calls of
// the macros, so that the build for arm64 assembles each macro.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func Arm(ctx context.Context, o core.Options, log io.Writer) error {
	all, err := LoadArm(o.Arm())
	if err != nil {
		return err
	}

	st := &Stage{
		o:       o,
		log:     log,
		work:    filepath.Join(o.Work(), "arm"),
		forms:   nil,
		ref:     nil,
		macros:  nil,
		skipped: map[string]string{},
		version: Version(o.Arm()),
	}

	for _, in := range all {
		if f, why := FormOf(in); f != nil {
			st.forms = append(st.forms, f)
		} else {
			st.skipped[in.name] = why
		}
	}

	_, _ = fmt.Fprintf(log, "arm: %d NEON intrinsics, %d with one instruction\n",
		len(all), len(st.forms))

	if err := st.Reference(ctx); err != nil {
		return err
	}

	if err := st.Choose(ctx); err != nil {
		return err
	}

	// A Go macro that fails its check becomes a WORD macro, which is checked again.
	for range 2 {
		if err := st.Words(ctx); err != nil {
			return err
		}

		if err := st.Check(ctx); err != nil {
			return err
		}
	}

	return st.Write(len(all))
}

// Zig gives a run of the reference assembler for the CPU in the directory sub of the
// work directory of the stage.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func (st *Stage) Zig(sub, cpu string) ZigRun {
	return ZigRun{zig: st.o.Zig(), dir: filepath.Join(st.work, sub), cpu: cpu}
}

// Version gives the version of the Arm architecture that the data links to.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func Version(path string) string {
	data, err := core.ReadFile(path)
	if err != nil {
		return ""
	}

	if m := VersionRe.FindSubmatch(data); m != nil {
		return string(m[1])
	}

	return ""
}

// Reference assembles the instruction of each form with zig cc, keeps the forms that it
// takes, and finds the feature of each from the errors of a CPU with no extension.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func (st *Stage) Reference(ctx context.Context) error {
	lines := make([]string, len(st.forms))
	for i, f := range st.forms {
		lines[i] = f.GNU(f.InstOf(Low))
	}

	ref, errs, err := ZigArm(ctx, st.Zig("ref", FullCPU), lines)
	if err != nil {
		return err
	}

	_, base, err := ZigArm(ctx, st.Zig("base", BaseCPU), lines)
	if err != nil {
		return err
	}

	var (
		forms []*Form
		codes [][]byte
	)

	for i, f := range st.forms {
		if ref[i] == nil {
			st.skipped[f.in.name] = "zig cc: " + errs[i]

			continue
		}

		forms = append(forms, f)
		codes = append(codes, ref[i])
		st.macros = append(st.macros, &Macro{
			form: f, feature: FeatureOfError(base[i]), name: "", cand: nil,
			word: Word{base: 0, fields: nil}, body: "",
		})
	}

	st.forms, st.ref = forms, codes

	for _, m := range st.macros {
		m.name = strings.ToUpper(m.feature + "_" + strings.TrimLeft(m.form.in.name, "_"))
	}

	return nil
}

// FeatureOfError gives the feature of an instruction from the error of the reference
// assembler for a CPU with no extension: "instruction requires: dotprod" gives dotprod.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func FeatureOfError(msg string) string {
	m := RequiresRe.FindStringSubmatch(msg)
	if m == nil {
		return NEON
	}

	return strings.Join(strings.Fields(m[1]), "_")
}

// Choose finds for each form the first Go candidate whose machine code is the reference
// machine code.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func (st *Stage) Choose(ctx context.Context) error {
	var (
		lines []string
		owner []int
		cands []GoCand
	)

	for i, f := range st.forms {
		names := ConcreteNames(f.InstOf(Low))
		for _, c := range f.GoCands() {
			lines = append(lines, f.GoLine(c, names))
			owner = append(owner, i)
			cands = append(cands, c)
		}
	}

	code, err := GoArm(ctx, filepath.Join(st.work, "probe"), "", lines)
	if err != nil {
		return err
	}

	for k, c := range code {
		m := st.macros[owner[k]]
		if m.cand == nil && SameWord(c, st.ref[owner[k]]) {
			m.cand = &cands[k]
			m.body = " " + m.form.GoLine(cands[k], m.form.ParamNames())
		}
	}

	return nil
}

// Words infers the machine word of each form that has no Go form.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func (st *Stage) Words(ctx context.Context) error {
	var (
		probes []Probe
		which  []*Macro
		lines  []string
	)

	for _, m := range st.macros {
		if m.cand == nil && m.body == "" {
			pr := ProbeOf(m.form)
			probes = append(probes, pr)
			which = append(which, m)
			lines = append(lines, pr.Lines()...)
		}
	}

	code, _, err := ZigArm(ctx, st.Zig("word", FullCPU), lines)
	if err != nil {
		return err
	}

	at := 0

	for i, pr := range probes {
		n := len(pr.insts)
		w, err := WordOf(pr, code[at:at+n])
		at += n

		if err != nil {
			st.skipped[which[i].form.in.name] = err.Error()

			continue
		}

		which[i].word = w
		which[i].body = " " + w.Body()
	}

	st.KeepMacros(func(m *Macro) bool {
		return m.body != ""
	})

	return nil
}

// SameWord tells whether the machine code of a Go function is the one word of the
// reference, followed only by the zeros that align the function.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func SameWord(goCode, ref []byte) bool {
	if len(goCode) < InsSize || !bytes.Equal(goCode[:InsSize], ref) {
		return false
	}

	return len(bytes.Trim(goCode[InsSize:], "\x00")) == 0
}

// KeepMacros keeps the macros for which keep is true.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func (st *Stage) KeepMacros(keep func(m *Macro) bool) {
	var out []*Macro

	for _, m := range st.macros {
		if keep(m) {
			out = append(out, m)
		}
	}

	st.macros = out
}

// Args gives the arguments of a call of the macro for the instance: register names for a
// Go macro, register numbers for a WORD macro, and the values of the constants.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func (m *Macro) Args(inst Inst) []string {
	out := make([]string, len(m.form.params))

	for i, p := range m.form.params {
		switch {
		case p.imm:
			out[i] = strconv.Itoa(inst.imm[p.name])
		case m.cand == nil:
			out[i] = strconv.Itoa(inst.num[p.slot] + p.member)
		default:
			out[i] = m.Prefix(p) + strconv.Itoa(inst.num[p.slot]+p.member)
		}
	}

	return out
}

// Prefix gives the prefix of the Go name of the register of a parameter: V, F or R.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func (m *Macro) Prefix(p Param) string {
	slot := m.form.slots[p.slot]

	switch {
	case slot.class != ClassSIMD:
		return "R"
	case slot.op.kind == Scalar && m.cand != nil && m.cand.fp:
		return "F"
	}

	return "V"
}

// Check assembles a call of each macro with other registers and constants than the
// probes used, with the Go assembler, and the same instruction with zig cc, and keeps
// the macros whose machine code is the same.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func (st *Stage) Check(ctx context.Context) error {
	dir := filepath.Join(st.work, "check")
	if err := st.WriteHeaders(dir); err != nil {
		return err
	}

	var calls, lines []string

	for _, m := range st.macros {
		inst := m.form.InstOf(High)
		calls = append(calls, m.Call(inst))
		lines = append(lines, m.form.GNU(inst))
	}

	goCode, err := GoArm(ctx, filepath.Join(dir, "go"), dir, calls)
	if err != nil {
		return err
	}

	ref, errs, err := ZigArm(ctx, st.Zig(filepath.Join("check", "zig"), FullCPU), lines)
	if err != nil {
		return err
	}

	bad := map[*Macro]bool{}

	for i, m := range st.macros {
		switch {
		case ref[i] == nil:
			st.skipped[m.form.in.name] = "check: zig cc: " + errs[i]
		case SameWord(goCode[i], ref[i]):
			continue
		case m.cand != nil:
			m.cand, m.body = nil, ""

			continue
		default:
			st.skipped[m.form.in.name] = fmt.Sprintf(
				"check: Go % x, zig % x", goCode[i], ref[i],
			)
		}

		bad[m] = true
	}

	st.KeepMacros(func(m *Macro) bool {
		return !bad[m]
	})

	return nil
}

// Write writes the headers and the calls into out/arm/internal, and reports the
// intrinsics without a macro.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func (st *Stage) Write(total int) error {
	dir := filepath.Join(st.o.Out(), "arm", "internal")
	if err := st.WriteHeaders(dir); err != nil {
		return err
	}

	if err := st.WriteCalls(dir); err != nil {
		return err
	}

	words := 0

	for _, m := range st.macros {
		if m.cand == nil {
			words++
		}
	}

	_, _ = fmt.Fprintf(st.log, "arm: %d macros of %d intrinsics (%d with WORD)\n",
		len(st.macros), total, words)

	return st.Report(filepath.Join(st.work, "skipped.txt"))
}

// Report writes why each intrinsic without a macro has none, and the count of each
// reason to the log.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func (st *Stage) Report(file string) error {
	names := make([]string, 0, len(st.skipped))
	for n := range st.skipped {
		names = append(names, n)
	}

	sort.Strings(names)

	var (
		b       strings.Builder
		reasons = map[string]int{}
	)

	for _, n := range names {
		b.WriteString(n + ": " + st.skipped[n] + "\n")
		reasons[core.FirstWords(st.skipped[n])]++
	}

	_, _ = fmt.Fprintf(st.log, "arm: %d intrinsics without a macro (%s)\n", len(names), file)

	keys := make([]string, 0, len(reasons))
	for r := range reasons {
		keys = append(keys, r)
	}

	sort.Strings(keys)
	sort.SliceStable(keys, func(i, j int) bool {
		return reasons[keys[i]] > reasons[keys[j]]
	})

	for _, r := range keys {
		_, _ = fmt.Fprintf(st.log, "  %5d %s\n", reasons[r], r)
	}

	return core.WriteFile(file, []byte(b.String()))
}
