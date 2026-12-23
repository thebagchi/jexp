package arm

import (
	"fmt"
	"go/format"
	"path/filepath"
	"sort"
	"strconv"
	"strings"

	"github.com/thebagchi/jexp/nn/nanogpt_go/simd/gen/internal/core"
)

// WriteHeaders writes one header for each feature into dir, with the macros in the order
// of the Arm data.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
//   - 2026-12-24 00:04: asmfmt, the format of the assembly files
func (st *Stage) WriteHeaders(dir string) error {
	if err := core.MakeDir(dir); err != nil {
		return err
	}

	if err := core.RemoveGlob(filepath.Join(dir, "*.h")); err != nil {
		return err
	}

	byFeature := map[string][]*Macro{}

	for _, m := range st.macros {
		byFeature[m.feature] = append(byFeature[m.feature], m)
	}

	for f, macros := range byFeature {
		views := make([]core.MacroView, 0, len(macros))
		for _, m := range macros {
			views = append(views, m.View())
		}

		h := core.NewHeaderView(f+".h", f, views).From(st.version, "zig cc")

		text, err := Render("armheader.h.tmpl", h)
		if err != nil {
			return err
		}

		err = core.WriteOutput(filepath.Join(dir, h.File()), []byte(text))
		if err != nil {
			return err
		}
	}

	return nil
}

// View gives the data of the template of the macro.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
//   - 2026-12-18 00:17: Fix the SIMD generator and remove the Intel and Arm descriptions
func (m *Macro) View() core.MacroView {
	var (
		in      = m.form.in
		comment = []string{in.name}
		params  = make([]string, len(m.form.params))
	)

	comment = append(comment, "", "\t"+Proto(in), "\t"+m.feature+": "+InstrText(in))

	if m.cand == nil {
		mnem := strings.ToLower(m.form.mnem)
		comment = append(comment,
			"\tThe Go assembler has no form of "+mnem+", so the macro",
			"\twrites the machine word with WORD and takes register numbers.")
	}

	for i, p := range m.form.params {
		params[i] = p.name
		comment = append(comment, "\t"+p.name+": "+m.Note(p))
	}

	return core.NewMacroView(m.name, params, comment, m.body)
}

// Proto gives the C prototype of the intrinsic.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func Proto(in *In) string {
	args := make([]string, len(in.args))
	for i, a := range in.args {
		sep := " "
		if strings.HasSuffix(a.ctype, "*") {
			sep = ""
		}

		args[i] = a.ctype + sep + a.name
	}

	return in.ret + " " + in.name + "(" + strings.Join(args, ", ") + ")"
}

// InstrText gives the instruction of the intrinsic in the syntax of the Arm data.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func InstrText(in *In) string {
	if len(in.instrs) == 1 && in.instrs[0].mnem == "NOP" {
		return "no instruction (the macro copies the register)"
	}

	parts := make([]string, len(in.instrs))
	for i, ins := range in.instrs {
		parts[i] = strings.ToLower(ins.mnem) + " " + ins.ops
	}

	return strings.Join(parts, "; ")
}

// Note gives the note of a parameter: what it takes, and whether it gets the result.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func (m *Macro) Note(p Param) string {
	if p.imm {
		return "a constant, " + strconv.Itoa(p.lo) + " to " + strconv.Itoa(p.hi)
	}

	note := m.RegNote(p)
	if p.member > 0 {
		note = "the register after " + m.form.params[m.ParamIndex(p)-1].name
		if m.cand == nil {
			note += " (the macro does not use it)"
		}
	}

	if p.note != "" {
		note += "; " + p.note
	}

	return note
}

// ParamIndex gives the place of the parameter in the parameters of the macro.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func (m *Macro) ParamIndex(p Param) int {
	for i, q := range m.form.params {
		if q.name == p.name {
			return i
		}
	}

	return -1
}

// RegNote gives what a register parameter takes.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func (m *Macro) RegNote(p Param) string {
	var (
		slot = m.form.slots[p.slot]
		top  = m.RegTop(p)
		kind = m.RegKind(p)
	)

	if m.cand == nil {
		return "the number of " + kind + ", 0 to " + strconv.Itoa(top)
	}

	if top < MaxV && slot.class == ClassSIMD {
		return kind + ", V0 to V" + strconv.Itoa(top)
	}

	return kind
}

// RegTop gives the highest number of the register of a parameter: the highest that its
// field holds, 15 for the element of a 16-bit lane, else 31.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func (m *Macro) RegTop(p Param) int {
	if f, ok := m.FieldOf(p.name); ok && f.limit > 0 {
		return f.limit
	}

	if m.form.LowOnly(p.slot) {
		return MaxVm
	}

	return MaxV
}

// RegKind gives the kind of the register of a parameter.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func (m *Macro) RegKind(p Param) string {
	slot := m.form.slots[p.slot]

	switch {
	case slot.class == ClassMem:
		return "the general register of the address"
	case slot.class == ClassGPR && slot.wide:
		return "a general register (64 bits)"
	case slot.class == ClassGPR:
		return "a general register (32 bits)"
	case m.Prefix(p) == "F":
		return "an F register"
	}

	return "a V register"
}

// FieldOf gives the field of the parameter in the word of a WORD macro.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func (m *Macro) FieldOf(name string) (Field, bool) {
	for _, f := range m.word.fields {
		if f.param == name {
			return f, true
		}
	}

	return NewArmField(""), false
}

// Call gives the call of the macro with the registers and constants of the instance.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func (m *Macro) Call(inst Inst) string {
	return m.name + "(" + strings.Join(m.Args(inst), ", ") + ")"
}

// WriteCalls writes into dir the calls of the macros (calls_arm64.s and its Go
// declarations), so that the build of the package for arm64 assembles every macro, and
// the file of the package comment.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func (st *Stage) WriteCalls(dir string) error {
	paths, err := core.Glob(filepath.Join(dir, "*.h"))
	if err != nil {
		return err
	}

	headers := make([]string, len(paths))
	for i, p := range paths {
		headers[i] = filepath.Base(p)
	}

	sort.Strings(headers)

	calls := make([]core.CallView, len(st.macros))
	for i, m := range st.macros {
		calls[i] = core.NewCallView("Check"+m.name, m.name, m.Call(m.form.InstOf(High)))
	}

	view := core.NewCallsView(headers, calls)

	files := map[string]string{
		"armcalls.s.tmpl":  "calls_arm64.s",
		"armcalls.go.tmpl": "calls_arm64.go",
		"armdoc.go.tmpl":   "doc.go",
	}

	for tmpl, file := range files {
		if err := WriteTemplate(dir, tmpl, file, view); err != nil {
			return err
		}
	}

	return nil
}

// WriteTemplate renders the template with the view into dir/file, formatted when it is
// a Go file.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
//   - 2026-12-24 00:04: asmfmt, the format of the assembly files
func WriteTemplate(dir, tmpl, file string, view any) error {
	text, err := Render(tmpl, view)
	if err != nil {
		return err
	}

	code := []byte(text)

	if filepath.Ext(file) == ".go" {
		if code, err = format.Source(code); err != nil {
			return fmt.Errorf("format %s: %w", file, err)
		}
	}

	return core.WriteOutput(filepath.Join(dir, file), code)
}
