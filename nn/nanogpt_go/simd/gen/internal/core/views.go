package core

import (
	"strings"
)

// CommentWidth is the width of the comment lines of a generated header.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
const (
	CommentWidth = 92
)

// HeaderView is the data of the template of one header file.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
type HeaderView struct {
	file     string
	feature  string
	version  string
	compiler string
	macros   []MacroView
}

// MacroView is the data of the template of one macro.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
type MacroView struct {
	name    string
	params  []string
	comment []string
	body    string
}

// NewHeaderView gives the data of the template of a header: its file, its CPU feature,
// and its macros. From sets the source of the macros.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func NewHeaderView(file, feature string, macros []MacroView) HeaderView {
	return HeaderView{file: file, feature: feature, version: "", compiler: "", macros: macros}
}

// From gives the view with the version of the data and the compiler of the macros.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func (h HeaderView) From(version, compiler string) HeaderView {
	h.version, h.compiler = version, compiler

	return h
}

// NewMacroView gives the data of the template of one macro.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func NewMacroView(name string, params, comment []string, body string) MacroView {
	return MacroView{name: name, params: params, comment: comment, body: body}
}

// File gives the name of the header file.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func (h HeaderView) File() string {
	return h.file
}

// Feature gives the CPU feature of the header.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func (h HeaderView) Feature() string {
	return h.feature
}

// Version gives the version of the Intel data.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func (h HeaderView) Version() string {
	return h.version
}

// Compiler gives the compilers of the oracle.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func (h HeaderView) Compiler() string {
	return h.compiler
}

// Macros gives the macros of the header.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func (h HeaderView) Macros() []MacroView {
	return h.macros
}

// Name gives the name of the macro.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func (m MacroView) Name() string {
	return m.name
}

// Params gives the parameters of the macro.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func (m MacroView) Params() []string {
	return m.params
}

// Lines gives the comment lines of the macro.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func (m MacroView) Lines() []string {
	out := make([]string, 0, len(m.comment))

	for _, c := range m.comment {
		switch {
		case c == "":
			out = append(out, "//")
		case strings.HasPrefix(c, "\t"):
			out = append(out, "//"+c)
		default:
			out = append(out, "// "+c)
		}
	}

	return out
}

// Body gives the body of the macro, after the parameter list.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func (m MacroView) Body() string {
	return m.body
}

// Wrap splits the text into lines of at most width characters.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func Wrap(text string, width int) []string {
	var (
		out  []string
		line string
	)

	for w := range strings.FieldsSeq(text) {
		if line != "" && len(line)+1+len(w) > width {
			out = append(out, line)
			line = ""
		}

		if line != "" {
			line += " "
		}

		line += w
	}

	return append(out, line)
}

// CallsView is the data of the templates of the macro calls of a package.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
type CallsView struct {
	headers []string
	calls   []CallView
}

// CallView is one macro call: the function, the macro and the call.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
type CallView struct {
	fn   string
	name string
	call string
}

// NewCallsView gives the data of the templates of the calls: the headers and the calls.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func NewCallsView(headers []string, calls []CallView) CallsView {
	return CallsView{headers: headers, calls: calls}
}

// NewCallView gives one macro call: the function, the macro and the call.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func NewCallView(fn, name, call string) CallView {
	return CallView{fn: fn, name: name, call: call}
}

// Headers gives the header files.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func (c CallsView) Headers() []string {
	return c.headers
}

// Calls gives the macro calls.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func (c CallsView) Calls() []CallView {
	return c.calls
}

// Func gives the name of the function of the call.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func (c CallView) Func() string {
	return c.fn
}

// Name gives the name of the macro.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func (c CallView) Name() string {
	return c.name
}

// Call gives the call of the macro.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func (c CallView) Call() string {
	return c.call
}
