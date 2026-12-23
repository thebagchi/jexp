// Package internal is the code of package asmfmt: the format of the Go assembly files and
// their headers.
//
// No benchmark: a tool of the developers (tools/asmfmt and the generator simd/gen), not a
// part of the models.
package internal

import (
	"errors"
	"fmt"
	"path/filepath"
	"regexp"
	"slices"
	"strings"
	"unicode/utf8"
)

// The marks of the format: the line continuation of a macro, the start of a macro, of a
// directive, of the comments and of a string, the separator of instructions, and the
// indentation of the lines of a macro that was on one line. DefaultTab is the columns of
// a tab.
//
// Revisions:
//   - 2026-12-23 23:53: initial creation
const (
	Continuation = `\`
	DefineWord   = "#define"
	DirectiveTag = "#"
	LineComment  = "//"
	BlockComment = "/*"
	Quote        = `"`
	Separator    = ";"
	MacroIndent  = 8
	DefaultTab   = 8
)

// The extensions of the assembly files and of their headers.
//
// Revisions:
//   - 2026-12-23 23:53: initial creation
const (
	AsmExt    = ".s"
	HeaderExt = ".h"
)

// The patterns: OneLineRe splits a macro on one line into its name with the parameters
// and its text.
//
// Revisions:
//   - 2026-12-23 23:53: initial creation
var (
	OneLineRe = regexp.MustCompile(`^#define\s+(\w+(?:\([^)]*\))?)\s+(.*)$`)
)

// The errors: ErrSeparator is a ';' in a line with a /* */ comment or a string, where the
// parts of the line are not clear.
//
// Revisions:
//   - 2026-12-23 23:53: initial creation
var (
	ErrSeparator = errors.New("a ';' in a line with /* */ or a string")
)

// IsAsm reports whether path is an assembly file or a header by its extension.
//
//	if IsAsm(path) { ... }
//
// Revisions:
//   - 2026-12-23 23:53: initial creation
func IsAsm(path string) bool {
	ext := filepath.Ext(path)

	return ext == AsmExt || ext == HeaderExt
}

// Format gives src in the format of go.md: spaces in place of tabs (tab columns each), no
// spaces at the line ends, one instruction on each line without ';', a blank line before
// each macro of more than one line, and the '\' of each macro line one space after the
// longest line of the macro.
//
//	dst, err := Format(src, DefaultTab)
//
// Revisions:
//   - 2026-12-23 23:53: initial creation
func Format(src []byte, tab int) ([]byte, error) {
	lines := strings.Split(string(src), "\n")
	for i, l := range lines {
		lines[i] = strings.TrimRight(ExpandTabs(l, tab), " ")
	}

	lines, err := SplitLines(lines)
	if err != nil {
		return nil, err
	}

	lines = AlignMacros(SpaceMacros(lines))

	return []byte(strings.Join(lines, "\n")), nil
}

// ExpandTabs gives line with spaces in place of its tabs, to the next column that is a
// multiple of tab.
//
//	l := ExpandTabs("\tMOVD\tR1, R2", 8)
//
// Revisions:
//   - 2026-12-23 23:53: initial creation
func ExpandTabs(line string, tab int) string {
	if !strings.Contains(line, "\t") {
		return line
	}

	var (
		b   strings.Builder
		col = 0
	)

	for _, r := range line {
		if r != '\t' {
			b.WriteRune(r)

			col++

			continue
		}

		n := tab - col%tab
		b.WriteString(strings.Repeat(" ", n))

		col += n
	}

	return b.String()
}

// Width gives the columns of a line without tabs.
//
//	w := Width("        MOVD R1, R2")
//
// Revisions:
//   - 2026-12-23 23:53: initial creation
func Width(line string) int {
	return utf8.RuneCountInString(line)
}

// HasContinuation reports whether line goes on in the next line (a macro line).
//
//	if HasContinuation(l) { ... }
//
// Revisions:
//   - 2026-12-23 23:53: initial creation
func HasContinuation(line string) bool {
	return strings.HasSuffix(line, Continuation)
}

// IsMacroStart reports whether line starts a macro of more than one line.
//
//	if IsMacroStart(l) { end := MacroEnd(lines, i) }
//
// Revisions:
//   - 2026-12-23 23:53: initial creation
func IsMacroStart(line string) bool {
	return strings.HasPrefix(line, DefineWord) && HasContinuation(line)
}

// IsComment reports whether line is a // comment.
//
//	if IsComment(l) { ... }
//
// Revisions:
//   - 2026-12-23 23:53: initial creation
func IsComment(line string) bool {
	return strings.HasPrefix(strings.TrimSpace(line), LineComment)
}

// MacroEnd gives the index of the last line of the macro that starts at lines[start]: the
// first line after it without a continuation.
//
//	end := MacroEnd(lines, i)
//
// Revisions:
//   - 2026-12-23 23:53: initial creation
func MacroEnd(lines []string, start int) int {
	end := start
	for end < len(lines)-1 && HasContinuation(lines[end]) {
		end++
	}

	return end
}

// Pad gives line with spaces after it to the width columns.
//
//	l := Pad("MOVD R1, R2", 16)
//
// Revisions:
//   - 2026-12-23 23:53: initial creation
func Pad(line string, width int) string {
	return line + strings.Repeat(" ", max(width-Width(line), 0))
}

// MacroBody gives line without its continuation and the spaces before it.
//
//	body := MacroBody(`        MOVD R1, R2 \`)
//
// Revisions:
//   - 2026-12-23 23:53: initial creation
func MacroBody(line string) string {
	return strings.TrimRight(strings.TrimSuffix(line, Continuation), " ")
}

// SplitComment gives the code of a line and its // comment ("" without a comment).
//
//	code, comment := SplitComment("MOVD R1, R2 // copy")
//
// Revisions:
//   - 2026-12-23 23:53: initial creation
func SplitComment(line string) (string, string) {
	i := strings.Index(line, LineComment)
	if i < 0 {
		return line, ""
	}

	return line[:i], line[i:]
}

// Instructions gives the instructions of code that has ';': the parts between the ';',
// without the empty parts and the spaces at their ends.
//
//	ins, err := Instructions("MOVD R1, R2; MOVD R3, R4")
//
// Revisions:
//   - 2026-12-23 23:53: initial creation
func Instructions(code string) ([]string, error) {
	if strings.Contains(code, BlockComment) || strings.Contains(code, Quote) {
		return nil, ErrSeparator
	}

	var ins []string

	for p := range strings.SplitSeq(code, Separator) {
		if p = strings.TrimSpace(p); p != "" {
			ins = append(ins, p)
		}
	}

	return ins, nil
}

// SplitLines gives lines with one instruction on each line (SplitMacro, SplitDefine and
// SplitLine). The other directives (#include, #ifdef) do not change.
//
//	lines, err := SplitLines(lines)
//
// Revisions:
//   - 2026-12-23 23:53: initial creation
func SplitLines(lines []string) ([]string, error) {
	out := make([]string, 0, len(lines))

	for i := 0; i < len(lines); i++ {
		var (
			l     = lines[i]
			start = i
			more  []string
			err   error
		)

		switch {
		case IsMacroStart(l):
			i = MacroEnd(lines, i)
			more, err = SplitMacro(lines[start : i+1])
		case strings.HasPrefix(l, DefineWord):
			more, err = SplitDefine(l)
		case strings.HasPrefix(strings.TrimSpace(l), DirectiveTag):
			more = []string{l}
		default:
			more, err = SplitLine(l, "")
		}

		if err != nil {
			return nil, fmt.Errorf("line %d: %w", start+1, err)
		}

		out = append(out, more...)
	}

	return out, nil
}

// SplitLine gives the lines of one line with one instruction on each line: the indentation
// of the line, then the instruction; sep ends each line but the last. A // comment stays at
// the end of the last line.
//
//	lines, err := SplitLine("        MOVD R1, R2; MOVD R3, R4", "")
//
// Revisions:
//   - 2026-12-23 23:53: initial creation
func SplitLine(line, sep string) ([]string, error) {
	code, comment := SplitComment(line)
	if !strings.Contains(code, Separator) {
		return []string{line}, nil
	}

	ins, err := Instructions(code)
	if err != nil {
		return nil, err
	}

	if len(ins) == 0 {
		return []string{""}, nil
	}

	var (
		indent = line[:len(line)-len(strings.TrimLeft(line, " "))]
		out    = make([]string, len(ins))
	)

	for k, in := range ins {
		out[k] = indent + in + sep
	}

	last := len(out) - 1
	out[last] = strings.TrimSuffix(out[last], sep)

	if comment != "" {
		out[last] += " " + comment
	}

	return out, nil
}

// SplitMacro gives the lines of a macro of more than one line (block, from the #define line
// to the last line) with one instruction on each line. A line with a // comment does not
// change.
//
//	lines, err := SplitMacro(lines[i : end+1])
//
// Revisions:
//   - 2026-12-23 23:53: initial creation
func SplitMacro(block []string) ([]string, error) {
	out := []string{block[0]}

	for _, l := range block[1:] {
		body := MacroBody(l)
		if _, comment := SplitComment(body); comment != "" {
			out = append(out, l)

			continue
		}

		lines, err := SplitLine(body, " "+Continuation)
		if err != nil {
			return nil, err
		}

		if HasContinuation(l) {
			lines[len(lines)-1] += " " + Continuation
		}

		out = append(out, lines...)
	}

	return out, nil
}

// SplitDefine gives the lines of a macro on one line: with ';' a macro of one instruction
// on each line, its comment on a line above; else the line.
//
//	lines, err := SplitDefine("#define F_ADD(d, a, b) MOVUPS a, d; ADDPS b, d // d = a + b")
//
// Revisions:
//   - 2026-12-23 23:53: initial creation
func SplitDefine(line string) ([]string, error) {
	code, comment := SplitComment(line)

	m := OneLineRe.FindStringSubmatch(strings.TrimRight(code, " "))
	if m == nil || !strings.Contains(m[2], Separator) {
		return []string{line}, nil
	}

	ins, err := Instructions(m[2])
	if err != nil {
		return nil, err
	}

	var out []string
	if comment != "" {
		out = append(out, comment)
	}

	out = append(out, DefineWord+" "+m[1]+" "+Continuation)

	for k, in := range ins {
		l := strings.Repeat(" ", MacroIndent) + in
		if k < len(ins)-1 {
			l += " " + Continuation
		}

		out = append(out, l)
	}

	return out, nil
}

// SpaceMacros gives lines with a blank line before each macro of more than one line (and
// before the comment lines above it) that follows a line of code.
//
//	lines = SpaceMacros(lines)
//
// Revisions:
//   - 2026-12-23 23:53: initial creation
func SpaceMacros(lines []string) []string {
	blank := make(map[int]bool)

	for i, l := range lines {
		if !IsMacroStart(l) {
			continue
		}

		top := i
		for top > 0 && IsComment(lines[top-1]) {
			top--
		}

		if top > 0 && strings.TrimSpace(lines[top-1]) != "" {
			blank[top] = true
		}
	}

	out := make([]string, 0, len(lines)+len(blank))

	for i, l := range lines {
		if blank[i] {
			out = append(out, "")
		}

		out = append(out, l)
	}

	return out
}

// AlignMacros gives lines with the '\' of each macro line one space after the longest line
// of the macro.
//
//	lines = AlignMacros(lines)
//
// Revisions:
//   - 2026-12-23 23:53: initial creation
func AlignMacros(lines []string) []string {
	out := slices.Clone(lines)

	for i := 0; i < len(out); i++ {
		if !IsMacroStart(out[i]) {
			continue
		}

		var (
			end   = MacroEnd(out, i)
			width = 0
		)

		for k := i; k <= end; k++ {
			width = max(width, Width(MacroBody(out[k])))
		}

		for k := i; k <= end; k++ {
			if HasContinuation(out[k]) {
				out[k] = Pad(MacroBody(out[k]), width+1) + Continuation
			}
		}

		i = end
	}

	return out
}
