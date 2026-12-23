// Package asmfmt formats Go assembly files (.s) and their headers (.h) as go.md asks: spaces
// in place of tabs, one instruction on each line without ';', a blank line before each
// macro of more than one line, and the '\' of each macro line one space after the longest
// line of the macro. The command tools/asmfmt formats the files of the repository with it,
// and the generator simd/gen formats each file that it writes.
package asmfmt

import "github.com/thebagchi/jexp/nn/nanogpt_go/simd/asmfmt/internal"

// DefaultTab is the columns of a tab.
//
// Revisions:
//   - 2026-12-23 23:53: initial creation
const (
	DefaultTab = internal.DefaultTab
)

// ErrSeparator is the error of a ';' in a line with a /* */ comment or a string.
//
// Revisions:
//   - 2026-12-23 23:53: initial creation
var (
	ErrSeparator = internal.ErrSeparator
)

// Format gives src in the format of go.md, with tabs of tab columns. A second Format
// changes nothing.
//
// Example:
//
//	dst, err := asmfmt.Format([]byte("\tMOVD\tR1, R2; RET\n"), asmfmt.DefaultTab)
//	// dst is "        MOVD    R1, R2\n        RET\n"
//
// Revisions:
//   - 2026-12-23 23:53: initial creation
func Format(src []byte, tab int) ([]byte, error) {
	return internal.Format(src, tab)
}

// IsAsm reports whether path is a Go assembly file or a header, by its extension.
//
// Example:
//
//	asmfmt.IsAsm("quant_arm64.s") // true
//	asmfmt.IsAsm("quant.go")      // false
//
// Revisions:
//   - 2026-12-23 23:53: initial creation
func IsAsm(path string) bool {
	return internal.IsAsm(path)
}
