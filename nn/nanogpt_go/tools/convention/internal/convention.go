// Package internal is the code of the command convention. It checks two rules of go.md:
// no block on one line, and two or more local variables that get a value one after the
// other are in one var block. A third rule: each function of the code that has a loop has
// a benchmark (bench.go).
//
// No benchmark: a tool of the developers, not a part of the models.
package internal

import (
	"bytes"
	"fmt"
	"go/ast"
	"go/format"
	"go/parser"
	"go/token"
	"io"
	"io/fs"
	"os"
	"path/filepath"
	"sort"
	"strings"

	"github.com/thebagchi/jexp/nn/nanogpt_go/internal/fileio"
	"github.com/thebagchi/jexp/nn/nanogpt_go/internal/safe"
)

// The exit codes: ExitOK when every file keeps the conventions, ExitFound when some file
// does not, ExitError when a file cannot be read or written.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
const (
	ExitOK    = 0
	ExitFound = 1
	ExitError = 2
)

// FileMode is the mode of a file that -fix writes; MinRun is the number of := statements
// one after the other that must be a var block.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
//   - 2026-12-19 10:31: quantized matrices, Q1_0, SWAR decoders, var blocks
const (
	FileMode = 0o644
	MinRun   = 2
)

// Options is what the command line asks: whether to put the blocks on lines of their own,
// whether to check the generated files too, and whether to check the benchmarks.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
//   - 2026-12-19 21:41: a benchmark for each function, convention check
type Options struct {
	fix       bool
	generated bool
	bench     bool
}

// NewOptions gives the default options: show the blocks of the files that are not
// generated, and the functions without a benchmark.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
//   - 2026-12-19 21:41: a benchmark for each function, convention check
func NewOptions() Options {
	return Options{fix: false, generated: false, bench: true}
}

// WithFix gives o with or without the change of the files.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func (o Options) WithFix(fix bool) Options {
	o.fix = fix

	return o
}

// WithBench gives o with or without the check of the benchmarks (CheckBench).
//
// Revisions:
//   - 2026-12-19 21:41: initial creation
func (o Options) WithBench(bench bool) Options {
	o.bench = bench

	return o
}

// WithGenerated gives o with or without the generated files.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func (o Options) WithGenerated(generated bool) Options {
	o.generated = generated

	return o
}

// Run checks the Go files under each directory of dirs (the current directory when there
// is none), writes each block on one line, each run of := statements and each function
// without a benchmark to out, and with fix changes the first two. Generated files are left
// out unless the options ask for them.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
//   - 2026-12-19 21:41: a benchmark for each function, convention check
//   - 2026-12-28 11:00: a panic gives ExitPanic (safe.Main)
func Run(out, errOut io.Writer, dirs []string, o Options) int {
	return safe.Main(errOut, func() int {
		if len(dirs) == 0 {
			dirs = []string{"."}
		}

		code := ExitOK

		for _, dir := range dirs {
			found, err := CheckDir(out, dir, o)
			if err != nil {
				_, _ = fmt.Fprintln(out, err)

				return ExitError
			}

			if found {
				code = ExitFound
			}
		}

		return code
	})
}

// CheckDir checks the Go files under dir (CheckFile, and CheckBench when the options ask)
// and tells whether it found something that -fix does not change.
//
// Revisions:
//   - 2026-12-19 21:41: initial creation
func CheckDir(out io.Writer, dir string, o Options) (bool, error) {
	files, err := GoFiles(dir)
	if err != nil {
		return false, err
	}

	result := false

	for _, file := range files {
		found, err := CheckFile(out, file, o)
		if err != nil {
			return false, err
		}

		result = result || found && !o.fix
	}

	if !o.bench {
		return result, nil
	}

	found, err := CheckBench(out, files, o)

	return result || found, err
}

// GoFiles gives the Go files under dir, without the directories whose name starts with a
// dot or is testdata or vendor.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func GoFiles(dir string) ([]string, error) {
	var files []string

	err := filepath.WalkDir(dir, func(path string, d fs.DirEntry, err error) error {
		if err != nil {
			return err
		}

		name := d.Name()
		if d.IsDir() && path != dir &&
			(strings.HasPrefix(name, ".") || name == "testdata" || name == "vendor") {
			return filepath.SkipDir
		}

		if !d.IsDir() && strings.HasSuffix(name, ".go") {
			files = append(files, path)
		}

		return nil
	})
	if err != nil {
		return nil, fmt.Errorf("walk %s: %w", dir, err)
	}

	return files, nil
}

// CheckFile writes each block of the file that is on one line to out, puts each on lines
// of its own when the options ask, and tells whether it found any.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
//   - 2026-12-19 10:31: quantized matrices, Q1_0, SWAR decoders, var blocks
func CheckFile(out io.Writer, file string, o Options) (bool, error) {
	src, err := os.ReadFile(file)
	if err != nil {
		return false, fmt.Errorf("read: %w", err)
	}

	fset := token.NewFileSet()

	f, err := parser.ParseFile(fset, file, src, parser.ParseComments)
	if err != nil {
		return false, fmt.Errorf("parse: %w", err)
	}

	if ast.IsGenerated(f) && !o.generated {
		return false, nil
	}

	var edits []Edit

	for _, b := range OneLineBlocks(fset, f) {
		_, _ = fmt.Fprintf(out, "%s: block on one line\n", fset.Position(b.open))
		edits = append(edits, b.Edits(fset)...)
	}

	for _, run := range AssignRuns(fset, f) {
		_, _ = fmt.Fprintf(out, "%s: %d := statements, not a var block\n",
			fset.Position(run[0].Pos()), len(run))
		edits = append(edits, VarBlockEdits(fset, src, run)...)
	}

	if len(edits) == 0 || !o.fix {
		return len(edits) > 0, nil
	}

	return true, WriteEdited(file, src, edits)
}

// Edit puts text in place of the bytes at..end-1 of a file (nothing when end is at).
//
// Revisions:
//   - 2026-12-19 10:31: initial creation
type Edit struct {
	at, end int
	text    string
}

// Edits gives the line breaks after the opening brace and before the closing brace.
//
// Revisions:
//   - 2026-12-19 10:31: initial creation
func (b Block) Edits(fset *token.FileSet) []Edit {
	open, closing := fset.Position(b.open).Offset+1, fset.Position(b.close).Offset

	return []Edit{
		{at: open, end: open, text: "\n"},
		{at: closing, end: closing, text: "\n"},
	}
}

// AssignRuns gives the runs of MinRun or more statements "name := value" (one name, one
// value) on lines one after the other, in the statement lists of the file.
//
// Revisions:
//   - 2026-12-19 10:31: initial creation
func AssignRuns(fset *token.FileSet, f *ast.File) [][]*ast.AssignStmt {
	var runs [][]*ast.AssignStmt

	ast.Inspect(f, func(n ast.Node) bool {
		if list, ok := StmtList(n); ok {
			runs = append(runs, RunsOf(fset, list)...)
		}

		return true
	})

	return runs
}

// StmtList gives the statements of a block, a case or a select case.
//
// Revisions:
//   - 2026-12-19 10:31: initial creation
func StmtList(n ast.Node) ([]ast.Stmt, bool) {
	switch x := n.(type) {
	case *ast.BlockStmt:
		return x.List, true
	case *ast.CaseClause:
		return x.Body, true
	case *ast.CommClause:
		return x.Body, true
	default:
		return nil, false
	}
}

// RunsOf gives the runs of AssignRuns in one statement list.
//
// Revisions:
//   - 2026-12-19 10:31: initial creation
func RunsOf(fset *token.FileSet, list []ast.Stmt) [][]*ast.AssignStmt {
	var (
		runs [][]*ast.AssignStmt
		cur  []*ast.AssignStmt
	)

	flush := func() {
		if len(cur) >= MinRun {
			runs = append(runs, cur)
		}

		cur = nil
	}

	for _, st := range list {
		a, ok := st.(*ast.AssignStmt)
		if !ok || a.Tok != token.DEFINE || len(a.Lhs) != 1 || len(a.Rhs) != 1 {
			flush()

			continue
		}

		if len(cur) > 0 && !NextLine(fset, cur[len(cur)-1], a) {
			flush()
		}

		cur = append(cur, a)
	}

	flush()

	return runs
}

// NextLine tells if statement b starts on the line after the end of statement a.
//
// Revisions:
//   - 2026-12-19 10:31: initial creation
func NextLine(fset *token.FileSet, a, b ast.Node) bool {
	return fset.Position(b.Pos()).Line == fset.Position(a.End()).Line+1
}

// VarBlockEdits changes a run of := statements into a var block: "var (" before the
// first, "=" for each ":=", and ")" after the line of the last.
//
// Revisions:
//   - 2026-12-19 10:31: initial creation
func VarBlockEdits(fset *token.FileSet, src []byte, run []*ast.AssignStmt) []Edit {
	var (
		first = fset.Position(run[0].Pos()).Offset
		open  = "var (\n"
	)

	if prev := LastByte(src[:first]); prev != '{' && prev != ':' && prev != '\n' {
		open = "\n" + open // a declaration is not cuddled (wsl)
	}

	edits := []Edit{{at: first, end: first, text: open}}

	for _, a := range run {
		at := fset.Position(a.TokPos).Offset
		edits = append(edits, Edit{at: at, end: at + len(":="), text: "="})
	}

	last := fset.Position(run[len(run)-1].End()).Offset
	for last < len(src) && src[last] != '\n' {
		last++
	}

	closing := "\n)"
	if next := FirstByte(src[last:]); next != '}' && next != '\n' && !CaseNext(src[last:]) {
		closing += "\n" // the next statement is not cuddled with the declaration
	}

	return append(edits, Edit{at: last, end: last, text: closing})
}

// LastByte gives the last byte before the line of the end of b that is not a space or a
// tab: '\n' if that line is empty, 0 if there is none.
//
// Revisions:
//   - 2026-12-19 10:31: initial creation
func LastByte(b []byte) byte {
	t := bytes.TrimRight(b, " \t")
	if !bytes.HasSuffix(t, []byte("\n")) {
		return 0
	}

	t = bytes.TrimRight(t[:len(t)-1], " \t")
	if len(t) == 0 || t[len(t)-1] == '\n' {
		return '\n'
	}

	return t[len(t)-1]
}

// FirstByte gives the first byte of the line after the start of b that is not a space or
// a tab: '\n' if that line is empty, 0 if there is none.
//
// Revisions:
//   - 2026-12-19 10:31: initial creation
func FirstByte(b []byte) byte {
	t := bytes.TrimLeft(bytes.TrimPrefix(b, []byte("\n")), " \t")
	if len(t) == 0 {
		return 0
	}

	return t[0]
}

// CaseNext tells if the line after the start of b is a case or the default of a switch.
//
// Revisions:
//   - 2026-12-19 10:31: initial creation
func CaseNext(b []byte) bool {
	t := bytes.TrimLeft(bytes.TrimPrefix(b, []byte("\n")), " \t")

	return bytes.HasPrefix(t, []byte("case ")) || bytes.HasPrefix(t, []byte("default:"))
}

// Block is a pair of braces that may not be on one line: the positions of its braces.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
type Block struct {
	open  token.Pos
	close token.Pos
}

// OneLineBlocks gives the blocks of the file that are on one line and not empty: the
// bodies of functions, function literals, if, for, switch, select and plain blocks, and
// struct and interface types.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func OneLineBlocks(fset *token.FileSet, f *ast.File) []Block {
	var out []Block

	line := func(p token.Pos) int {
		return fset.Position(p).Line
	}

	ast.Inspect(f, func(n ast.Node) bool {
		if b := BlockOf(n); b.open.IsValid() && line(b.open) == line(b.close) {
			out = append(out, b)
		}

		return true
	})

	return out
}

// BlockOf gives the braces of a node that is a block, or a block with no positions.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func BlockOf(n ast.Node) Block {
	switch x := n.(type) {
	case *ast.BlockStmt:
		if len(x.List) > 0 {
			return Block{open: x.Lbrace, close: x.Rbrace}
		}
	case *ast.StructType:
		if x.Fields != nil && len(x.Fields.List) > 0 {
			return Block{open: x.Fields.Opening, close: x.Fields.Closing}
		}
	case *ast.InterfaceType:
		if x.Methods != nil && len(x.Methods.List) > 0 {
			return Block{open: x.Methods.Opening, close: x.Methods.Closing}
		}
	}

	return Block{open: token.NoPos, close: token.NoPos}
}

// WriteEdited writes the file with the edits (they do not overlap), formatted.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
//   - 2026-12-19 10:31: quantized matrices, Q1_0, SWAR decoders, var blocks
//   - 2026-12-28 08:00: the file through a temporary file (fileio)
func WriteEdited(file string, src []byte, edits []Edit) error {
	sort.SliceStable(edits, func(i, j int) bool {
		return edits[i].at > edits[j].at
	})

	text := string(src)
	for _, e := range edits {
		text = text[:e.at] + e.text + text[e.end:]
	}

	code, err := format.Source([]byte(text))
	if err != nil {
		return fmt.Errorf("format %s: %w", file, err)
	}

	if err := fileio.WriteBytes(file, FileMode, code); err != nil {
		return fmt.Errorf("write: %w", err)
	}

	return nil
}
