// Package internal is the code of the command convention.
package internal

import (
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
)

// The exit codes: ExitOK when every file keeps the conventions, ExitFound when some file
// does not, ExitError when a file cannot be read or written.
const (
	ExitOK    = 0
	ExitFound = 1
	ExitError = 2
)

// FileMode is the mode of a file that -fix writes, and BracesPerBlock the braces of a
// block.
const (
	FileMode       = 0o644
	BracesPerBlock = 2
)

// Options is what the command line asks: whether to put the blocks on lines of their own,
// and whether to check the generated files too.
type Options struct {
	fix       bool
	generated bool
}

// NewOptions gives the default options: show the blocks of the files that are not generated.
func NewOptions() Options {
	return Options{fix: false, generated: false}
}

// WithFix gives o with or without the change of the files.
func (o Options) WithFix(fix bool) Options {
	o.fix = fix

	return o
}

// WithGenerated gives o with or without the generated files.
func (o Options) WithGenerated(generated bool) Options {
	o.generated = generated

	return o
}

// Run checks the Go files under each directory of dirs (the current directory when there
// is none), writes each block on one line to out, and with fix puts each on lines of its
// own. Generated files are left out unless the options ask for them.
func Run(out io.Writer, dirs []string, o Options) int {
	if len(dirs) == 0 {
		dirs = []string{"."}
	}

	code := ExitOK

	for _, dir := range dirs {
		files, err := GoFiles(dir)
		if err != nil {
			_, _ = fmt.Fprintln(out, err)

			return ExitError
		}

		for _, file := range files {
			found, err := CheckFile(out, file, o)
			if err != nil {
				_, _ = fmt.Fprintln(out, err)

				return ExitError
			}

			if found && !o.fix {
				code = ExitFound
			}
		}
	}

	return code
}

// GoFiles gives the Go files under dir, without the directories whose name starts with a
// dot or is testdata or vendor.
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

	bodies := OneLineBlocks(fset, f)
	for _, b := range bodies {
		_, _ = fmt.Fprintf(out, "%s: block on one line\n", fset.Position(b.open))
	}

	if len(bodies) == 0 || !o.fix {
		return len(bodies) > 0, nil
	}

	return true, WriteExpanded(file, src, fset, bodies)
}

// Block is a pair of braces that may not be on one line: the positions of its braces.
type Block struct {
	open  token.Pos
	close token.Pos
}

// OneLineBlocks gives the blocks of the file that are on one line and not empty: the
// bodies of functions, function literals, if, for, switch, select and plain blocks, and
// struct and interface types.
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

// WriteExpanded writes the file with a line break after the opening brace and before the
// closing brace of each block, formatted.
func WriteExpanded(file string, src []byte, fset *token.FileSet, blocks []Block) error {
	cuts := make([]int, 0, BracesPerBlock*len(blocks))
	for _, b := range blocks {
		cuts = append(cuts, fset.Position(b.open).Offset+1, fset.Position(b.close).Offset)
	}

	sort.Sort(sort.Reverse(sort.IntSlice(cuts)))

	text := string(src)
	for _, at := range cuts {
		text = text[:at] + "\n" + text[at:]
	}

	code, err := format.Source([]byte(text))
	if err != nil {
		return fmt.Errorf("format %s: %w", file, err)
	}

	//nolint:gosec // a Go file under a directory of the command line
	if err := os.WriteFile(file, code, FileMode); err != nil {
		return fmt.Errorf("write: %w", err)
	}

	return nil
}
