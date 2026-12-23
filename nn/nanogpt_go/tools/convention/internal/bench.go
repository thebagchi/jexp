package internal

import (
	"fmt"
	"go/ast"
	"go/parser"
	"go/token"
	"io"
	"path/filepath"
	"slices"
	"sort"
	"strings"
)

// NoBench starts a line of the doc comment of a function (or of the package comment of a
// package) that needs no benchmark; the reason follows it. BenchPrefix starts the name of
// a benchmark function. InternalDir is the name of the directories with the code (go.md):
// only they are checked. BenchLink starts a line of the doc comment that names the
// benchmarks that use a function through a table (a kernel set): the check confirms that
// they are benchmarks of the package.
//
// Revisions:
//   - 2026-12-19 21:41: initial creation
const (
	NoBench     = "No benchmark:"
	BenchLink   = "Benchmark:"
	BenchPrefix = "Benchmark"
	InternalDir = "internal"
)

// Finding is a function that needs a benchmark and the problem with it.
//
// Revisions:
//   - 2026-12-19 21:41: initial creation
type Finding struct {
	fd      *ast.FuncDecl
	problem string
}

// Package is the parsed Go files of one directory: the files of the code, the test files,
// and whether the package comment has a NoBench line (then no function needs a benchmark).
//
// Revisions:
//   - 2026-12-19 21:41: initial creation
type Package struct {
	fset    *token.FileSet
	code    []*ast.File
	tests   []*ast.File
	noBench bool
}

// CheckBench writes each function of the files that needs a benchmark and has none to out,
// and tells whether it found any. It checks the packages in the directories named
// internal, one package for each directory of the files (see Package.Missing).
//
// Revisions:
//   - 2026-12-19 21:41: initial creation
func CheckBench(out io.Writer, files []string, o Options) (bool, error) {
	var (
		dirs  = map[string][]string{}
		found = false
	)

	for _, file := range files {
		dir := filepath.Dir(file)
		if slices.Contains(strings.Split(filepath.ToSlash(dir), "/"), InternalDir) {
			dirs[dir] = append(dirs[dir], file)
		}
	}

	names := make([]string, 0, len(dirs))
	for dir := range dirs {
		names = append(names, dir)
	}

	sort.Strings(names)

	for _, dir := range names {
		p, err := ParsePackage(dirs[dir], o)
		if err != nil {
			return false, err
		}

		for _, m := range p.Missing() {
			_, _ = fmt.Fprintf(out, "%s: %s %s\n", p.fset.Position(m.fd.Pos()),
				FuncName(m.fd), m.problem)

			found = true
		}
	}

	return found, nil
}

// ParsePackage parses the Go files of one directory. It leaves out the generated files
// unless the options ask for them, and the files of package main.
//
// Revisions:
//   - 2026-12-19 21:41: initial creation
func ParsePackage(files []string, o Options) (*Package, error) {
	p := &Package{fset: token.NewFileSet(), code: nil, tests: nil, noBench: false}

	for _, file := range files {
		f, err := parser.ParseFile(p.fset, file, nil, parser.ParseComments)
		if err != nil {
			return nil, fmt.Errorf("parse: %w", err)
		}

		switch {
		case f.Name.Name == "main", ast.IsGenerated(f) && !o.generated:
		case strings.HasSuffix(file, "_test.go"):
			p.tests = append(p.tests, f)
		default:
			p.code = append(p.code, f)
			p.noBench = p.noBench || OptedOut(f.Doc)
		}
	}

	return p, nil
}

// Missing gives the functions of the code that need a benchmark (NeedsBench) and that no
// benchmark uses (BenchNames), or whose BenchLink line names a function that is not a
// benchmark of the package; none when the package comment has a NoBench line.
//
// Revisions:
//   - 2026-12-19 21:41: initial creation
func (p *Package) Missing() []Finding {
	if p.noBench {
		return nil
	}

	var (
		used, benchmarks = p.BenchNames(), map[string]bool{}
		missing          []Finding
		list, _          = p.TestFuncs()
	)

	for _, fd := range list {
		benchmarks[fd.Name.Name] = true
	}

	for _, f := range p.code {
		for _, d := range f.Decls {
			if fd, ok := d.(*ast.FuncDecl); ok && NeedsBench(fd) {
				missing = append(missing, Problems(fd, used, benchmarks)...)
			}
		}
	}

	return missing
}

// Problems gives the problems of a function that needs a benchmark: no BenchLink line
// and a name that no benchmark uses, or a BenchLink line that names a function that is
// not a benchmark.
//
// Revisions:
//   - 2026-12-19 21:41: initial creation
func Problems(fd *ast.FuncDecl, used, benchmarks map[string]bool) []Finding {
	var (
		links    = BenchLinks(fd.Doc)
		problems []Finding
	)

	if len(links) == 0 && !used[fd.Name.Name] {
		problems = append(problems,
			Finding{fd: fd, problem: "has a loop and no benchmark calls it"})
	}

	for _, l := range links {
		if !benchmarks[l] {
			problems = append(problems,
				Finding{fd: fd, problem: "names " + l + ", not a benchmark"})
		}
	}

	return problems
}

// BenchLinks gives the names of the benchmarks on the BenchLink lines of a doc comment
// (the words that start with BenchPrefix).
//
// Revisions:
//   - 2026-12-19 21:41: initial creation
func BenchLinks(doc *ast.CommentGroup) []string {
	var links []string

	if doc == nil {
		return nil
	}

	for line := range strings.SplitSeq(doc.Text(), "\n") {
		rest, ok := strings.CutPrefix(line, BenchLink)
		if !ok {
			continue
		}

		for w := range strings.FieldsSeq(rest) {
			w = strings.TrimRight(w, ".,;)")
			if strings.HasPrefix(w, BenchPrefix) {
				links = append(links, w)
			}
		}
	}

	return links
}

// BenchNames gives the names that the benchmark functions of the test files use: the
// names of functions, methods and fields, and the names that the test functions they
// call use in turn. A function of the code is covered when a benchmark uses its name
// (the check knows no types: one method name covers the methods of all types).
//
// Revisions:
//   - 2026-12-19 21:41: initial creation
func (p *Package) BenchNames() map[string]bool {
	var (
		queue, helpers = p.TestFuncs()
		used           = map[string]bool{}
	)

	for len(queue) > 0 {
		fd := queue[0]
		queue = queue[1:]

		for _, name := range UsedNames(fd.Body) {
			if used[name] {
				continue
			}

			used[name] = true

			if h, ok := helpers[name]; ok {
				queue = append(queue, h)
			}
		}
	}

	return used
}

// TestFuncs gives the benchmark functions of the test files and the other test functions
// (not methods) by name.
//
// Revisions:
//   - 2026-12-19 21:41: initial creation
func (p *Package) TestFuncs() ([]*ast.FuncDecl, map[string]*ast.FuncDecl) {
	var (
		benchmarks []*ast.FuncDecl
		helpers    = map[string]*ast.FuncDecl{}
	)

	for _, f := range p.tests {
		for _, d := range f.Decls {
			fd, ok := d.(*ast.FuncDecl)

			switch {
			case !ok || fd.Body == nil:
			case strings.HasPrefix(fd.Name.Name, BenchPrefix):
				benchmarks = append(benchmarks, fd)
			case fd.Recv == nil:
				helpers[fd.Name.Name] = fd
			}
		}
	}

	return benchmarks, helpers
}

// UsedNames gives the identifiers in n: the names of the functions it calls, the methods
// it selects and the function values it passes.
//
// Revisions:
//   - 2026-12-19 21:41: initial creation
func UsedNames(n ast.Node) []string {
	var names []string

	ast.Inspect(n, func(n ast.Node) bool {
		if id, ok := n.(*ast.Ident); ok {
			names = append(names, id.Name)
		}

		return true
	})

	return names
}

// NeedsBench tells whether a function needs a benchmark: it is exported, has a loop (the
// work on data is in loops) and its doc comment has no line that starts with NoBench.
//
// Revisions:
//   - 2026-12-19 21:41: initial creation
func NeedsBench(fd *ast.FuncDecl) bool {
	return fd.Body != nil && fd.Name.IsExported() && HasLoop(fd.Body) && !OptedOut(fd.Doc)
}

// HasLoop tells whether n has a for statement, also in a function literal.
//
// Revisions:
//   - 2026-12-19 21:41: initial creation
func HasLoop(n ast.Node) bool {
	found := false

	ast.Inspect(n, func(n ast.Node) bool {
		switch n.(type) {
		case *ast.ForStmt, *ast.RangeStmt:
			found = true
		}

		return !found
	})

	return found
}

// OptedOut tells whether a line of the doc comment starts with NoBench.
//
// Revisions:
//   - 2026-12-19 21:41: initial creation
func OptedOut(doc *ast.CommentGroup) bool {
	if doc == nil {
		return false
	}

	for line := range strings.SplitSeq(doc.Text(), "\n") {
		if strings.HasPrefix(line, NoBench) {
			return true
		}
	}

	return false
}

// FuncName gives the name of a function, with the type of the receiver for a method.
//
// Revisions:
//   - 2026-12-19 21:41: initial creation
func FuncName(fd *ast.FuncDecl) string {
	if fd.Recv == nil || len(fd.Recv.List) == 0 {
		return fd.Name.Name
	}

	t := fd.Recv.List[0].Type
	if s, ok := t.(*ast.StarExpr); ok {
		t = s.X
	}

	if ix, ok := t.(*ast.IndexExpr); ok {
		t = ix.X
	}

	if id, ok := t.(*ast.Ident); ok {
		return id.Name + "." + fd.Name.Name
	}

	return fd.Name.Name
}
