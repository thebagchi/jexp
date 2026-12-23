package x86

import (
	"context"
	"fmt"
	"go/format"
	"io"
	"path/filepath"
	"regexp"
	"sort"
	"strconv"
	"strings"

	"github.com/thebagchi/jexp/nn/nanogpt_go/simd/gen/internal/core"
)

// EquivView is the data of the templates of the Go equivalents of one feature.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
type EquivView struct {
	version string
	math    bool
	funcs   []GoFunc
}

// Version gives the version of the Intel data.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func (v EquivView) Version() string {
	return v.version
}

// Math tells whether the functions use package math.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func (v EquivView) Math() bool {
	return v.math
}

// Funcs gives the functions.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func (v EquivView) Funcs() []GoFunc {
	return v.funcs
}

// EquivSet is the Go equivalents being written: the functions of each feature file, and
// why each intrinsic that has none has none.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
type EquivSet struct {
	files   map[string][]GoFunc
	skipped map[string]string
	total   int
}

// Translate translates every intrinsic that the runtime can express.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func Translate(rt *Runtime, all []*Intrinsic) *EquivSet {
	var (
		set = &EquivSet{
			files:   map[string][]GoFunc{},
			skipped: map[string]string{},
			total:   0,
		}
		seen = map[string]bool{}
	)

	for _, in := range all {
		name := GoFuncName(in)
		if seen[name] {
			continue
		}

		seen[name] = true
		set.total++

		f, err := GoFuncOf(rt, in)
		if err != nil {
			set.skipped[name] = err.Error()

			continue
		}

		file := strings.TrimSuffix(FileOf(FeatureOf(in)), ".h") + ".go"
		set.files[file] = append(set.files[file], f)
	}

	return set
}

// Count gives the number of functions.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func (s *EquivSet) Count() int {
	n := 0
	for _, fs := range s.files {
		n += len(fs)
	}

	return n
}

// Drop removes the functions with the names, for the reason.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func (s *EquivSet) Drop(names map[string]string) {
	for file, fs := range s.files {
		var keep []GoFunc

		for _, f := range fs {
			if why, ok := names[f.name]; ok {
				s.skipped[f.name] = why
			} else {
				keep = append(keep, f)
			}
		}

		s.files[file] = keep
	}
}

// Files gives the names of the feature files, sorted.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func (s *EquivSet) Files() []string {
	out := make([]string, 0, len(s.files))
	for f := range s.files {
		out = append(out, f)
	}

	sort.Strings(out)

	return out
}

// WriteGo writes the Go equivalents of the intrinsics into dir/internal, and the facade
// into dir. It builds the package and drops each function that Go does not accept, until
// the package builds.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
//   - 2026-12-19 10:31: quantized matrices, Q1_0, SWAR decoders, var blocks
func (g *Gen) WriteGo(ctx context.Context) error {
	var (
		dir   = filepath.Join(g.o.Out(), "intel")
		inner = filepath.Join(dir, "internal")
	)

	all, err := LoadIntel(g.o.Intel())
	if err != nil {
		return err
	}

	rt, err := LoadRuntime(filepath.Join(g.o.Out(), "internal"))
	if err != nil {
		return err
	}

	var (
		set     = Translate(rt, all)
		version = IntelVersion(g.o.Intel())
	)

	for round := 0; ; round++ {
		if err := set.Write(inner, version); err != nil {
			return err
		}

		bad, err := BuildErrors(ctx, inner)
		if err != nil {
			return err
		}

		if len(bad) == 0 {
			break
		}

		if round == MaxBuildRounds {
			return fmt.Errorf(
				"%w: the Go equivalents do not build: %v",
				core.ErrPseudo,
				bad,
			)
		}

		set.Drop(bad)
	}

	if err := set.WriteFacade(dir, version); err != nil {
		return err
	}

	set.Report(g.log, filepath.Join(g.o.Work(), "goequiv", "skipped.txt"))

	if g.o.HwTest() {
		return g.HwTest(ctx, set)
	}

	return nil
}

// MaxBuildRounds is the most builds that drop functions before the generator gives up.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
const (
	MaxBuildRounds = 10
)

// Write writes the feature files of the Go equivalents into dir, and removes the
// feature files that are left from an earlier run.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func (s *EquivSet) Write(dir, version string) error {
	old, err := core.Glob(filepath.Join(dir, "*.go"))
	if err != nil {
		return err
	}

	for _, path := range old {
		if IsEquivFile(path) {
			if err := core.RemoveGlob(path); err != nil {
				return err
			}
		}
	}

	for _, file := range s.Files() {
		funcs := s.files[file]
		if len(funcs) == 0 {
			continue
		}

		view := EquivView{version: version, math: false, funcs: funcs}

		for _, f := range funcs {
			view.math = view.math || strings.Contains(f.code, "math.")
		}

		path := filepath.Join(dir, file)
		if err := WriteGoFile("equiv.go.tmpl", view, path); err != nil {
			return err
		}
	}

	return nil
}

// IsEquivFile tells whether a file holds Go equivalents: it starts with their header.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func IsEquivFile(path string) bool {
	data, err := core.ReadFile(path)

	return err == nil && strings.HasPrefix(string(data), EquivHeader)
}

// EquivHeader is the first line of the generated Go files.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
const (
	EquivHeader = "// Code generated by simd/gen from the Intel Intrinsics Guide"
)

// WriteGoFile renders a template of Go code, formats it and writes it to path.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func WriteGoFile(tmpl string, view any, path string) error {
	text, err := Render(tmpl, view)
	if err != nil {
		return err
	}

	code, err := format.Source([]byte(text))
	if err != nil {
		_ = core.WriteFile(path+".bad", []byte(text))

		return fmt.Errorf("format %s: %w", path, err)
	}

	return core.WriteFile(path, code)
}

// BuildErrors builds the package in dir and gives the functions that have errors, with
// the first error of each. An error outside the generated functions fails.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func BuildErrors(ctx context.Context, dir string) (map[string]string, error) {
	pkg := dir
	if !filepath.IsAbs(pkg) {
		pkg = "./" + filepath.ToSlash(pkg)
	}

	bad := map[string]string{}

	out, err := core.RunTool(ctx, core.GoCommand, "build", "-gcflags=-e", pkg)
	if err == nil {
		return bad, nil
	}

	var (
		lines = map[string][]string{}
		re    = regexp.MustCompile(`^(\S+\.go):(\d+):\d+: (.*)$`)
	)

	for line := range strings.SplitSeq(out, "\n") {
		fn, msg, err := BuildError(re, dir, line, lines)
		if err != nil {
			return nil, err
		}

		if _, ok := bad[fn]; fn != "" && !ok {
			bad[fn] = msg
		}
	}

	if len(bad) == 0 {
		return nil, fmt.Errorf("%w: build: %s", core.ErrPseudo, out)
	}

	return bad, nil
}

// BuildError gives the generated function in dir of a line of the output of go build
// (that re matches) and its error; no function for another line. It reads the source
// lines of a file into lines once.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func BuildError(re *regexp.Regexp, dir, line string, lines map[string][]string) (
	string, string, error,
) {
	m := re.FindStringSubmatch(strings.TrimSpace(line))
	if m == nil {
		return "", "", nil
	}

	path := m[1]
	if !filepath.IsAbs(path) {
		path = filepath.Join(dir, filepath.Base(path))
	}

	if _, ok := lines[path]; !ok {
		data, err := core.ReadFile(path)
		if err != nil {
			return "", "", err
		}

		lines[path] = strings.Split(string(data), "\n")
	}

	n, _ := strconv.Atoi(m[2])

	fn := FuncAt(lines[path], n)
	if fn == "" || !IsEquivFile(path) {
		return "", "", fmt.Errorf("%w: build: %s", core.ErrPseudo, line)
	}

	return fn, "go build: " + m[3], nil
}

// FuncAt gives the function of the source lines that holds line n (from 1).
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func FuncAt(lines []string, n int) string {
	for i := min(n, len(lines)) - 1; i >= 0; i-- {
		if rest, ok := strings.CutPrefix(lines[i], "func "); ok {
			name, _, _ := strings.Cut(rest, "(")

			return name
		}
	}

	return ""
}

// WriteFacade writes the facade of package intel: the type aliases and a delegation for
// each Go equivalent.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func (s *EquivSet) WriteFacade(dir, version string) error {
	old, err := core.Glob(filepath.Join(dir, "*.go"))
	if err != nil {
		return err
	}

	for _, path := range old {
		if IsEquivFile(path) {
			if err := core.RemoveGlob(path); err != nil {
				return err
			}
		}
	}

	view := EquivView{version: version, math: false, funcs: nil}
	if err := WriteGoFile("types.go.tmpl", view, filepath.Join(dir, "types.go")); err != nil {
		return err
	}

	for _, file := range s.Files() {
		if len(s.files[file]) == 0 {
			continue
		}

		view.funcs = s.files[file]

		path := filepath.Join(dir, file)
		if err := WriteGoFile("facade.go.tmpl", view, path); err != nil {
			return err
		}
	}

	return nil
}

// Report writes how many intrinsics have Go equivalents, the most common reasons why the
// others have none, and every reason into path.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func (s *EquivSet) Report(log io.Writer, path string) {
	_, _ = fmt.Fprintf(log, "go equivalents: %d of %d intrinsics\n", s.Count(), s.total)

	var (
		names  = make([]string, 0, len(s.skipped))
		counts = map[string]int{}
		text   strings.Builder
	)

	for name, why := range s.skipped {
		names = append(names, name)
		counts[why]++
	}

	sort.Strings(names)

	for _, name := range names {
		_, _ = fmt.Fprintf(&text, "%s: %s\n", name, s.skipped[name])
	}

	if err := core.MakeDir(filepath.Dir(path)); err == nil {
		_ = core.WriteFile(path, []byte(text.String()))
	}

	whys := make([]string, 0, len(counts))
	for why := range counts {
		whys = append(whys, why)
	}

	sort.Slice(whys, func(i, j int) bool {
		if counts[whys[i]] != counts[whys[j]] {
			return counts[whys[i]] > counts[whys[j]]
		}

		return whys[i] < whys[j]
	})

	for i, why := range whys {
		if i == EquivReportLines {
			break
		}

		_, _ = fmt.Fprintf(log, "  %5d %s\n", counts[why], why)
	}

	_, _ = fmt.Fprintf(log, "  all reasons: %s\n", path)
}

// EquivReportLines is the number of reasons that the report shows.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
const (
	EquivReportLines = 40
)
