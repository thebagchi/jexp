// Package internal is the code of the command benchcheck. It runs the benchmarks of each
// package (go test -bench), keeps the results and a CPU and a memory profile of each
// package, and compares the results with the baseline of the machine: a benchmark that is
// slower, or that makes more heap objects, by more than the threshold is an error.
//
// No benchmark: a tool of the developers, not a part of the models.
package internal

import (
	"bytes"
	"context"
	"fmt"
	"io"
	"io/fs"
	"os"
	"os/exec"
	"path/filepath"
	"slices"
	"strconv"
	"strings"
)

// The exit codes: ExitOK when no benchmark is worse than the baseline, ExitWorse when
// one is, ExitError when a benchmark or a file fails.
//
// Revisions:
//   - 2026-12-20 19:00: initial creation
const (
	ExitOK    = 0
	ExitWorse = 1
	ExitError = 2
)

// The defaults: 10 runs of each benchmark (benchstat needs 10 for a p-value below 0.05
// with a change of a few percent), a change of 5 % and p < 0.05.
//
// Revisions:
//   - 2026-12-20 19:00: initial creation
const (
	DefaultCount     = 10
	DefaultThreshold = 5
	DefaultAlpha     = 0.05
	Percent          = 100
)

// BaselineDir is the directory of the baselines, one directory for each machine; DirMode
// and FileMode are the modes of the directories and the files that benchcheck writes.
//
// Revisions:
//   - 2026-12-20 19:00: initial creation
const (
	BaselineDir = "baseline"
	DirMode     = 0o755
	FileMode    = 0o644
)

// Options is what the command line asks. Root is the directory nanogpt_go; Packages the
// package directories relative to it (all with benchmarks when empty); Out the directory
// of the results and the profiles; Threshold a percentage.
//
// Revisions:
//   - 2026-12-20 19:00: initial creation
type Options struct {
	Root      string
	Machine   string
	Bench     string
	BenchTime string
	Count     int
	Short     bool
	Update    bool
	Out       string
	Threshold float64
	Alpha     float64
	Packages  []string
}

// DefaultOptions gives the options of a run without flags: all benchmarks of all packages
// in the current directory, the baseline of this machine, -short on a machine with less
// than 12 GiB.
//
// Revisions:
//   - 2026-12-20 19:00: initial creation
func DefaultOptions() Options {
	return Options{
		Root:      ".",
		Machine:   MachineName(),
		Bench:     ".",
		BenchTime: "1s",
		Count:     DefaultCount,
		Short:     IsSmall(),
		Update:    false,
		Out:       filepath.Join(os.TempDir(), "benchcheck"),
		Threshold: DefaultThreshold,
		Alpha:     DefaultAlpha,
		Packages:  nil,
	}
}

// Run runs the benchmarks of each package of o and compares them with the baseline (or
// writes the baseline with o.Update). It writes what it does and each change to out and
// gives the exit code.
//
// Revisions:
//   - 2026-12-20 19:00: initial creation
func Run(out io.Writer, o Options) int {
	pkgs, err := Packages(o)
	if err == nil {
		o.Out, err = filepath.Abs(o.Out)
	}

	if err == nil {
		err = os.MkdirAll(o.Out, DirMode)
	}

	if err != nil {
		_, _ = fmt.Fprintf(out, "benchcheck: %v\n", err)

		return ExitError
	}

	code := ExitOK

	for _, pkg := range pkgs {
		worse, err := CheckPackage(out, pkg, o)
		if err != nil {
			_, _ = fmt.Fprintf(out, "%s: %v\n", pkg, err)

			return ExitError
		}

		if worse > 0 {
			code = ExitWorse
		}
	}

	return code
}

// Packages gives the package directories of o (PackageDir), or else each directory under
// o.Root (not tools/) with a benchmark.
//
// Revisions:
//   - 2026-12-20 19:00: initial creation
func Packages(o Options) ([]string, error) {
	if len(o.Packages) == 0 {
		return FindPackages(o.Root)
	}

	pkgs := make([]string, len(o.Packages))

	for i, p := range o.Packages {
		pkgs[i] = PackageDir(o.Root, p)
	}

	return pkgs, nil
}

// FindPackages gives each directory under root (not tools/) with a benchmark.
//
// Revisions:
//   - 2026-12-20 19:00: initial creation
func FindPackages(root string) ([]string, error) {
	var pkgs []string

	err := filepath.WalkDir(root, func(path string, d fs.DirEntry, err error) error {
		if err != nil {
			return err
		}

		rel, err := filepath.Rel(root, path)
		if err != nil {
			return fmt.Errorf("package of %s: %w", path, err)
		}

		if d.IsDir() && rel != "." && SkipDir(rel) {
			return filepath.SkipDir
		}

		if !d.IsDir() && HasBenchmark(path) {
			pkgs = append(pkgs, filepath.Dir(rel))
		}

		return nil
	})
	if err != nil {
		return nil, fmt.Errorf("find the packages: %w", err)
	}

	// WalkDir gives the files of a directory one after the other.
	return slices.Compact(pkgs), nil
}

// PackageDir gives pkg/internal when that directory exists under root (the facade has no
// benchmarks: "gpt" is gpt/internal), or else pkg.
//
// Revisions:
//   - 2026-12-20 19:00: initial creation
func PackageDir(root, pkg string) string {
	dir := filepath.Join(filepath.Clean(pkg), "internal")

	if fi, err := os.Stat(filepath.Join(root, dir)); err == nil && fi.IsDir() {
		return dir
	}

	return pkg
}

// SkipDir tells whether the directory rel (relative to the root) has no package of the
// models: tools, the baselines, the data and the hidden directories.
//
// Revisions:
//   - 2026-12-20 19:00: initial creation
func SkipDir(rel string) bool {
	base := filepath.Base(rel)

	return rel == "tools" || rel == BaselineDir || base == "testdata" || base == "vocab" ||
		strings.HasPrefix(base, ".") || strings.HasPrefix(base, "out-")
}

// HasBenchmark tells whether path is a test file with a benchmark function.
//
// Revisions:
//   - 2026-12-20 19:00: initial creation
func HasBenchmark(path string) bool {
	if !strings.HasSuffix(path, "_test.go") {
		return false
	}

	data, err := os.ReadFile(path)
	if err != nil {
		return false
	}

	return bytes.Contains(data, []byte("\nfunc Benchmark"))
}

// FileName gives the name of the files of the package directory pkg: the path with "-"
// in place of "/" and without "/internal", for example "simd-algo" for simd/algo/internal.
//
// Revisions:
//   - 2026-12-20 19:00: initial creation
func FileName(pkg string) string {
	pkg = strings.TrimSuffix(filepath.ToSlash(filepath.Clean(pkg)), "/internal")

	return strings.ReplaceAll(pkg, "/", "-")
}

// CheckPackage runs the benchmarks of pkg and compares them with its baseline, or writes
// the baseline with o.Update. It gives the number of values that are worse.
//
// Revisions:
//   - 2026-12-20 19:00: initial creation
func CheckPackage(out io.Writer, pkg string, o Options) (int, error) {
	var (
		name = FileName(pkg)
		base = filepath.Join(o.Root, BaselineDir, o.Machine, name+".txt")
		cur  = filepath.Join(o.Out, name+".txt")
	)

	_, _ = fmt.Fprintf(out, "%s: go test -bench (results in %s)\n", pkg, cur)

	data, err := RunBench(pkg, cur, o)
	if err != nil {
		return 0, err
	}

	if o.Update {
		return 0, UpdateBaseline(out, base, data)
	}

	if _, err := os.Stat(base); err != nil {
		return 0, fmt.Errorf("no baseline: run with -update first: %w", err)
	}

	return Report(out, base, cur, o)
}

// Report compares the results in the file cur with the baseline in the file base
// (benchstat), writes each change and each value that only one of them has, and gives the
// number of values that are worse. After a run with -bench it leaves out the benchmarks
// that only the baseline has.
//
// Revisions:
//   - 2026-12-20 19:00: initial creation
func Report(out io.Writer, base, cur string, o Options) (int, error) {
	abs, err := filepath.Abs(base)
	if err != nil {
		return 0, fmt.Errorf("baseline: %w", err)
	}

	data, err := Benchstat(o.Root, abs, cur, o.Alpha)
	if err != nil {
		return 0, err
	}

	changes, err := ParseTables(data, o.Threshold/Percent)
	if err != nil {
		return 0, err
	}

	if o.Bench != "." {
		changes = slices.DeleteFunc(changes, func(c Change) bool {
			return c.Kind == Gone
		})
	}

	counts := WriteChanges(out, changes)

	_, _ = fmt.Fprintf(out, "  %d worse, %d better, %d the same, %d new, %d gone\n",
		counts[Slower], counts[Faster], counts[Same], counts[Added], counts[Gone])

	return counts[Slower], nil
}

// RunBench runs go test -bench for pkg with the options of o, writes its output to the
// file cur and gives it. It turns off the time limit of go test (10 minutes): 10 runs of
// the tokenizer benchmarks need more. It keeps the test binary and the CPU and memory
// profiles next to cur (name.test, name.cpu, name.mem) for go tool pprof.
//
// Revisions:
//   - 2026-12-20 19:00: initial creation
func RunBench(pkg, cur string, o Options) ([]byte, error) {
	var (
		name = strings.TrimSuffix(filepath.Base(cur), ".txt")
		args = []string{
			"test", "-run=^$", "-bench=" + o.Bench, "-benchmem",
			"-timeout=0",
			"-count=" + strconv.Itoa(o.Count), "-benchtime=" + o.BenchTime,
			"-o=" + filepath.Join(o.Out, name+".test"), "-outputdir=" + o.Out,
			"-cpuprofile=" + name + ".cpu", "-memprofile=" + name + ".mem",
		}
	)

	if o.Short {
		args = append(args, "-short")
	}

	var (
		buf bytes.Buffer
		//nolint:gosec // the arguments come from the command line of the developer
		cmd = exec.CommandContext(context.Background(), "go",
			append(args, "./"+filepath.ToSlash(pkg))...)
	)

	cmd.Dir, cmd.Stdout, cmd.Stderr = o.Root, &buf, os.Stderr

	err := cmd.Run()
	if err := os.WriteFile(cur, buf.Bytes(), FileMode); err != nil {
		return nil, fmt.Errorf("write the results: %w", err)
	}

	if err != nil {
		return nil, fmt.Errorf("go test: %w", err)
	}

	return buf.Bytes(), nil
}

// UpdateBaseline writes the results data to the baseline at path. When the baseline has
// benchmarks that data does not have (a run with -bench), it keeps them: MergeResults.
//
// Revisions:
//   - 2026-12-20 19:00: initial creation
func UpdateBaseline(out io.Writer, path string, data []byte) error {
	old, err := os.ReadFile(path)
	if err == nil {
		data = MergeResults(old, data)
	}

	if err = os.MkdirAll(filepath.Dir(path), DirMode); err == nil {
		//nolint:gosec // the path of the baseline, from the command line of the developer
		err = os.WriteFile(path, data, FileMode)
	}

	if err != nil {
		return fmt.Errorf("write the baseline: %w", err)
	}

	_, _ = fmt.Fprintf(out, "  wrote %s\n", path)

	return nil
}

// MergeResults gives the lines of old without the benchmark lines whose names data has,
// then the benchmark lines of data: data replaces the benchmarks it has, and the others
// of old stay.
//
// Revisions:
//   - 2026-12-20 19:00: initial creation
func MergeResults(old, data []byte) []byte {
	var (
		names = make(map[string]bool)
		lines [][]byte
		buf   bytes.Buffer
	)

	for line := range bytes.Lines(data) {
		if name, ok := BenchName(line); ok {
			names[name] = true

			lines = append(lines, line)
		}
	}

	if len(names) == 0 {
		return old
	}

	for line := range bytes.Lines(old) {
		if name, ok := BenchName(line); !ok || !names[name] {
			WriteLine(&buf, line)
		}
	}

	for _, line := range lines {
		WriteLine(&buf, line)
	}

	return buf.Bytes()
}

// WriteLine writes line to buf with one line end.
//
// Revisions:
//   - 2026-12-20 19:00: initial creation
func WriteLine(buf *bytes.Buffer, line []byte) {
	buf.Write(bytes.TrimRight(line, "\r\n"))
	buf.WriteByte('\n')
}

// BenchName gives the name of the benchmark of a result line ("BenchmarkX/y-8 ...") and
// true, or false for another line.
//
// Revisions:
//   - 2026-12-20 19:00: initial creation
func BenchName(line []byte) (string, bool) {
	if !bytes.HasPrefix(line, []byte("Benchmark")) {
		return "", false
	}

	name, _, _ := bytes.Cut(line, []byte("\t"))

	return string(bytes.TrimSpace(name)), true
}
