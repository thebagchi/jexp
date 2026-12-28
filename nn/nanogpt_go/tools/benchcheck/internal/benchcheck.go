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
	"errors"
	"flag"
	"fmt"
	"io"
	"io/fs"
	"os"
	"os/exec"
	"path/filepath"
	"slices"
	"strconv"
	"strings"

	"github.com/thebagchi/jexp/nn/nanogpt_go/internal/fileio"
	"github.com/thebagchi/jexp/nn/nanogpt_go/internal/safe"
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
	root      string
	machine   string
	bench     string
	benchTime string
	count     int
	short     bool
	update    bool
	out       string
	threshold float64
	alpha     float64
	packages  []string
}

// NewOptions gives the options of a run without flags: all benchmarks of all packages
// in the current directory, the baseline of this machine, -short on a machine with less
// than 12 GiB.
//
// Revisions:
//   - 2026-12-20 19:00: initial creation
//   - 2026-12-28 08:00: lowercase fields, NewOptions, the flags in ParseOptions
func NewOptions() Options {
	return Options{
		root:      ".",
		machine:   MachineName(),
		bench:     ".",
		benchTime: "1s",
		count:     DefaultCount,
		short:     IsSmall(),
		update:    false,
		out:       filepath.Join(os.TempDir(), "benchcheck"),
		threshold: DefaultThreshold,
		alpha:     DefaultAlpha,
		packages:  nil,
	}
}

// ParseOptions gives the options of the flags in args, with the defaults of NewOptions.
// fs writes the usage to errOut for -h and for a wrong flag.
//
//	opt, err := ParseOptions(os.Stderr, os.Args[1:])
//
// Revisions:
//   - 2026-12-28 08:00: initial creation (from main)
func ParseOptions(errOut io.Writer, args []string) (Options, error) {
	var (
		def = NewOptions()
		fs  = flag.NewFlagSet("benchcheck", flag.ContinueOnError)
	)

	fs.SetOutput(errOut)

	// The flags, with the defaults of NewOptions.
	var (
		machine   = fs.String("machine", def.machine, "the directory in baseline/")
		bench     = fs.String("bench", def.bench, "run only the benchmarks that match")
		benchTime = fs.String("benchtime", def.benchTime, "the -benchtime of go test")
		count     = fs.Int("count", def.count, "the number of runs of each benchmark")
		short     = fs.Bool("short", def.short, "leave out GPT-2 124M (5.3 GB)")
		update    = fs.Bool("update", def.update, "write the results to the baseline")
		out       = fs.String("out", def.out, "directory of the results and profiles")
		threshold = fs.Float64("threshold", def.threshold, "the change in % that fails")
		alpha     = fs.Float64("alpha", def.alpha, "a change is real below this p-value")
	)

	if err := fs.Parse(args); err != nil {
		return def, fmt.Errorf("benchcheck: %w", err)
	}

	return Options{
		root:      def.root,
		machine:   *machine,
		bench:     *bench,
		benchTime: *benchTime,
		count:     *count,
		short:     *short,
		update:    *update,
		out:       *out,
		threshold: *threshold,
		alpha:     *alpha,
		packages:  fs.Args(),
	}, nil
}

// Main parses the flags in args and runs the command. It gives the exit code of Run,
// ExitOK for -h and ExitError for a wrong flag.
//
//	os.Exit(Main(os.Stdout, os.Stderr, os.Args[1:]))
//
// Revisions:
//   - 2026-12-28 08:00: initial creation (from main)
//   - 2026-12-28 11:00: a panic gives ExitPanic (safe.Main)
func Main(out, errOut io.Writer, args []string) int {
	return safe.Main(errOut, func() int {
		opt, err := ParseOptions(errOut, args)

		switch {
		case errors.Is(err, flag.ErrHelp):
			return ExitOK
		case err != nil:
			return ExitError
		}

		return Run(out, opt)
	})
}

// Run runs the benchmarks of each package of o and compares them with the baseline (or
// writes the baseline with o.update). It writes what it does and each change to out and
// gives the exit code.
//
// Revisions:
//   - 2026-12-20 19:00: initial creation
func Run(out io.Writer, o Options) int {
	pkgs, err := Packages(o)
	if err == nil {
		o.out, err = filepath.Abs(o.out)
	}

	if err == nil {
		err = os.MkdirAll(o.out, DirMode)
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
// o.root (not tools/) with a benchmark.
//
// Revisions:
//   - 2026-12-20 19:00: initial creation
func Packages(o Options) ([]string, error) {
	if len(o.packages) == 0 {
		return FindPackages(o.root)
	}

	pkgs := make([]string, len(o.packages))

	for i, p := range o.packages {
		pkgs[i] = PackageDir(o.root, p)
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
// the baseline with o.update. It gives the number of values that are worse.
//
// Revisions:
//   - 2026-12-20 19:00: initial creation
func CheckPackage(out io.Writer, pkg string, o Options) (int, error) {
	var (
		name = FileName(pkg)
		base = filepath.Join(o.root, BaselineDir, o.machine, name+".txt")
		cur  = filepath.Join(o.out, name+".txt")
	)

	_, _ = fmt.Fprintf(out, "%s: go test -bench (results in %s)\n", pkg, cur)

	data, err := RunBench(pkg, cur, o)
	if err != nil {
		return 0, err
	}

	if o.update {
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

	data, err := Benchstat(o.root, abs, cur, o.alpha)
	if err != nil {
		return 0, err
	}

	changes, err := ParseTables(data, o.threshold/Percent)
	if err != nil {
		return 0, err
	}

	if o.bench != "." {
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
//   - 2026-12-28 08:00: the file through a temporary file (fileio)
func RunBench(pkg, cur string, o Options) ([]byte, error) {
	var (
		name = strings.TrimSuffix(filepath.Base(cur), ".txt")
		args = []string{
			"test", "-run=^$", "-bench=" + o.bench, "-benchmem",
			"-timeout=0",
			"-count=" + strconv.Itoa(o.count), "-benchtime=" + o.benchTime,
			"-o=" + filepath.Join(o.out, name+".test"), "-outputdir=" + o.out,
			"-cpuprofile=" + name + ".cpu", "-memprofile=" + name + ".mem",
		}
	)

	if o.short {
		args = append(args, "-short")
	}

	var (
		buf bytes.Buffer
		//nolint:gosec // the arguments come from the command line of the developer
		cmd = exec.CommandContext(context.Background(), "go",
			append(args, "./"+filepath.ToSlash(pkg))...)
	)

	cmd.Dir, cmd.Stdout, cmd.Stderr = o.root, &buf, os.Stderr

	err := cmd.Run()
	if err := fileio.WriteBytes(cur, FileMode, buf.Bytes()); err != nil {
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
//   - 2026-12-28 08:00: the file through a temporary file (fileio)
func UpdateBaseline(out io.Writer, path string, data []byte) error {
	old, err := os.ReadFile(path)
	if err == nil {
		data = MergeResults(old, data)
	}

	if err = os.MkdirAll(filepath.Dir(path), DirMode); err == nil {
		err = fileio.WriteBytes(path, FileMode, data)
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
