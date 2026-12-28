package internal

import (
	"bytes"
	"os"
	"path/filepath"
	"strings"
	"testing"
)

// BenchCode has functions with a loop: Sum (a benchmark calls it), Scale (a test helper
// of a benchmark calls it), T.Count (no benchmark), Skip (a NoBench line), Linked (a
// BenchLink line), Wrong (a BenchLink line with no such benchmark) and Get (no loop).
//
// Revisions:
//   - 2026-12-19 21:41: initial creation
const (
	BenchCode = `package p

type T []int

func Sum(x []int) int {
	s := 0
	for _, v := range x {
		s += v
	}

	return s
}

func Scale(x []int) {
	for i := range x {
		x[i] *= 2
	}
}

func (t T) Count() int {
	n := 0
	for range t {
		n++
	}

	return n
}

// Skip reads the flags.
//
// No benchmark: no work on data.
func Skip(args []string) {
	for range args {
	}
}

// Linked is in a table.
//
// Benchmark: BenchmarkSum.
func Linked(x []int) {
	for range x {
	}
}

// Wrong is in a table.
//
// Benchmark: BenchmarkNone.
func Wrong(x []int) {
	for range x {
	}
}

func Get(x []int) int {
	return x[0]
}
`
)

// BenchTest is the test file of BenchCode: a benchmark that calls Sum and a helper that
// calls Scale.
//
// Revisions:
//   - 2026-12-19 21:41: initial creation
const (
	BenchTest = `package p

import "testing"

func Double(x []int) {
	Scale(x)
}

func BenchmarkSum(b *testing.B) {
	x := []int{1, 2, 3}
	for b.Loop() {
		Double(x)
		_ = Sum(x)
	}
}
`
)

// DirMode is the mode of the directories of the tests.
//
// Revisions:
//   - 2026-12-19 21:41: initial creation
const (
	DirMode = 0o755
)

// WriteFiles writes the files (name, then text) to dir.
//
// Revisions:
//   - 2026-12-19 21:41: initial creation
func WriteFiles(t *testing.T, dir string, files ...string) []string {
	t.Helper()

	if err := os.MkdirAll(dir, DirMode); err != nil {
		t.Fatal(err)
	}

	var paths []string

	for i := 0; i+1 < len(files); i += 2 {
		path := filepath.Join(dir, files[i])
		if err := os.WriteFile(path, []byte(files[i+1]), FileMode); err != nil {
			t.Fatal(err)
		}

		paths = append(paths, path)
	}

	return paths
}

// TestCheckBench checks that only T.Count and Wrong are shown, that a NoBench line in the package
// comment and a directory not named internal leave the check out, and Options.WithBench.
//
// Revisions:
//   - 2026-12-19 21:41: initial creation
func TestCheckBench(t *testing.T) {
	t.Parallel()

	var (
		root  = t.TempDir()
		files = WriteFiles(t, filepath.Join(root, "internal"),
			"p.go", BenchCode, "p_test.go", BenchTest)
		out bytes.Buffer
	)

	found, err := CheckBench(&out, files, NewOptions())
	if err != nil || !found {
		t.Fatalf("check: found %v, %v", found, err)
	}

	if got := strings.Split(strings.TrimSpace(out.String()), "\n"); len(got) != 2 ||
		!strings.HasSuffix(got[0], "T.Count has a loop and no benchmark calls it") ||
		!strings.HasSuffix(got[1], "Wrong names BenchmarkNone, not a benchmark") {
		t.Errorf("output %q, want T.Count and Wrong", got)
	}

	if code := Run(&out, &out, []string{root}, NewOptions().WithBench(false)); code != ExitOK {
		t.Errorf("without the benchmark check: exit code %d", code)
	}

	var (
		skipped = WriteFiles(t, filepath.Join(root, "skip", "internal"),
			"p.go", "// Package p.\n//\n// "+NoBench+" a test.\n"+BenchCode)
		other = WriteFiles(t, filepath.Join(root, "other"), "p.go", BenchCode)
	)

	for _, files := range [][]string{skipped, other} {
		if found, err := CheckBench(&out, files, NewOptions()); err != nil || found {
			t.Errorf("%s: found %v, %v", files[0], found, err)
		}
	}
}
