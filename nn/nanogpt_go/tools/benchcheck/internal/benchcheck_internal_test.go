package internal

import (
	"bytes"
	"math"
	"os"
	"path/filepath"
	"slices"
	"strconv"
	"strings"
	"testing"
)

// Header is the start of the output of go test -bench; Root the directory nanogpt_go,
// seen from this package.
//
// Revisions:
//   - 2026-12-20 19:00: initial creation
const (
	Header = "goos: linux\ngoarch: amd64\npkg: example\ncpu: test\n"
	Root   = "../../.."
)

// Table is the output of benchstat -format csv for two runs: B-8 is 25 % faster, C-8 only
// in the new run, D-8 only in the baseline, and A/x-8 makes 1 heap object more.
//
// Revisions:
//   - 2026-12-20 19:00: initial creation
const (
	Table = `goos: linux
,old.txt,,new.txt,,,
,sec/op,CI,sec/op,CI,vs base,P
A/x-8,1.0045e-06,0%,1.02e-06,0%,~,p=0.300 n=10
B-8,2.009e-06,0%,1.50675e-06,0%,-25.00%,p=0.000 n=10
C-8,,,5e-09,∞
D-8,4e-09,∞
geomean,1.42e-06,,2.02e-07,,-9.17%,

,old.txt,,new.txt,,,
,B/s,CI,B/s,CI,vs base,P
A/x-8,1.25e+07,0%,1.0e+07,0%,-20.00%,p=0.000 n=10

,old.txt,,new.txt,,,
,allocs/op,CI,allocs/op,CI,vs base,P
A/x-8,0,0%,1,0%,?,p=0.000 n=10
B-8,3,0%,3,0%,~,p=1.000 n=10
geomean,,,1,,?,
`
)

// BenchLines gives the output of go test -bench with ten runs of BenchmarkA-8 and of
// BenchmarkB-8: about a and b ns/op (0.1 % more in each run) and allocs allocs/op.
//
// Revisions:
//   - 2026-12-20 19:00: initial creation
func BenchLines(a, b float64, allocs int) string {
	var (
		sb  strings.Builder
		obj = strconv.Itoa(allocs)
	)

	sb.WriteString(Header)

	for i := range DefaultCount {
		f := 1 + float64(i)/1000

		for _, v := range []struct {
			name string
			ns   float64
		}{{"BenchmarkA-8", a * f}, {"BenchmarkB-8", b * f}} {
			sb.WriteString(v.name + "\t100\t" + strconv.FormatFloat(v.ns, 'f', 3, 64) +
				" ns/op\t16 B/op\t" + obj + " allocs/op\n")
		}
	}

	sb.WriteString("PASS\nok  \texample\t1.0s\n")

	return sb.String()
}

// TestParseTables parses a benchstat table and checks the kind of each change (the same,
// faster, slower, added, gone), the delta and p.
//
// Revisions:
//   - 2026-12-20 19:00: initial creation
func TestParseTables(t *testing.T) {
	t.Parallel()

	changes, err := ParseTables([]byte(Table), float64(DefaultThreshold)/Percent)
	if err != nil {
		t.Fatal(err)
	}

	type Want struct {
		name, unit string
		kind       int
	}

	var (
		got  = make([]Want, 0, len(changes))
		want = []Want{
			{"A/x-8", UnitTime, Same},
			{"B-8", UnitTime, Faster},
			{"C-8", UnitTime, Added},
			{"D-8", UnitTime, Gone},
			{"A/x-8", UnitAllocs, Slower},
			{"B-8", UnitAllocs, Same},
		}
	)

	for _, c := range changes {
		got = append(got, Want{c.Name, c.Unit, c.Kind})
	}

	if !slices.Equal(got, want) {
		t.Fatalf("got %v, want %v", got, want)
	}

	if b := changes[1]; math.Abs(b.Delta+0.25) > 1e-9 || b.P != 0 {
		t.Fatalf("B-8: delta %v, p %v", b.Delta, b.P)
	}

	if a := changes[4]; !math.IsInf(a.Delta, 1) {
		t.Fatalf("A/x-8 allocs: delta %v", a.Delta)
	}
}

// TestDelta checks the relative change, also from 0.
//
// Revisions:
//   - 2026-12-20 19:00: initial creation
func TestDelta(t *testing.T) {
	t.Parallel()

	if d := Delta(0, 0); d != 0 {
		t.Fatalf("Delta(0, 0) = %v", d)
	}

	if d := Delta(0, 1); !math.IsInf(d, 1) {
		t.Fatalf("Delta(0, 1) = %v", d)
	}

	if d := Delta(2, 3); d != 0.5 {
		t.Fatalf("Delta(2, 3) = %v", d)
	}
}

// WriteRuns writes the outputs old and cur to two files in a new directory and gives
// their paths.
//
// Revisions:
//   - 2026-12-20 19:00: initial creation
func WriteRuns(t *testing.T, old, cur string) (string, string) {
	t.Helper()

	var (
		dir = t.TempDir()
		a   = filepath.Join(dir, "old.txt")
		b   = filepath.Join(dir, "new.txt")
	)

	for path, data := range map[string]string{a: old, b: cur} {
		if err := os.WriteFile(path, []byte(data), FileMode); err != nil {
			t.Fatal(err)
		}
	}

	return a, b
}

// TestReport compares two runs and checks the worse count and the report text for each
// case: the same, a small change, slower, faster, more allocations and a new benchmark.
//
// Revisions:
//   - 2026-12-20 19:00: initial creation
func TestReport(t *testing.T) {
	t.Parallel()

	cases := []struct {
		name  string
		cur   string
		worse int
		text  string
	}{
		{"same", BenchLines(1000, 2000, 3), 0, "0 worse, 0 better, 4 the same"},
		{"small", BenchLines(1030, 1970, 3), 0, "0 worse, 0 better, 4 the same"},
		{"slower", BenchLines(1000, 2500, 3), 1, "slower +25.0 %  p=0.000  B-8 sec/op"},
		{"faster", BenchLines(800, 2000, 3), 0, "faster -20.0 %  p=0.000  A-8 sec/op"},
		{"allocs", BenchLines(1000, 2000, 4), 2, "2 worse, 0 better, 2 the same"},
		{"new", BenchLines(1000, 2000, 3) + "BenchmarkC-8\t1\t5 ns/op\n", 0, "new: C-8"},
	}

	for _, c := range cases {
		t.Run(c.name, func(t *testing.T) {
			t.Parallel()

			var (
				out  bytes.Buffer
				o    = DefaultOptions()
				a, b = WriteRuns(t, BenchLines(1000, 2000, 3), c.cur)
			)

			o.Root = Root

			worse, err := Report(&out, a, b, o)
			if err != nil {
				t.Fatal(err)
			}

			if worse != c.worse || !strings.Contains(out.String(), c.text) {
				t.Fatalf("%d worse (want %d), no %q in:\n%s",
					worse, c.worse, c.text, out.String())
			}
		})
	}
}

// TestMergeResults checks that the new results replace the old ones of the same
// benchmark, keep the others, and that a run without benchmarks changes nothing.
//
// Revisions:
//   - 2026-12-20 19:00: initial creation
func TestMergeResults(t *testing.T) {
	t.Parallel()

	var (
		old  = Header + "BenchmarkA-8\t1\t5 ns/op\nBenchmarkB-8\t1\t6 ns/op\nPASS\n"
		data = Header + "BenchmarkB-8\t1\t7 ns/op\nBenchmarkC-8\t1\t8 ns/op\nPASS\n"
		want = Header + "BenchmarkA-8\t1\t5 ns/op\nPASS\nBenchmarkB-8\t1\t7 ns/op\n" +
			"BenchmarkC-8\t1\t8 ns/op\n"
	)

	if got := string(MergeResults([]byte(old), []byte(data))); got != want {
		t.Fatalf("got\n%s\nwant\n%s", got, want)
	}

	if got := string(MergeResults([]byte(old), []byte(Header))); got != old {
		t.Fatalf("no benchmarks: got\n%s", got)
	}
}

// TestFileName checks the result file name of a package.
//
// Revisions:
//   - 2026-12-20 19:00: initial creation
func TestFileName(t *testing.T) {
	t.Parallel()

	for pkg, want := range map[string]string{
		"gpt/internal":         "gpt",
		"simd/algo/internal":   "simd-algo",
		"./tokenizer/internal": "tokenizer",
		"data":                 "data",
	} {
		if got := FileName(pkg); got != want {
			t.Fatalf("FileName(%q) = %q, want %q", pkg, got, want)
		}
	}
}

// TestSlug checks the short machine name made from a CPU or board model.
//
// Revisions:
//   - 2026-12-20 19:00: initial creation
func TestSlug(t *testing.T) {
	t.Parallel()

	for model, want := range map[string]string{
		"12th Gen Intel(R) Core(TM) i7-12800H": "i7-12800h",
		"AMD Ryzen 7 5800X 8-Core Processor":   "ryzen-7-5800x-8-core",
		"NVIDIA Jetson Orin Nano Engineering Reference Developer Kit Super"://
		"jetson-orin-nano-super",
		"": "",
	} {
		if got := Slug(model); got != want {
			t.Fatalf("Slug(%q) = %q, want %q", model, got, want)
		}
	}
}

// TestPackageDir checks that a facade package goes to its internal directory.
//
// Revisions:
//   - 2026-12-20 19:00: initial creation
func TestPackageDir(t *testing.T) {
	t.Parallel()

	for pkg, want := range map[string]string{
		"gpt":                "gpt/internal",
		"simd/algo":          "simd/algo/internal",
		"simd/algo/internal": "simd/algo/internal",
		"nothing":            "nothing",
	} {
		if got := PackageDir(Root, pkg); filepath.ToSlash(got) != want {
			t.Fatalf("PackageDir(%q) = %q, want %q", pkg, got, want)
		}
	}
}

// TestPackages checks that the packages with benchmarks include the main packages and
// exclude the tools.
//
// Revisions:
//   - 2026-12-20 19:00: initial creation
func TestPackages(t *testing.T) {
	t.Parallel()

	o := DefaultOptions()
	o.Root = Root

	pkgs, err := Packages(o)
	if err != nil {
		t.Fatal(err)
	}

	for _, want := range []string{"gpt/internal", "simd/algo/internal", "tokenizer/internal"} {
		if !slices.Contains(pkgs, want) {
			t.Fatalf("no %s in %v", want, pkgs)
		}
	}

	for _, p := range pkgs {
		if strings.HasPrefix(p, "tools") {
			t.Fatalf("a package of tools: %v", pkgs)
		}
	}
}
