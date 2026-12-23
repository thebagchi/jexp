package internal

import (
	"bytes"
	"os"
	"path/filepath"
	"testing"

	"github.com/thebagchi/jexp/nn/nanogpt_go/simd/asmfmt"
)

// Root is the folder nanogpt_go, seen from this package.
//
// Revisions:
//   - 2026-12-23 23:53: initial creation
const (
	Root = "../../.."
)

// Before is a line in the old format (tabs, ';' between instructions) and After its
// format.
//
// Revisions:
//   - 2026-12-23 23:53: initial creation
const (
	Before = "\tMOVD\tR1, R2; RET\n"
	After  = "        MOVD    R1, R2\n        RET\n"
)

// TestRepoFormatted checks that the assembly files of nanogpt_go, the generated files too,
// have the format of package asmfmt.
//
// Revisions:
//   - 2026-12-23 23:53: initial creation
func TestRepoFormatted(t *testing.T) {
	t.Parallel()

	files, err := Files([]string{Root})
	if err != nil {
		t.Fatal(err)
	}

	if len(files) == 0 {
		t.Fatal("no assembly files")
	}

	for _, f := range files {
		src, err := os.ReadFile(f)
		if err != nil {
			t.Fatal(err)
		}

		got, err := asmfmt.Format(src, asmfmt.DefaultTab)
		if err != nil || !bytes.Equal(got, src) {
			t.Errorf("%s: not formatted (%v); run go run ./tools/asmfmt -w .", f, err)
		}
	}
}

// TestRun checks the exit codes and the output of -l, of -w and of a run without flags,
// and the error of a path that does not exist.
//
// Revisions:
//   - 2026-12-23 23:53: initial creation
func TestRun(t *testing.T) {
	t.Parallel()

	var (
		dir  = t.TempDir()
		file = filepath.Join(dir, "a_arm64.s")
		out  bytes.Buffer
		opt  = DefaultOptions()
	)

	WriteFile(t, file, Before)
	WriteFile(t, filepath.Join(dir, "a.go"), "package a\n")

	opt.Paths = []string{dir}

	if code := Run(&out, opt); code != ExitOK || out.String() != After {
		t.Fatalf("no flags: exit %d\n%s", code, out.String())
	}

	out.Reset()

	opt.List = true
	if code := Run(&out, opt); code != ExitDiff || out.String() != file+"\n" {
		t.Fatalf("-l: exit %d, %q", code, out.String())
	}

	out.Reset()

	opt.List, opt.Write = false, true
	if code := Run(&out, opt); code != ExitOK || ReadFile(t, file) != After {
		t.Fatalf("-w: exit %d\n%s", code, ReadFile(t, file))
	}

	opt.List, opt.Write = true, false
	if code := Run(&out, opt); code != ExitOK || out.Len() != 0 {
		t.Fatalf("-l after -w: exit %d, %q", code, out.String())
	}

	opt.Paths = []string{filepath.Join(dir, "none")}
	if code := Run(&out, opt); code != ExitError {
		t.Fatalf("no file: exit %d", code)
	}
}

// WriteFile writes text to the file path or fails the test.
//
// Revisions:
//   - 2026-12-23 23:53: initial creation
func WriteFile(t *testing.T, path, text string) {
	t.Helper()

	if err := os.WriteFile(path, []byte(text), FileMode); err != nil {
		t.Fatal(err)
	}
}

// ReadFile gives the text of the file path or fails the test.
//
// Revisions:
//   - 2026-12-23 23:53: initial creation
func ReadFile(t *testing.T, path string) string {
	t.Helper()

	data, err := os.ReadFile(path)
	if err != nil {
		t.Fatal(err)
	}

	return string(data)
}
