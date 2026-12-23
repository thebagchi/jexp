package core

import (
	"errors"
	"os"
	"path/filepath"
	"testing"

	"github.com/thebagchi/jexp/nn/nanogpt_go/simd/asmfmt"
)

// TestModuleRoot finds go.mod in a directory and from a directory below it.
//
// Revisions:
//   - 2026-12-17 21:47: initial creation
//   - 2026-12-19 10:31: quantized matrices, Q1_0, SWAR decoders, var blocks
func TestModuleRoot(t *testing.T) {
	t.Parallel()

	var (
		root  = t.TempDir()
		below = filepath.Join(root, "a", "b")
	)

	if err := MakeDir(below); err != nil {
		t.Fatal(err)
	}

	if _, err := ModuleRoot(below); !errors.Is(err, ErrNoModule) {
		t.Errorf("without go.mod: got %v, want %v", err, ErrNoModule)
	}

	if err := WriteFile(filepath.Join(root, ModuleFile), []byte("module x\n")); err != nil {
		t.Fatal(err)
	}

	for _, dir := range []string{root, below} {
		if got, err := ModuleRoot(dir); err != nil || got != root {
			t.Errorf("%s: got %q, %v, want %q", dir, got, err, root)
		}
	}
}

// TestWriteOutput writes a header and a Go file with tabs and ';': the header gets the
// format of package asmfmt, the Go file stays as it is, and a ';' in a line with /* */
// fails.
//
// Revisions:
//   - 2026-12-24 00:17: initial creation
func TestWriteOutput(t *testing.T) {
	t.Parallel()

	var (
		dir  = t.TempDir()
		text = "#define F(d) \\\n\tMOVD\t$0, d; \\\n\tRET\n"
		want = "#define F(d)          \\\n        MOVD    $0, d \\\n        RET\n"
	)

	for name, w := range map[string]string{"a.h": want, "a.s": want, "a.go": text} {
		path := filepath.Join(dir, name)
		if err := WriteOutput(path, []byte(text)); err != nil {
			t.Fatal(err)
		}

		if got, err := os.ReadFile(path); err != nil || string(got) != w {
			t.Errorf("%s: got %q, %v, want %q", name, got, err, w)
		}
	}

	err := WriteOutput(filepath.Join(dir, "b.s"), []byte("\tA; /* x */ B\n"))
	if !errors.Is(err, asmfmt.ErrSeparator) {
		t.Errorf("b.s: got %v, want %v", err, asmfmt.ErrSeparator)
	}
}
