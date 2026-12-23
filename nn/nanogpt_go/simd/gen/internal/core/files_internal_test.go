package core

import (
	"errors"
	"path/filepath"
	"testing"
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
