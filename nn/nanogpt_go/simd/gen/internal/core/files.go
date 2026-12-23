package core

import (
	"fmt"
	"os"
	"path/filepath"

	"github.com/thebagchi/jexp/nn/nanogpt_go/simd/asmfmt"
)

// DirMode and FileMode are the permissions of the work files.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
const (
	DirMode  = 0o755
	FileMode = 0o644
)

// ModuleFile is the name of the file at the root of a Go module.
//
// Revisions:
//   - 2026-12-17 21:47: initial creation
const (
	ModuleFile = "go.mod"
)

// ModuleRoot gives the root of the Go module of a directory: the directory, or the nearest
// one above it, that has a go.mod file.
//
// Revisions:
//   - 2026-12-17 21:47: initial creation
func ModuleRoot(dir string) (string, error) {
	root, err := filepath.Abs(dir)
	if err != nil {
		return "", fmt.Errorf("module directory: %w", err)
	}

	for {
		if _, err := os.Stat(filepath.Join(root, ModuleFile)); err == nil {
			return root, nil
		}

		parent := filepath.Dir(root)
		if parent == root {
			return "", fmt.Errorf("%w: %s", ErrNoModule, dir)
		}

		root = parent
	}
}

// WriteFile writes a file of the work or output directory.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func WriteFile(name string, data []byte) error {
	if err := os.WriteFile(name, data, FileMode); err != nil {
		return fmt.Errorf("write file: %w", err)
	}

	return nil
}

// WriteOutput writes a file of the output directory: a Go assembly file or header (.s, .h)
// in the format of package asmfmt, another file as it is.
//
// Revisions:
//   - 2026-12-24 00:04: initial creation
func WriteOutput(name string, data []byte) error {
	if asmfmt.IsAsm(name) {
		code, err := asmfmt.Format(data, asmfmt.DefaultTab)
		if err != nil {
			return fmt.Errorf("format %s: %w", name, err)
		}

		data = code
	}

	return WriteFile(name, data)
}

// ReadFile reads a file.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func ReadFile(name string) ([]byte, error) {
	data, err := os.ReadFile(name)
	if err != nil {
		return nil, fmt.Errorf("read file: %w", err)
	}

	return data, nil
}

// MakeDir makes a directory and its parents.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func MakeDir(dir string) error {
	if err := os.MkdirAll(dir, DirMode); err != nil {
		return fmt.Errorf("make directory: %w", err)
	}

	return nil
}

// RemoveGlob removes the files that match the pattern.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func RemoveGlob(pattern string) error {
	files, err := Glob(pattern)
	if err != nil {
		return err
	}

	for _, f := range files {
		if err := os.Remove(f); err != nil {
			return fmt.Errorf("remove file: %w", err)
		}
	}

	return nil
}

// Glob gives the files that match the pattern.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func Glob(pattern string) ([]string, error) {
	files, err := filepath.Glob(pattern)
	if err != nil {
		return nil, fmt.Errorf("glob: %w", err)
	}

	return files, nil
}
