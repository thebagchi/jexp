package core

import (
	"fmt"
	"os"
	"path/filepath"
)

// DirMode and FileMode are the permissions of the work files.
const (
	DirMode  = 0o755
	FileMode = 0o644
)

// WriteFile writes a file of the work or output directory.
func WriteFile(name string, data []byte) error {
	if err := os.WriteFile(name, data, FileMode); err != nil {
		return fmt.Errorf("write file: %w", err)
	}

	return nil
}

// ReadFile reads a file.
func ReadFile(name string) ([]byte, error) {
	data, err := os.ReadFile(name)
	if err != nil {
		return nil, fmt.Errorf("read file: %w", err)
	}

	return data, nil
}

// MakeDir makes a directory and its parents.
func MakeDir(dir string) error {
	if err := os.MkdirAll(dir, DirMode); err != nil {
		return fmt.Errorf("make directory: %w", err)
	}

	return nil
}

// RemoveGlob removes the files that match the pattern.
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
func Glob(pattern string) ([]string, error) {
	files, err := filepath.Glob(pattern)
	if err != nil {
		return nil, fmt.Errorf("glob: %w", err)
	}

	return files, nil
}
