//go:build !linux

package internal

import (
	"fmt"
	"os"
)

// MapFile reads a file into memory (systems other than Linux have no mmap path here).
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func MapFile(path string) ([]byte, func() error, error) {
	raw, err := os.ReadFile(path)
	if err != nil {
		return nil, nil, fmt.Errorf("read the file: %w", err)
	}

	return raw, func() error {
		return nil
	}, nil
}
