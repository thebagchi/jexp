//go:build linux

package internal

import (
	"fmt"
	"os"
	"syscall"
)

// MapFile maps a file into memory, read-only. The returned function removes the map.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func MapFile(path string) ([]byte, func() error, error) {
	f, err := os.Open(path)
	if err != nil {
		return nil, nil, fmt.Errorf("map the file: %w", err)
	}

	defer func() {
		_ = f.Close()
	}()

	st, err := f.Stat()
	if err != nil {
		return nil, nil, fmt.Errorf("map the file: %w", err)
	}

	if st.Size() == 0 {
		return nil, func() error {
			return nil
		}, nil
	}

	raw, err := syscall.Mmap(int(f.Fd()), 0, int(st.Size()), syscall.PROT_READ,
		syscall.MAP_SHARED)
	if err != nil {
		return nil, nil, fmt.Errorf("map %s: %w", path, err)
	}

	return raw, func() error {
		return syscall.Munmap(raw)
	}, nil
}
