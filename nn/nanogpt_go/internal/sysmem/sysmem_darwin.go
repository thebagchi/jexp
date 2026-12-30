//go:build darwin

package sysmem

import (
	"encoding/binary"
	"math"
	"syscall"
)

// MemSizeName is the sysctl name of the size of the memory, and MemSizeBytes the size of
// its value (a uint64).
//
// Revisions:
//   - 2026-12-29 22:00: initial creation
const (
	MemSizeName  = "hw.memsize"
	MemSizeBytes = 8
)

// Available gives hw.memsize, the size of the memory: macOS has no simple number for the
// free memory. syscall.Sysctl gives the uint64 as a string and drops a last zero byte.
// It gives false when the sysctl fails.
//
// Example:
//
//	avail, ok := sysmem.Available()
//
// Revisions:
//   - 2026-12-29 22:00: initial creation
func Available() (int64, bool) {
	s, err := syscall.Sysctl(MemSizeName)
	if err != nil || s == "" || len(s) > MemSizeBytes {
		return 0, false
	}

	var b [MemSizeBytes]byte

	copy(b[:], s)

	n := binary.LittleEndian.Uint64(b[:])
	if n > math.MaxInt64 {
		return 0, false
	}

	return int64(n), true
}
