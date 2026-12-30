//go:build !linux && !darwin

package sysmem

// Available gives false: on this system the commands do not check the memory.
//
// Example:
//
//	avail, ok := sysmem.Available() // 0 false
//
// Revisions:
//   - 2026-12-29 22:00: initial creation
func Available() (int64, bool) {
	return 0, false
}
