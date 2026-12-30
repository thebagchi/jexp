//go:build linux

package sysmem

// MeminfoPath and StatusPath are the files with the free memory of the computer and the
// memory of this process.
//
// Revisions:
//   - 2026-12-29 22:00: initial creation
const (
	MeminfoPath = "/proc/meminfo"
	StatusPath  = "/proc/self/status"
)

// Available gives the memory that this process can use in all: MemAvailable of
// /proc/meminfo and the resident memory of this process (VmRSS). A command checks after
// it loads the model, so the parameters are already in VmRSS. It gives false when
// /proc/meminfo has no MemAvailable.
//
// Example:
//
//	avail, ok := sysmem.Available()
//
// Revisions:
//   - 2026-12-29 22:00: initial creation
func Available() (int64, bool) {
	free, ok := FileValue(MeminfoPath, "MemAvailable")
	if !ok {
		return 0, false
	}

	rss, _ := FileValue(StatusPath, "VmRSS")

	return free + rss, true
}
