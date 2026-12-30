// Package sysmem compares the memory that a command needs with the memory of the computer.
// The command then stops with an error before it starts, and not later with an
// out-of-memory kill (the Jetson runs without swap).
//
// Revisions:
//   - 2026-12-29 22:00: initial creation
package sysmem

import (
	"bufio"
	"errors"
	"fmt"
	"io"
	"os"
	"strconv"
	"strings"
)

// ErrMemory is the error for an estimate that is more than the memory of the computer.
//
// Revisions:
//   - 2026-12-29 22:00: initial creation
var (
	ErrMemory = errors.New("not enough memory")
)

// MarginPercent and MarginBytes are the margin on an estimate: the Go runtime, the program
// and the buffers that the estimate does not count. Kit, train with 4 model sizes: the peak
// RSS was 120 to 334 MiB (6 to 11 %, 52 % for a small eval_only) above the estimate; the
// margin covers all 4. BytesPerMiB and BytesPerKB convert the numbers.
//
// Revisions:
//   - 2026-12-29 22:00: initial creation
const (
	MarginPercent = 10
	MarginBytes   = 128 << 20
	BytesPerMiB   = 1 << 20
	BytesPerKB    = 1 << 10
)

// Peak gives the estimate with the margin (MarginPercent and MarginBytes).
//
// Example:
//
//	fmt.Println(sysmem.Peak(1000 << 20) >> 20) // 1228 MiB
//
// Revisions:
//   - 2026-12-29 22:00: initial creation
func Peak(estimate int64) int64 {
	return estimate + estimate*MarginPercent/100 + MarginBytes
}

// Fits gives an ErrMemory error when the estimate with the margin (Peak) is more than
// avail bytes. use names the work in the error, for example "training".
//
// Example:
//
//	err := sysmem.Fits("training", 3<<30, 2<<30) // errors.Is(err, sysmem.ErrMemory)
//
// Revisions:
//   - 2026-12-29 22:00: initial creation
func Fits(use string, estimate, avail int64) error {
	need := Peak(estimate)
	if need <= avail {
		return nil
	}

	return fmt.Errorf("%w: %s needs about %d MiB (an estimate of %d MiB and a margin), "+
		"%d MiB are available", ErrMemory, use, need/BytesPerMiB,
		estimate/BytesPerMiB, avail/BytesPerMiB)
}

// Check is Fits with the memory of Available. When Available does not know the memory,
// Check gives nil.
//
// Example:
//
//	if err := sysmem.Check("training", estimate); err != nil {
//		return err
//	}
//
// Revisions:
//   - 2026-12-29 22:00: initial creation
func Check(use string, estimate int64) error {
	avail, ok := Available()
	if !ok {
		return nil
	}

	return Fits(use, estimate, avail)
}

// FileValue gives the value of key in the file path, in bytes (ParseValue).
//
// Example:
//
//	free, ok := sysmem.FileValue("/proc/meminfo", "MemAvailable")
//
// Revisions:
//   - 2026-12-29 22:00: initial creation
func FileValue(path, key string) (int64, bool) {
	f, err := os.Open(path)
	if err != nil {
		return 0, false
	}

	defer func() {
		_ = f.Close()
	}()

	return ParseValue(f, key)
}

// ParseValue gives the value of key in the text of /proc/meminfo or /proc/self/status:
// the line "key: value kB". A value with "kB" is in KiB; ParseValue gives bytes. It gives
// false when there is no such line, or its value is not a number.
//
// No benchmark: reads the few lines of a small file one time, at the start of a command.
//
// Example:
//
//	n, ok := sysmem.ParseValue(strings.NewReader("MemAvailable: 8 kB\n"), "MemAvailable")
//	// 8192 true
//
// Revisions:
//   - 2026-12-29 22:00: initial creation
func ParseValue(r io.Reader, key string) (int64, bool) {
	sc := bufio.NewScanner(r)

	for sc.Scan() {
		f := strings.Fields(sc.Text())
		if len(f) < 2 || f[0] != key+":" {
			continue
		}

		n, err := strconv.ParseInt(f[1], 10, 64)
		if err != nil || n < 0 {
			return 0, false
		}

		if len(f) > 2 && f[2] == "kB" {
			n *= BytesPerKB
		}

		return n, true
	}

	return 0, false
}
