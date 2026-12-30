package sysmem

import (
	"errors"
	"runtime"
	"strings"
	"testing"
)

// Meminfo is a part of a real /proc/meminfo of the kit, with a line without a unit and a
// line with a bad number.
//
// Revisions:
//   - 2026-12-29 22:00: initial creation
const (
	Meminfo = "MemTotal:        7660872 kB\n" +
		"MemFree:          880000 kB\n" +
		"MemAvailable:    6472008 kB\n" +
		"HugePages_Total:       0\n" +
		"Broken:              1x2 kB\n"
)

// ValueCase is one key of TestParseValue: the key, the value in bytes, and ok.
//
// Revisions:
//   - 2026-12-29 22:00: initial creation
type ValueCase struct {
	key  string
	want int64
	ok   bool
}

// TestParseValue checks the values of Meminfo: kB in bytes, no unit as it is, and false
// for a missing key, a key that is only the start of a name, and a bad number.
//
// Revisions:
//   - 2026-12-29 22:00: initial creation
func TestParseValue(t *testing.T) {
	t.Parallel()

	for _, c := range []ValueCase{
		{key: "MemAvailable", want: 6472008 * BytesPerKB, ok: true},
		{key: "MemTotal", want: 7660872 * BytesPerKB, ok: true},
		{key: "HugePages_Total", want: 0, ok: true},
		{key: "SwapTotal", want: 0, ok: false},
		{key: "Mem", want: 0, ok: false},
		{key: "Broken", want: 0, ok: false},
	} {
		got, ok := ParseValue(strings.NewReader(Meminfo), c.key)
		if got != c.want || ok != c.ok {
			t.Errorf("%s: %d %v, want %d %v", c.key, got, ok, c.want, c.ok)
		}
	}
}

// TestFits checks Peak and Fits at the edge: an estimate fits when its peak is equal to the
// memory, and not with one byte less; the error is ErrMemory and names the work.
//
// Revisions:
//   - 2026-12-29 22:00: initial creation
func TestFits(t *testing.T) {
	t.Parallel()

	var (
		estimate = int64(1000 * BytesPerMiB)
		peak     = Peak(estimate)
	)

	if want := int64(1228 * BytesPerMiB); peak != want {
		t.Fatalf("Peak %d, want %d", peak, want)
	}

	if err := Fits("training", estimate, peak); err != nil {
		t.Errorf("peak = memory: %v", err)
	}

	err := Fits("training", estimate, peak-1)
	if !errors.Is(err, ErrMemory) {
		t.Fatalf("peak > memory: %v, want ErrMemory", err)
	}

	for _, part := range []string{"training", "1228 MiB", "1000 MiB", "1227 MiB"} {
		if !strings.Contains(err.Error(), part) {
			t.Errorf("error %q has no %q", err, part)
		}
	}
}

// TestCheck checks Available and Check on this computer: on Linux and macOS Available
// knows the memory, a small estimate fits and a very large one does not.
//
// Revisions:
//   - 2026-12-29 22:00: initial creation
func TestCheck(t *testing.T) {
	t.Parallel()

	avail, ok := Available()
	if runtime.GOOS != "linux" && runtime.GOOS != "darwin" {
		if ok {
			t.Errorf("Available on %s: %d true, want false", runtime.GOOS, avail)
		}

		return
	}

	if !ok || avail <= 0 {
		t.Fatalf("Available: %d %v", avail, ok)
	}

	if err := Check("test", 1); err != nil {
		t.Errorf("1 byte: %v", err)
	}

	if err := Check("test", avail); !errors.Is(err, ErrMemory) {
		t.Errorf("all the memory and a margin: %v, want ErrMemory", err)
	}
}
