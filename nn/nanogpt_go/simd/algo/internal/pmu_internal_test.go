//go:build linux

package internal

import (
	"encoding/binary"
	"maps"
	"os"
	"runtime"
	"slices"
	"strconv"
	"strings"
	"syscall"
	"testing"
	"time"
	"unsafe"
)

// TestPMU counts the events of the CPU (the PMU, through perf_event_open) for the hot
// kernels, so that a log line shows if a loop waits for memory (stall_backend_mem), for
// other back-end work, or for the front end. It runs only when NANOGPT_PMU names the
// kernel sets, comma separated, or "all" (go test -run TestPMU -v ./simd/algo/internal).
// It counts user space only, which perf_event_paranoid 2 allows; it skips when the kernel
// gives no PMU (WSL, for example).
//
// Revisions:
//   - 2026-12-25 22:30: initial creation
const (
	EnvPMU    = "NANOGPT_PMU"
	PMUTime   = 300 * time.Millisecond
	PMUGroup  = 5
	PMURows   = 3072
	PMUCols   = 768
	PMUWords  = 3
	PMUKiB    = 1024
	PMUPct    = 100
	PMUMega   = 1e6
	PMUAll    = "all"
	PMUCycles = "cycles"
)

// The numbers of perf_event_open (linux/perf_event.h; the same on amd64 and arm64): the
// event types, the generic hardware events, the read format with the times, the bits
// disabled, exclude_kernel and exclude_hv, the close-on-exec flag, the ioctl requests,
// and -1 (this thread on any CPU, no group).
//
// Revisions:
//   - 2026-12-25 22:30: initial creation
const (
	PerfTypeHardware = 0
	PerfTypeRaw      = 4
	PerfCycles       = 0
	PerfInstructions = 1
	PerfStallFront   = 7
	PerfStallBack    = 8
	PerfFormatTimes  = 1 | 2
	PerfBitsUser     = 1 | 1<<5 | 1<<6
	PerfFlagCloexec  = 8
	PerfIocEnable    = 0x2400
	PerfIocDisable   = 0x2401
	PerfIocReset     = 0x2403
	PerfAttrSize     = 64
	PerfThisThread   = 0
	PerfAnyCPU       = ^uintptr(0)
	PerfNoGroup      = ^uintptr(0)
)

// PerfAttr is the first version of perf_event_attr (64 bytes, PERF_ATTR_SIZE_VER0).
//
// Revisions:
//   - 2026-12-25 22:30: initial creation
type PerfAttr struct {
	typ, size  uint32
	config     uint64
	period     uint64
	sampleType uint64
	readFormat uint64
	bits       uint64
	wakeup     uint32
	bpType     uint32
	config1    uint64
}

// PMUEvent is one event: its name in the log, and its type and config of perf_event_attr.
//
// Revisions:
//   - 2026-12-25 22:30: initial creation
type PMUEvent struct {
	name   string
	typ    uint32
	config uint64
}

// PMUWork is one workload: a pass over the data, and the bytes of the matrix that a pass
// reads.
//
// Revisions:
//   - 2026-12-25 22:30: initial creation
type PMUWork struct {
	name  string
	pass  func()
	bytes int
}

// PMUEvents gives the events to count: the generic ones, and on arm64 the raw events of
// the Arm PMU (event numbers of the Armv8 common events).
//
// Revisions:
//   - 2026-12-25 22:30: initial creation
func PMUEvents() []PMUEvent {
	ev := []PMUEvent{
		{name: PMUCycles, typ: PerfTypeHardware, config: PerfCycles},
		{name: "inst", typ: PerfTypeHardware, config: PerfInstructions},
		{name: "back", typ: PerfTypeHardware, config: PerfStallBack},
		{name: "front", typ: PerfTypeHardware, config: PerfStallFront},
	}

	if runtime.GOARCH == "arm64" {
		ev = append(ev,
			PMUEvent{name: "mem", typ: PerfTypeRaw, config: 0x4005},
			PMUEvent{name: "l1d", typ: PerfTypeRaw, config: 0x03},
			PMUEvent{name: "l2d", typ: PerfTypeRaw, config: 0x17},
			PMUEvent{name: "llc", typ: PerfTypeRaw, config: 0x37},
			PMUEvent{name: "spec", typ: PerfTypeRaw, config: 0x1b},
			PMUEvent{name: "ld", typ: PerfTypeRaw, config: 0x70},
			PMUEvent{name: "ase", typ: PerfTypeRaw, config: 0x74},
		)
	}

	return ev
}

// PMUOpen opens a disabled counter of e for this thread, user space only.
//
// Revisions:
//   - 2026-12-25 22:30: initial creation
func PMUOpen(e PMUEvent) (int, error) {
	var attr PerfAttr

	attr.typ, attr.size, attr.config = e.typ, PerfAttrSize, e.config
	attr.readFormat, attr.bits = PerfFormatTimes, PerfBitsUser

	fd, _, errno := syscall.Syscall6(syscall.SYS_PERF_EVENT_OPEN,
		uintptr(unsafe.Pointer(&attr)), //nolint:gosec // the syscall reads the struct
		PerfThisThread, PerfAnyCPU, PerfNoGroup,
		PerfFlagCloexec, 0)
	if errno != 0 {
		return 0, errno
	}

	return int(fd), nil
}

// PMUIoctl sends the ioctl request req to the counter fd.
//
// Revisions:
//   - 2026-12-25 22:30: initial creation
func PMUIoctl(fd int, req uintptr) {
	//nolint:dogsled // an ioctl on an open counter does not fail; nothing to check
	_, _, _ = syscall.Syscall(syscall.SYS_IOCTL, uintptr(fd), req, 0)
}

// PMURead gives the count of fd, scaled by the time enabled over the time counted (the
// kernel shares the counters when there are more events than counters).
//
// Revisions:
//   - 2026-12-25 22:30: initial creation
func PMURead(t *testing.T, fd int) float64 {
	t.Helper()

	var buf [PMUWords * 8]byte
	if _, err := syscall.Read(fd, buf[:]); err != nil {
		t.Fatal(err)
	}

	var (
		v       = float64(binary.NativeEndian.Uint64(buf[0:]))
		enabled = float64(binary.NativeEndian.Uint64(buf[8:]))
		running = float64(binary.NativeEndian.Uint64(buf[16:]))
	)

	if running == 0 {
		return 0
	}

	return v * enabled / running
}

// PMUCount runs w again and again for PMUTime with the counters of ev on, and gives the
// count of each event for one pass.
//
// Revisions:
//   - 2026-12-25 22:30: initial creation
func PMUCount(t *testing.T, ev []PMUEvent, w PMUWork) map[string]float64 {
	t.Helper()

	fds := make([]int, 0, len(ev))

	for _, e := range ev {
		fd, err := PMUOpen(e)
		if err != nil {
			t.Fatalf("%s: %v", e.name, err)
		}

		fds = append(fds, fd)
	}

	for _, fd := range fds {
		PMUIoctl(fd, PerfIocReset)
		PMUIoctl(fd, PerfIocEnable)
	}

	passes := 0
	for start := time.Now(); time.Since(start) < PMUTime; passes++ {
		w.pass()
	}

	out := make(map[string]float64, len(ev))

	for i, fd := range fds {
		PMUIoctl(fd, PerfIocDisable)
		out[ev[i].name] = PMURead(t, fd) / float64(passes)
		_ = syscall.Close(fd)
	}

	return out
}

// PMUMeasure counts all events of PMUEvents for w, PMUGroup events in each run of w so
// that each event has a counter of its own.
//
// Revisions:
//   - 2026-12-25 22:30: initial creation
func PMUMeasure(t *testing.T, w PMUWork) map[string]float64 {
	t.Helper()

	var (
		ev  = PMUEvents()
		out = make(map[string]float64, len(ev))
	)

	for part := range slices.Chunk(ev, PMUGroup) {
		maps.Copy(out, PMUCount(t, part, w))
	}

	return out
}

// PMUDot4Works gives the dot4 workloads of k over a GPT-2 MLP matrix: float32, and each
// kind as float x, as int8 x, and packed (PackInt) for Q4 and Q8.
//
// Revisions:
//   - 2026-12-25 22:30: initial creation
func PMUDot4Works(t *testing.T, k *Kernels) []PMUWork {
	t.Helper()

	var (
		rng  = BenchRng()
		w    = RandomSlice(rng, PMURows*PMUCols)
		x    = RandomSlice(rng, PMUCols)
		sums [TileRows]float32
		v    QVector
	)

	v.Set(GoKernels(), x)

	var (
		works = make([]PMUWork, 0, PMUGroup*len(QKinds()))
		f32   = func() {
			for r := 0; r < PMURows; r += TileRows {
				k.Dot4(w[r*PMUCols:], PMUCols, x, &sums)
			}
		}
	)

	works = append(works, PMUWork{name: "dot4/f32", bytes: len(w) * BytesPerFloat, pass: f32})

	for _, kind := range QKinds() {
		m, err := Quantize(kind, w, PMURows, PMUCols)
		if err != nil {
			t.Fatal(err)
		}

		works = append(works, PMUQuantWorks(k, m, x, v)...)
	}

	return works
}

// PMUQuantWorks gives the workloads of one quantized matrix m: Dot4Q with x, Dot4Int with
// v (x as int8 blocks), and Dot4Int of the packed copy for Q4 and Q8.
//
// Revisions:
//   - 2026-12-25 22:30: initial creation
func PMUQuantWorks(k *Kernels, m *QMatrix, x []float32, v QVector) []PMUWork {
	var (
		bytes = len(m.q) + BytesPerFloat*len(m.scales)
		a     QDotArgs
		sums  [TileRows]float32
		works = make([]PMUWork, 0, PMUWords)
		ints  = make([]*QMatrix, 0, PMUWords)
	)

	dot4q := func() {
		for r := 0; r < m.rows; r += TileRows {
			m.Dot4QArgs(&a, r, x, &sums)
			k.Dot4Q(&a)
		}
	}

	works = append(works, PMUWork{name: "dot4q/" + m.kind.String(), bytes: bytes, pass: dot4q})

	if m.kind.IntDot() {
		ints = append(ints, m)
	}

	if m.kind == QKindQ4 || m.kind == QKindQ8 {
		p := *m
		p.PackInt()
		ints = append(ints, &p)
	}

	for _, mi := range ints {
		name := "dot4int/"
		if mi.pq != nil {
			name = "dot4packed/"
		}

		pass := func() {
			for r := 0; r+TileRows <= mi.rows; r += TileRows {
				mi.Dot4IntArgs(&a, r, v, &sums)
				k.Dot4Int(&a)
			}
		}

		name += m.kind.String()
		works = append(works, PMUWork{name: name, bytes: bytes, pass: pass})
	}

	return works
}

// PMUTileWork gives the tile workload of k: one row of tiles of a GPT-2 matmul, as
// BenchmarkTile.
//
// Revisions:
//   - 2026-12-25 22:30: initial creation
func PMUTileWork(k *Kernels) PMUWork {
	var (
		rng         = BenchRng()
		rows, width = k.TileRows(), k.TileWidth()
		panels      = BenchC / width
		args        = new(TileArgs)
		a           = RandomSlice(rng, rows*BenchC)
		pb          = RandomSlice(rng, panels*width*BenchC)
		c           = make([]float32, rows*panels*width)
	)

	args.SetA(a, 1, rows)
	args.SetB(pb, width)
	args.SetC(c, panels*width)
	args.SetK(BenchC)
	args.SetPanels(panels)

	return PMUWork{name: "tile", bytes: (len(a) + len(pb)) * BytesPerFloat, pass: func() {
		k.Tile(args)
	}}
}

// PMULine gives the log line of the counts c of one workload: the cycles of a pass, the
// instructions per cycle, the stall cycles in % of the cycles (back end, the part of it
// that waits for memory, front end), the refills of the L1 and L2 data caches and the
// misses of the last level for each KiB of the matrix, and the loads and the SIMD
// instructions in % of the instructions (counted as executed, speculative).
//
// Revisions:
//   - 2026-12-25 22:30: initial creation
func PMULine(c map[string]float64, bytes int) string {
	var (
		cyc = c[PMUCycles]
		kib = float64(bytes) / PMUKiB
		b   strings.Builder
	)

	PMUField(&b, "Mcycles", cyc/PMUMega)
	PMUField(&b, "ipc", c["inst"]/cyc)
	PMUField(&b, "back%", PMUPct*c["back"]/cyc)
	PMUField(&b, "front%", PMUPct*c["front"]/cyc)

	if spec, ok := c["spec"]; ok {
		PMUField(&b, "mem%", PMUPct*c["mem"]/cyc)
		PMUField(&b, "l1d/KiB", c["l1d"]/kib)
		PMUField(&b, "l2d/KiB", c["l2d"]/kib)
		PMUField(&b, "llc/KiB", c["llc"]/kib)
		PMUField(&b, "ld%", PMUPct*c["ld"]/spec)
		PMUField(&b, "simd%", PMUPct*c["ase"]/spec)
	}

	return b.String()
}

// PMUField writes " name value" with 3 significant digits to b.
//
// Revisions:
//   - 2026-12-25 22:30: initial creation
func PMUField(b *strings.Builder, name string, v float64) {
	b.WriteString(" " + name + " " + strconv.FormatFloat(v, 'g', 3, 64))
}

// TestPMU logs the counts of PMULine for the tile kernel and the dot4 kernels of each
// kernel set that NANOGPT_PMU names; see EnvPMU.
//
// Revisions:
//   - 2026-12-25 22:30: initial creation
//
//nolint:paralleltest // the counters count this thread; other tests change the counts
func TestPMU(t *testing.T) {
	want := os.Getenv(EnvPMU)
	if want == "" {
		t.Skip(EnvPMU + " is not set")
	}

	runtime.LockOSThread()

	defer runtime.UnlockOSThread()

	fd, err := PMUOpen(PMUEvents()[0])
	if err != nil {
		t.Skipf("no PMU: %v", err)
	}

	_ = syscall.Close(fd)

	for _, k := range AllKernels() {
		if want != PMUAll && !slices.Contains(strings.Split(want, ","), k.Name()) {
			continue
		}

		works := append([]PMUWork{PMUTileWork(k)}, PMUDot4Works(t, k)...)
		for _, w := range works {
			line := PMULine(PMUMeasure(t, w), w.bytes)
			t.Logf("RESULT %s %s:%s", k.Name(), w.name, line)
		}
	}
}
