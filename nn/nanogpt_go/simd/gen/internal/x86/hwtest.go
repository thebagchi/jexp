package x86

import (
	"context"
	"fmt"
	"io"
	"os"
	"os/exec"
	"path/filepath"
	"regexp"
	"slices"
	"strconv"
	"strings"

	"github.com/thebagchi/jexp/nn/nanogpt_go/simd/gen/internal/core"
)

// HwParam is a parameter of an entry of the hardware test: the parameter, its Go type,
// its value for an immediate, its bytes in the input buffer, and its memory buffer
// (-1 for none).
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
type HwParam struct {
	p     Param
	typ   GoType
	value int
	off   int
	mem   int
}

// HwEntry is one intrinsic of the hardware test with a choice of its immediates.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
type HwEntry struct {
	id     int
	in     *Intrinsic
	fn     GoFunc
	params []HwParam
	inSize int
	ret    GoType
}

// The hardware test: random cases of each entry, the most immediate values of one
// immediate, and the most memory buffers.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
const (
	HwCases   = 64
	HwMaxImms = 12
	HwMemBufs = 4
)

// HwSkip tells why an intrinsic is not in the hardware test: its result is not defined,
// depends on the machine or time, changes MXCSR, or is not a function of its inputs.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func HwSkip(in *Intrinsic) string {
	for _, word := range []string{
		"rdrand", "rdseed", "rdtsc", "rdpid", "rdpmc", "fsbase", "gsbase", "xgetbv", "csr",
		"_MM_SET", "_MM_GET", "undefined", "fence", "pause", "prefetch", "clflush",
		"_xbegin", "_xend", "_xabort", "_xtest", "monitor", "mwait", "tpause", "umwait",
		"umonitor",
	} {
		if strings.Contains(in.name, word) {
			return "not a function of its inputs"
		}
	}

	if strings.Contains(strings.ToLower(in.desc), "undefined") {
		return "part of the result is undefined"
	}

	for _, p := range in.params {
		if strings.Contains(p.ctype, "**") {
			return "pointer to a pointer"
		}
	}

	return ""
}

// HwImmValues gives the values of an immediate that the test tries.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func HwImmValues(p Param) []int {
	if strings.Contains(p.name, "scale") {
		return []int{1, 2, 4, 8}
	}

	width := p.immWidth
	if width == 0 {
		width = 2
	}

	var (
		mask = 1<<min(width, ByteBits) - 1
		out  []int
	)

	for _, v := range []int{0, 1, 2, 3, 4, 5, 6, 7, mask, 0x5A, 0x27, 0xB1, 0x1B, 0xE4} {
		if v &= mask; !slices.Contains(out, v) && len(out) < HwMaxImms {
			out = append(out, v)
		}
	}

	return out
}

// HwEntriesOf gives the entries of an intrinsic: one for each choice of its immediates,
// at most HwMaxImms.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func HwEntriesOf(in *Intrinsic, fn GoFunc) ([]HwEntry, error) {
	b := &HwBuild{
		base: HwEntry{
			id: 0, in: in, fn: fn, params: nil, inSize: 0,
			ret: GoType{name: "", bits: 0, kind: "", vec: false, ptr: false},
		},
		imms:  nil,
		where: nil,
		mems:  0,
	}

	for _, p := range in.params {
		if p.IsVoid() && p.name == "" {
			continue
		}

		if err := b.AddParam(p); err != nil {
			return nil, err
		}
	}

	if !in.ret.IsVoid() {
		typ, err := GoTypeOf(in.ret.ctype, in.ret.etype)
		if err != nil {
			return nil, err
		}

		b.base.ret = typ
	}

	if b.base.ret.name == "" && b.mems == 0 {
		return nil, fmt.Errorf("%w: no result", core.ErrPseudo)
	}

	return b.Entries(), nil
}

// HwBuild is the entries of an intrinsic as HwEntriesOf builds them: the entry without
// its immediates, the values of each immediate and its place in the parameters, and the
// number of memory buffers.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
type HwBuild struct {
	base  HwEntry
	imms  [][]int
	where []int
	mems  int
}

// AddParam adds a parameter: a memory buffer, an immediate, or bytes of the input.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func (b *HwBuild) AddParam(p Param) error {
	typ, err := GoTypeOf(p.ctype, p.etype)
	if err != nil {
		return err
	}

	hp := HwParam{p: p, typ: typ, value: 0, off: 0, mem: -1}

	switch {
	case typ.ptr:
		if b.mems == HwMemBufs {
			return fmt.Errorf("%w: too many pointers", core.ErrPseudo)
		}

		hp.mem = b.mems
		b.mems++
	case p.IsImm():
		b.where = append(b.where, len(b.base.params))
		b.imms = append(b.imms, HwImmValues(p))
	default:
		hp.off = b.base.inSize
		b.base.inSize += max(typ.bits/ByteBits, 1)
	}

	b.base.params = append(b.base.params, hp)

	return nil
}

// Entries gives an entry for each choice of the immediates.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
//   - 2026-12-19 10:31: quantized matrices, Q1_0, SWAR decoders, var blocks
func (b *HwBuild) Entries() []HwEntry {
	var (
		combos = Combos(b.imms)
		out    = make([]HwEntry, 0, len(combos))
	)

	for _, k := range combos {
		e := b.base
		e.params = slices.Clone(b.base.params)

		for i, at := range b.where {
			e.params[at].value = b.imms[i][k[i]]
		}

		out = append(out, e)
	}

	return out
}

// Combos gives the choices of one value from each list: all of them for one list, else
// a few that use every value of each list.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func Combos(lists [][]int) [][]int {
	if len(lists) == 0 {
		return [][]int{nil}
	}

	n := 0
	for _, l := range lists {
		n = max(n, len(l))
	}

	out := make([][]int, n)
	for k := range n {
		out[k] = make([]int, len(lists))
		for i, l := range lists {
			out[k][i] = (k + i) % len(l)
		}
	}

	return out
}

// HwCType gives the C type of a local variable or a cast for gcc: without const, an
// enum of an immediate as int.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func HwCType(ctype string) string {
	c := strings.Join(strings.Fields(strings.ReplaceAll(CType(ctype), "const", " ")), " ")

	if strings.HasPrefix(c, "_MM_") || strings.HasPrefix(c, "_CMP_") {
		return "int"
	}

	return c
}

// Label gives the label of the entry: the function and its immediates.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func (e HwEntry) Label() string {
	var label strings.Builder

	label.WriteString(e.fn.name)

	for _, p := range e.params {
		if p.p.IsImm() && !p.typ.ptr {
			_, _ = fmt.Fprintf(&label, " %s=%d", p.p.name, p.value)
		}
	}

	return label.String()
}

// ID gives the id of the entry.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func (e HwEntry) ID() int {
	return e.id
}

// InSize gives the bytes of the inputs of the entry.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func (e HwEntry) InSize() int {
	return e.inSize
}

// OutSize gives the bytes of the result of the entry.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func (e HwEntry) OutSize() int {
	if e.ret.name == "" {
		return 0
	}

	return max(e.ret.bits/ByteBits, 1)
}

// Out gives the lanes of the result.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func (e HwEntry) Out() string {
	return LanesOf(e.in.ret.etype, e.ret)
}

// Approx tells whether the instruction approximates its result.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func (e HwEntry) Approx() bool {
	return strings.Contains(e.in.name, "rcp") || strings.Contains(e.in.name, "rsqrt")
}

// LanesOf gives the Go literal of the lanes of a value of an element type.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func LanesOf(etype string, typ GoType) string {
	switch etype {
	case "FP16":
		return `Lanes{"F16", 16}`
	case "BF16":
		return `Lanes{"BF16", 16}`
	case "FP32":
		return `Lanes{"F32", 32}`
	case "FP64":
		return `Lanes{"F64", 64}`
	}

	bits := ByteBits
	if n, err := strconv.Atoi(strings.TrimLeft(etype, "SUI")); err == nil && n%ByteBits == 0 {
		bits = n
	}

	if typ.bits > 0 && typ.bits < bits {
		bits = typ.bits
	}

	return fmt.Sprintf(`Lanes{"I", %d}`, bits)
}

// Params gives the Go literals of the inputs of the entry.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func (e HwEntry) Params() []string {
	var out []string

	for _, p := range e.params {
		if p.p.IsImm() && !p.typ.ptr {
			continue
		}

		out = append(out, fmt.Sprintf("{off: %d, size: %d, lanes: %s, index: %t, mem: %d}",
			p.off, max(p.typ.bits/ByteBits, 1), LanesOf(p.p.etype, p.typ),
			strings.Contains(p.p.name, "vindex"), p.mem))
	}

	return out
}

// CLines gives the body of the C wrapper of the entry.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func (e HwEntry) CLines() []string {
	var (
		lines []string
		args  []string
	)

	for i, p := range e.params {
		switch {
		case p.typ.ptr:
			args = append(args, fmt.Sprintf("(%s)mem[%d]", HwCType(p.p.ctype), p.mem))
		case p.p.IsImm():
			args = append(args, strconv.Itoa(p.value))
		default:
			lines = append(
				lines,
				fmt.Sprintf("%s p%d; memcpy(&p%d, in + %d, sizeof p%d);",
					HwCType(p.p.ctype), i, i, p.off, i),
			)
			args = append(args, fmt.Sprintf("p%d", i))
		}
	}

	call := fmt.Sprintf("%s(%s)", e.in.name, strings.Join(args, ", "))

	if e.ret.name == "" {
		return append(lines, call+";", "(void)out;")
	}

	return append(lines, fmt.Sprintf("%s r = %s;", HwCType(e.in.ret.ctype), call),
		"memcpy(out, &r, sizeof r);")
}

// Call gives the body of the Go function of the entry, which calls the Go equivalent.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func (e HwEntry) Call() string {
	args := make([]string, 0, len(e.params))

	for _, p := range e.params {
		args = append(args, GoArg(p))
	}

	call := fmt.Sprintf("intel.%s(%s)", e.fn.name, strings.Join(args, ", "))
	if e.ret.name == "" {
		return call
	}

	return "r := " + call + "\n" + GoStore(e.ret)
}

// GoArg gives the Go argument of a parameter of an entry.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func GoArg(p HwParam) string {
	var (
		t  = p.typ
		at = fmt.Sprintf("in[%d:]", p.off)
	)

	switch {
	case t.ptr:
		return fmt.Sprintf("mem[%d]", p.mem)
	case p.p.IsImm():
		return fmt.Sprintf("%s(%d)", t.name, p.value)
	case t.vec:
		return fmt.Sprintf("intel.%s(in[%d:%d])", t.name, p.off, p.off+t.bits/ByteBits)
	case t.name == "float32":
		return "math.Float32frombits(binary.LittleEndian.Uint32(" + at + "))"
	case t.name == "float64":
		return "math.Float64frombits(binary.LittleEndian.Uint64(" + at + "))"
	case t.bits == ByteBits:
		return fmt.Sprintf("%s(in[%d])", t.name, p.off)
	}

	name := t.name
	if name == "F16" || name == "BF16" {
		name = "intel." + name
	}

	return fmt.Sprintf("%s(binary.LittleEndian.Uint%d(%s))", name, t.bits, at)
}

// GoStore gives the Go statement that writes the result r of a Go equivalent to out.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func GoStore(t GoType) string {
	switch {
	case t.vec:
		return "copy(out, r[:])"
	case t.name == "float32":
		return "binary.LittleEndian.PutUint32(out, math.Float32bits(r))"
	case t.name == "float64":
		return "binary.LittleEndian.PutUint64(out, math.Float64bits(r))"
	case t.bits == ByteBits:
		return "out[0] = byte(r)"
	}

	return fmt.Sprintf("binary.LittleEndian.PutUint%d(out, uint%d(r))", t.bits, t.bits)
}

// HwView is the data of the templates of the hardware test.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
type HwView struct {
	entries []HwEntry
}

// Entries gives the entries.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func (v HwView) Entries() []HwEntry {
	return v.entries
}

// Cases gives the random cases of each entry.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func (v HwView) Cases() int {
	return HwCases
}

// HwTest compares the Go equivalents with the intrinsics that gcc compiles for this
// CPU: it writes the test into work/hwtest, drops the intrinsics that gcc does not
// compile for this CPU, runs the test and reports.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func (g *Gen) HwTest(ctx context.Context, set *EquivSet) error {
	var (
		dir     = filepath.Join(g.o.Work(), "hwtest")
		entries []HwEntry
		skipped = map[string]int{}
	)

	flags, err := CPUFlags()
	if err != nil {
		return err
	}

	for _, file := range set.Files() {
		for _, f := range set.files[file] {
			if !HasFeatures(flags, f.in.cpuids) {
				skipped["not on this CPU"]++

				continue
			}

			if why := HwSkip(f.in); why != "" {
				skipped[why]++

				continue
			}

			es, err := HwEntriesOf(f.in, f)
			if err != nil {
				skipped[err.Error()]++

				continue
			}

			entries = append(entries, es...)
		}
	}

	if err := core.MakeDir(dir); err != nil {
		return err
	}

	entries, err = CompileHw(ctx, dir, entries)
	if err != nil {
		return err
	}

	_, _ = fmt.Fprintf(
		g.log,
		"hwtest: %d entries that gcc compiles for this CPU; skipped %v\n",
		len(entries),
		skipped,
	)

	return RunHw(ctx, g.log, dir, entries)
}

// CompileHw writes the C side of the test and compiles it with gcc for this CPU, and
// drops the entries that do not compile, until the rest compiles.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func CompileHw(ctx context.Context, dir string, entries []HwEntry) ([]HwEntry, error) {
	re := regexp.MustCompile(`hwtest\.c:(\d+):(?:\d+: (?:error|note)| undefined reference)`)

	for round := 0; ; round++ {
		for i := range entries {
			entries[i].id = i
		}

		text, err := Render("hwtest.c.tmpl", HwView{entries: entries})
		if err != nil {
			return nil, err
		}

		if err := core.WriteFile(
			filepath.Join(dir, "hwtest.c"),
			[]byte(text),
		); err != nil {
			return nil, err
		}

		// A shared object without undefined symbols: gcc does not have every intrinsic
		// that its headers name.
		out, err := core.RunTool(
			ctx,
			core.HwCC,
			"-O0",
			"-g",
			"-march=native",
			"-w",
			"-Werror=implicit-function-declaration",
			"-shared",
			"-fPIC",
			"-Wl,--no-undefined",
			"-o",
			filepath.Join(dir, "hwtest.so"),
			filepath.Join(dir, "hwtest.c"),
		)
		if err == nil {
			return entries, nil
		}

		var (
			lines = strings.Split(text, "\n")
			bad   = map[int]bool{}
		)

		for _, m := range re.FindAllStringSubmatch(out, -1) {
			n, _ := strconv.Atoi(m[1])
			if id := WrapperAt(lines, n); id >= 0 {
				bad[id] = true
			}
		}

		if len(bad) == 0 || round == MaxBuildRounds {
			return nil, fmt.Errorf("%w: gcc: %s", core.ErrTool, core.FirstLine(out))
		}

		entries = slices.DeleteFunc(entries, func(e HwEntry) bool {
			return bad[e.id]
		})
	}
}

// CPUFlags gives the flags of the CPU from /proc/cpuinfo.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func CPUFlags() (map[string]bool, error) {
	data, err := core.ReadFile("/proc/cpuinfo")
	if err != nil {
		return nil, err
	}

	flags := map[string]bool{}

	for line := range strings.SplitSeq(string(data), "\n") {
		name, list, ok := strings.Cut(line, ":")
		if ok && strings.TrimSpace(name) == "flags" {
			for f := range strings.FieldsSeq(list) {
				flags[strings.ReplaceAll(f, "_", "")] = true
			}

			break
		}
	}

	return flags, nil
}

// HasFeatures tells whether the CPU has every CPUID feature of the Intel data.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func HasFeatures(flags map[string]bool, cpuids []string) bool {
	other := map[string]string{
		"SSE3":    "pni",
		"SHA":     "shani",
		"LZCNT":   "abm",
		"CRC32":   "sse42",
		"MONITOR": "monitor",
	}

	for _, c := range cpuids {
		flag, ok := other[c]
		if !ok {
			flag = strings.ToLower(
				strings.NewReplacer("_", "", ".", "", "-", "").Replace(c),
			)
		}

		if !flags[flag] {
			return false
		}
	}

	return true
}

// WrapperAt gives the id of the C wrapper that holds line n (from 1), -1 for none.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func WrapperAt(lines []string, n int) int {
	for i := min(n, len(lines)) - 1; i >= 0; i-- {
		if rest, ok := strings.CutPrefix(lines[i], "static void w"); ok {
			id, _, _ := strings.Cut(rest, "(")
			if v, err := strconv.Atoi(id); err == nil {
				return v
			}
		}
	}

	return -1
}

// RunHw writes the Go side of the test, a module in a workspace with the module of
// simd, and runs it; it writes the report to dir/report.txt.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func RunHw(ctx context.Context, log io.Writer, dir string, entries []HwEntry) error {
	if err := WriteHwModule(dir, entries); err != nil {
		return err
	}

	_ = os.Remove(filepath.Join(dir, "hwtest.so"))

	cmd := exec.CommandContext(ctx, core.GoCommand, "run", ".") //nolint:gosec // go itself
	cmd.Dir = dir
	cmd.Env = append(os.Environ(), "CGO_ENABLED=1", "CC="+core.HwCC,
		"GOWORK="+filepath.Join(dir, "go.work"))

	out, runErr := cmd.CombinedOutput()
	if err := core.WriteFile(filepath.Join(dir, "report.txt"), out); err != nil {
		return err
	}

	summary := "no summary"

	for line := range strings.SplitSeq(string(out), "\n") {
		if strings.HasPrefix(line, "intrinsics:") {
			summary = line
		}
	}

	_, _ = fmt.Fprintf(log, "hwtest: %s\n  report: %s\n", summary,
		filepath.Join(dir, "report.txt"))

	if runErr != nil && !strings.Contains(string(out), "intrinsics:") {
		return fmt.Errorf("%w: hwtest: %w", core.ErrTool, runErr)
	}

	return nil
}

// WriteHwModule writes the module of the Go side of the test into dir: its main and its
// entries, go.mod, and go.work with the module of simd.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
//   - 2026-12-17 21:47: Use one module: github.com/thebagchi/jexp
func WriteHwModule(dir string, entries []HwEntry) error {
	root, err := core.ModuleRoot(".")
	if err != nil {
		return fmt.Errorf("hwtest: %w", err)
	}

	view := HwView{entries: entries}

	for _, f := range []struct {
		tmpl, out string
	}{
		{"hwtest_main.go.tmpl", "main.go"},
		{"hwtest_entries.go.tmpl", "entries.go"},
	} {
		if err := WriteGoFile(f.tmpl, view, filepath.Join(dir, f.out)); err != nil {
			return err
		}
	}

	files := map[string]string{
		"go.mod":  "module hwtest\n\ngo 1.27\n",
		"go.work": "go 1.27\n\nuse (\n\t.\n\t" + root + "\n)\n",
	}

	for name, text := range files {
		if err := core.WriteFile(filepath.Join(dir, name), []byte(text)); err != nil {
			return err
		}
	}

	return nil
}
