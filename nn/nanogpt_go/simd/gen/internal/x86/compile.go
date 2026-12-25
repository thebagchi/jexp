package x86

import (
	"context"
	"encoding/hex"
	"maps"
	"path/filepath"
	"regexp"
	"runtime"
	"slices"
	"strconv"
	"strings"
	"sync"

	"github.com/thebagchi/jexp/nn/nanogpt_go/simd/gen/internal/core"
)

// Compiled is the code of one oracle function: the instructions as the compiler wrote
// them (Intel syntax), and the machine code of each one (nil when the assembler does not
// know the instruction). Err is why the function has no code.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
type Compiled struct {
	lines []string
	code  [][]byte
	err   string
}

// Group is the units that compile in one run.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
type Group struct {
	key   string
	units []*Unit
}

// CompileAll compiles the units, one run for each group of the same compiler and
// options, and gives the code of each function by its name.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func CompileAll(ctx context.Context, work string, units []*Unit) map[string]*Compiled {
	byKey := map[string]*Group{}

	var groups []*Group

	for _, u := range units {
		g, ok := byKey[u.GroupKey()]
		if !ok {
			g = &Group{key: u.GroupKey(), units: nil}
			byKey[u.GroupKey()] = g
			groups = append(groups, g)
		}

		g.units = append(g.units, u)
	}

	out := map[string]*Compiled{}

	var mu sync.Mutex

	ParallelEach(len(groups), func(i int) {
		var (
			dir = filepath.Join(work, "cc", strconv.Itoa(i))
			res = CompileGroup(ctx, dir, groups[i])
		)

		mu.Lock()
		defer mu.Unlock()

		maps.Copy(out, res)
	})

	return out
}

// ParallelEach calls f(i) for i in [0, n) on one goroutine for each CPU.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func ParallelEach(n int, f func(i int)) {
	var (
		wg   sync.WaitGroup
		next = make(chan int)
	)

	for range runtime.NumCPU() {
		wg.Go(func() {
			for i := range next {
				f(i)
			}
		})
	}

	for i := range n {
		next <- i
	}

	close(next)
	wg.Wait()
}

// CompileGroup compiles the units of one group in the directory.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
//   - 2026-12-18 00:17: Fix the SIMD generator and remove the Intel and Arm descriptions
func CompileGroup(ctx context.Context, dir string, g *Group) map[string]*Compiled {
	var (
		out  = map[string]*Compiled{}
		live = g.units
	)

	for _, u := range g.units {
		out[u.fn] = &Compiled{lines: nil, code: nil, err: "not compiled"}
	}

	if err := core.MakeDir(dir); err != nil {
		return out
	}

	asm := Split{first: g.units[0], out: out}.Compile(ctx, dir, live)

	for fn, lines := range ParseAsm(asm) {
		if c, ok := out[fn]; ok {
			c.lines, c.err = RepairMasks(lines), ""
		}
	}

	Assemble(ctx, AsmRun{dir: dir, cmd: []string{g.units[0].compiler}, src: asm}, out)

	return out
}

// Split is the compilation of the units of a group: the first unit, which gives the
// flags, and the result of each unit.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
type Split struct {
	first *Unit
	out   map[string]*Compiled
}

// Compile compiles the units in the directory. When the compiler rejects some of
// them, it removes the ones that the errors name and tries again; when that fails too,
// it compiles each half of the units on its own. It records the error of each rejected
// unit in out and gives the assembler text of the others.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func (s Split) Compile(ctx context.Context, dir string, units []*Unit) string {
	if err := core.MakeDir(dir); err != nil {
		return ""
	}

	asm, bad := CompileC(ctx, dir, s.first, units)
	if len(bad) == 0 {
		return asm
	}

	if len(units) == 1 {
		Without(units, bad, s.out)

		return ""
	}

	if len(bad) < len(units) {
		keep := Without(units, bad, s.out)

		asm, bad = CompileC(ctx, dir, s.first, keep)
		if len(bad) == 0 {
			return asm
		}

		units = keep
	}

	half := len(units) / 2 //nolint:mnd // the two halves of the units

	return s.Compile(ctx, filepath.Join(dir, "a"), units[:half]) +
		s.Compile(ctx, filepath.Join(dir, "b"), units[half:])
}

// Without gives the units whose function is not in bad, and records the error of the
// others in out.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func Without(units []*Unit, bad map[string]string, out map[string]*Compiled) []*Unit {
	var keep []*Unit

	for _, u := range units {
		if msg, ok := bad[u.fn]; ok {
			out[u.fn].err = msg

			continue
		}

		keep = append(keep, u)
	}

	return keep
}

// CompileC writes and compiles the C file of the units. It gives the assembler text, or
// the functions that the compiler rejected with the first error line of each.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func CompileC(ctx context.Context, dir string, first *Unit, units []*Unit) (
	string, map[string]string,
) {
	lineFn := map[int]string{}
	for i, u := range units {
		lineFn[i+CHeaderLines+1] = u.fn
	}

	src, err := Render("oracle.c.tmpl", units)
	if err != nil {
		return "", map[string]string{"": err.Error()}
	}

	var (
		cfile = filepath.Join(dir, "x.c")
		sfile = filepath.Join(dir, "x.s")
	)

	if err := core.WriteFile(cfile, []byte(src)); err != nil {
		return "", map[string]string{"": err.Error()}
	}

	args := append([]string{
		"-O2", "-S", "-masm=intel", "-fno-asynchronous-unwind-tables",
		"-fcf-protection=none", "-fno-stack-protector", "-o", sfile, cfile,
	}, first.flags...)

	stderr, err := core.RunTool(ctx, first.compiler, args...)
	if err == nil {
		text, rerr := core.ReadFile(sfile)
		if rerr != nil {
			return "", map[string]string{"": rerr.Error()}
		}

		return string(text), nil
	}

	return "", LinesWithErrors(stderr, CErrorPattern, lineFn)
}

// CHeaderLines is the number of lines of the C file before the first function.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
const (
	CHeaderLines = 2
)

// CErrorPattern finds the C line of a compiler error: an error, an inlined intrinsic
// that failed, or a call to an intrinsic that the compiler does not know.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
const (
	CErrorPattern = `x\.c:(\d+):\d+(?:: error|: note: called|: warning: implicit|:$)`
)

// LinesWithErrors finds the lines that the tool output names with the pattern, and gives
// the function of each line with the error text. When no line is known it names all.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func LinesWithErrors(stderr, pattern string, lineFn map[int]string) map[string]string {
	var (
		re  = regexp.MustCompile(pattern)
		bad = map[string]string{}
	)

	for line := range strings.SplitSeq(stderr, "\n") {
		m := re.FindStringSubmatch(line)
		if m == nil {
			continue
		}

		n, _ := strconv.Atoi(m[1])
		if fn, ok := lineFn[n]; ok && bad[fn] == "" {
			bad[fn] = strings.TrimSpace(line)
		}
	}

	if len(bad) == 0 {
		for _, fn := range lineFn {
			bad[fn] = "tool failed: " + core.FirstLine(stderr)
		}
	}

	return bad
}

// ParseAsm splits the assembler text of the compiler into the instructions of each
// function, up to its ret. A function with a branch or a local label gets no lines.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func ParseAsm(text string) map[string][]string {
	var (
		out = map[string][]string{}
		fn  = ""
	)

	for raw := range strings.SplitSeq(text, "\n") {
		line := StripComment(raw)

		switch {
		case line == "":
		case !strings.HasPrefix(line, "\t") && strings.HasSuffix(line, ":"):
			fn = StartLabel(out, fn, strings.TrimSuffix(line, ":"))
		case fn == "" || strings.HasPrefix(strings.TrimSpace(line), "."):
		default:
			ins := NormalSpace(line)
			out[fn] = append(out[fn], ins)

			if ins == "ret" {
				fn = ""
			}
		}
	}

	return out
}

// StartLabel handles a label of the assembler text in function fn and gives the
// function after it: a function label starts a function; a local label (a branch
// target) drops the function.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func StartLabel(out map[string][]string, fn, name string) string {
	if strings.HasPrefix(name, ".") {
		if fn != "" {
			out[fn] = nil
		}

		return ""
	}

	out[name] = []string{}

	return name
}

// StripComment removes a # comment and the spaces at the end of an assembler line.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func StripComment(line string) string {
	if i := strings.Index(line, "#"); i >= 0 {
		line = line[:i]
	}

	return strings.TrimRight(line, " \t")
}

// NormalSpace gives the instruction with one space after the mnemonic and none around
// the commas, and no space before a { (clang writes xmm2 {k1}, gcc xmm2{k1}).
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
//   - 2026-12-25 15:30: no space before {, for the masks of clang-14
func NormalSpace(line string) string {
	f := strings.Fields(strings.TrimSpace(line))
	if len(f) == 0 {
		return ""
	}

	rest := strings.Join(f[1:], " ")
	rest = strings.ReplaceAll(rest, ", ", ",")
	rest = strings.ReplaceAll(rest, " {", "{")

	if rest == "" {
		return f[0]
	}

	return f[0] + " " + rest
}

// AsmRun is a run of an assembler that drops the functions it rejects: the work
// directory, the command with its first arguments, and the source text.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
type AsmRun struct {
	dir string
	cmd []string
	src string
}

// AsmErrors is the pattern of an assembler error that names a line of a.s, for GNU as and
// for LLVM.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
const (
	AsmErrors = `a\.s:(\d+):(?:\d+:)? (?:Error|error)`
)

// Run assembles the source into dir/a.o. When the assembler rejects functions, it drops
// them and tries again; it writes the errors of each try to a.err0, a.err1, ... It gives
// the object file and the dropped functions, or false when no try succeeds.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func (r AsmRun) Run(ctx context.Context) (string, map[string]bool, bool) {
	var (
		lines  = strings.Split(r.src, "\n")
		failed = map[string]bool{}
		sfile  = filepath.Join(r.dir, "a.s")
		ofile  = filepath.Join(r.dir, "a.o")
	)

	if err := core.MakeDir(r.dir); err != nil {
		return ofile, failed, false
	}

	for try := range core.MaxRetries {
		if err := core.WriteFile(sfile, []byte(strings.Join(lines, "\n"))); err != nil {
			return ofile, failed, false
		}

		stderr, err := core.RunTool(
			ctx,
			r.cmd[0],
			slices.Concat(r.cmd[1:], []string{"-c", "-o", ofile, sfile})...,
		)
		if err == nil {
			return ofile, failed, true
		}

		_ = core.WriteFile(filepath.Join(r.dir, "a.err"+strconv.Itoa(try)), []byte(stderr))

		bad := LinesWithErrors(stderr, AsmErrors, AsmLineFunctions(lines))
		lines = DropFunctions(lines, bad)

		for fn := range bad {
			failed[fn] = true
		}
	}

	return ofile, failed, false
}

// Assemble assembles the functions with the driver of the compiler and gives each
// compiled function that assembles the machine code of its lines.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func Assemble(ctx context.Context, r AsmRun, out map[string]*Compiled) {
	ofile, failed, ok := r.Run(ctx)
	if !ok {
		return
	}

	dump, err := core.RunOutput(ctx, "objdump", "-d", "-M", "intel", "--insn-width=16",
		"--no-addresses", ofile)
	if err != nil {
		return
	}

	for fn, code := range ParseObjdump(dump) {
		if c, ok := out[fn]; ok && !failed[fn] && c.err == "" &&
			len(code) >= len(c.lines) {
			c.code = code[:len(c.lines)]
		}
	}
}

// AsmLineFunctions gives the function of each line (1-based) of the assembler text.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func AsmLineFunctions(lines []string) map[int]string {
	var (
		out = map[int]string{}
		fn  = ""
	)

	for i, l := range lines {
		if !strings.HasPrefix(l, "\t") && strings.HasSuffix(StripComment(l), ":") &&
			!strings.HasPrefix(l, ".") {
			fn = strings.TrimSuffix(StripComment(l), ":")
		}

		out[i+1] = fn
	}

	return out
}

// DropFunctions replaces the instructions of the named functions in the assembler text
// with one INT3, so that their labels remain at their own address and the other
// functions assemble.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func DropFunctions(lines []string, bad map[string]string) []string {
	var (
		fns = AsmLineFunctions(lines)
		out = make([]string, 0, len(lines))
	)

	for i, l := range lines {
		if _, ok := bad[fns[i+1]]; ok && strings.HasPrefix(l, "\t") &&
			!strings.HasPrefix(strings.TrimSpace(l), ".") {
			if i == 0 || fns[i] != fns[i+1] || !strings.HasPrefix(lines[i-1], "\t") {
				out = append(out, "\tint3")
			}

			continue
		}

		out = append(out, l)
	}

	return out
}

// ParseObjdump gives the machine code of each instruction of each function in the
// output of objdump -d --insn-width=16 --no-addresses.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func ParseObjdump(dump string) map[string][][]byte {
	var (
		out = map[string][][]byte{}
		fn  = ""
	)

	for line := range strings.SplitSeq(dump, "\n") {
		if strings.HasPrefix(line, "<") && strings.HasSuffix(line, ">:") {
			fn = strings.TrimSuffix(strings.TrimPrefix(line, "<"), ">:")

			continue
		}

		if fn == "" || !strings.HasPrefix(line, "\t") {
			continue
		}

		hexText, _, _ := strings.Cut(strings.TrimPrefix(line, "\t"), "\t")

		code, err := hex.DecodeString(strings.ReplaceAll(hexText, " ", ""))
		if err != nil || len(code) == 0 {
			continue
		}

		out[fn] = append(out[fn], code)
	}

	return out
}
