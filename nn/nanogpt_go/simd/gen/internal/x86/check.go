package x86

import (
	"bytes"
	"context"
	"maps"
	"path/filepath"
	"regexp"
	"slices"
	"strconv"
	"strings"

	"github.com/thebagchi/jexp/nn/nanogpt_go/simd/gen/internal/core"
)

// The registers of a check: the vector registers that replace those of the compiler
// (with VEX and legacy encodings, and with EVEX only), the general registers, and the
// shift of the mask and MMX register numbers.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
const (
	CheckVecs     = "9,12,3,14,6,11,1,15,8,10,13,2,4,7,5,0"
	CheckVecsEVEX = "17,25,9,30,22,19,28,16,31,20,24,18,26,21,29,27"
	CheckGPRs     = "3,10,11,8,9,14,15,1,2,0,6,7,12,13"
	MaskRegs      = 7
	MMXRegs       = 8
	CheckShift    = 3
)

// MacroCheck is the check of one macro: the Go call of the macro with other registers,
// and the Intel instructions of the compiler with the same registers.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
type MacroCheck struct {
	macro  Macro
	call   string
	intel  []string
	zig    bool
	goCode []byte
	ref    []byte
}

// Renaming gives the registers of a check for the registers of a shape.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func Renaming(sh *Shape) map[Reg]Reg {
	out := map[Reg]Reg{}
	if sh.literal {
		return out
	}

	vecs := CheckVecs
	if AllEVEX(sh) {
		vecs = CheckVecsEVEX
	}

	var nv, ng int

	pool := func(list string, i int) int {
		n, _ := strconv.Atoi(strings.Split(list, ",")[i])

		return n
	}

	for _, k := range CoreRegs(sh.core) {
		switch k.class {
		case ClassVec:
			out[k] = Reg{class: k.class, num: pool(vecs, nv), bits: 0}
			nv++
		case ClassGPR:
			out[k] = Reg{class: k.class, num: pool(CheckGPRs, ng), bits: 0}
			ng++
		case ClassMask:
			out[k] = k
			if k.num > 0 {
				out[k] = Reg{
					class: k.class,
					num:   (k.num-1+CheckShift)%MaskRegs + 1,
					bits:  0,
				}
			}
		case ClassMMX:
			out[k] = Reg{class: k.class, num: (k.num + CheckShift) % MMXRegs, bits: 0}
		}
	}

	return out
}

// AllEVEX tells whether every instruction of the shape has an EVEX encoding.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func AllEVEX(sh *Shape) bool {
	if sh.code == nil {
		return false
	}

	for _, c := range sh.code {
		if len(c) == 0 || c[0] != EVEXPrefix {
			return false
		}
	}

	return true
}

// EVEXPrefix is the first byte of an EVEX instruction.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
const (
	EVEXPrefix = 0x62
)

// CoreRegs gives the physical registers of the core in the order of their first use.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func CoreRegs(core []Ins) []Reg {
	var out []Reg

	for _, ins := range core {
		for _, op := range ins.ops {
			for _, r := range op.Regs() {
				if !slices.Contains(out, Key(r)) {
					out = append(out, Key(r))
				}
			}
		}
	}

	return out
}

// Rename gives the register with the number of the renaming and the same view.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func Rename(r Reg, ren map[Reg]Reg) Reg {
	if n, ok := ren[Key(r)]; ok {
		return Reg{class: r.class, num: n.num, bits: r.bits}
	}

	return r
}

// CheckOf gives the check of a macro.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func CheckOf(m Macro, sh *Shape) MacroCheck {
	var (
		ren = Renaming(sh)
		b   = NewMacroBinder(m.unit, sh)
	)

	for _, ins := range sh.core {
		RenderGo(ins, Cand{mnem: "X", order: OrderRev}, b)
	}

	args := make([]string, len(m.params))
	for i, p := range m.params {
		args[i] = CheckArg(p, b, ren, m.unit)
	}

	intel := make([]string, len(sh.core))
	for i, ins := range sh.core {
		intel[i] = RenderIntel(ins, ren)
	}

	return MacroCheck{
		macro:  m,
		call:   m.name + "(" + strings.Join(args, ", ") + ")",
		intel:  intel,
		zig:    sh.zig,
		goCode: nil,
		ref:    nil,
	}
}

// CheckArg gives the argument of a macro parameter in a check.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func CheckArg(p string, b *MacroBinder, ren map[Reg]Reg, u *Unit) string {
	switch p {
	case b.scale:
		return strconv.Itoa(ScaleArg)
	case b.round:
		return GoRound(RoundOf(b.sh))
	}

	if v, ok := u.imms[p]; ok {
		return strconv.Itoa(v)
	}

	base, view := SplitView(p)

	for k, name := range b.base {
		if name != base {
			continue
		}

		r := Rename(
			Reg{class: k.class, num: k.num, bits: ViewBits(view, b.widest[k])},
			ren,
		)
		if b.memArg[k] {
			return "(" + GoReg(Reg{class: r.class, num: r.num, bits: QwordBits}) + ")"
		}

		return GoReg(r)
	}

	return "?"
}

// ViewBits gives the width of a view suffix (x, y, b), or the widest width for none.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func ViewBits(view string, widest int) int {
	switch view {
	case "x":
		return XmmBits
	case "y":
		return YmmBits
	case "b":
		return ByteBits
	}

	if widest == 0 {
		return QwordBits
	}

	return widest
}

// RoundOf gives the rounding operand of the shape, or "".
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func RoundOf(sh *Shape) string {
	for _, ins := range sh.core {
		for _, op := range ins.ops {
			if op.kind == OpRound {
				return op.round
			}
		}
	}

	return ""
}

// RenderIntel writes an instruction in Intel syntax with renamed registers.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func RenderIntel(ins Ins, ren map[Reg]Reg) string {
	ops := make([]string, 0, len(ins.ops))

	for _, op := range ins.ops {
		var s string

		switch op.kind {
		case OpReg:
			s = IntelReg(Rename(op.reg, ren))
		case OpMem:
			s = IntelMem(op.mem, ren)
		case OpImm:
			s = strconv.FormatInt(op.imm, 10)
		case OpRound:
			s = "{" + op.round + "}"
		}

		if op.mask > 0 {
			s += "{" + IntelReg(
				Rename(Reg{class: ClassMask, num: op.mask, bits: 0}, ren),
			) + "}"
		}

		if op.zero {
			s += "{z}"
		}

		ops = append(ops, s)
	}

	return strings.TrimSpace(ins.mnem + " " + strings.Join(ops, ", "))
}

// IntelReg gives the Intel name of a register.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func IntelReg(r Reg) string {
	switch r.class {
	case ClassVec:
		return map[int]string{XmmBits: "x", YmmBits: "y", ZmmBits: "z"}[r.bits] + "mm" +
			strconv.Itoa(r.num)
	case ClassMask:
		return "k" + strconv.Itoa(r.num)
	case ClassMMX:
		return "mm" + strconv.Itoa(r.num)
	case ClassTile:
		return "tmm" + strconv.Itoa(r.num)
	}

	return IntelGPR(r)
}

// IntelGPR gives the Intel name of a general purpose register view.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
//   - 2026-12-19 10:31: quantized matrices, Q1_0, SWAR decoders, var blocks
func IntelGPR(r Reg) string {
	var (
		low = [][]string{
			{"rax", "eax", "ax", "al"},
			{"rcx", "ecx", "cx", "cl"},
			{"rdx", "edx", "dx", "dl"},
			{"rbx", "ebx", "bx", "bl"},
			{"rsp", "esp", "sp", "spl"},
			{"rbp", "ebp", "bp", "bpl"},
			{"rsi", "esi", "si", "sil"},
			{"rdi", "edi", "di", "dil"},
		}
		col = slices.Index([]int{QwordBits, DwordBits, WordBits, ByteBits}, r.bits)
	)

	if r.num < len(low) {
		return low[r.num][col]
	}

	return "r" + strconv.Itoa(r.num) + []string{"", "d", "w", "b"}[col]
}

// IntelMem gives the Intel syntax of a memory operand with renamed registers.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func IntelMem(m Mem, ren map[Reg]Reg) string {
	var parts []string

	if m.base.num >= 0 {
		parts = append(parts, IntelReg(Rename(m.base, ren)))
	}

	if m.index.num >= 0 {
		parts = append(parts, IntelReg(Rename(m.index, ren))+"*"+strconv.Itoa(m.scale))
	}

	if m.disp != 0 || len(parts) == 0 {
		parts = append(parts, strconv.FormatInt(m.disp, 10))
	}

	s := "[" + strings.ReplaceAll(strings.Join(parts, "+"), "+-", "-") + "]"
	if m.size != "" {
		s = m.size + " PTR " + s
	}

	if m.bcst > 0 {
		s += "{1to" + strconv.Itoa(m.bcst) + "}"
	}

	return s
}

// RunChecks assembles every check with the Go assembler (calling the macros of the
// headers in dir) and with the assembler of the compiler or the reference assembler, and
// gives the macros whose machine code differs, with the reason.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func (g *Gen) RunChecks(
	ctx context.Context, dir string, checks []MacroCheck,
) (map[string]string, error) {
	cdir := filepath.Join(g.o.Work(), "check")
	if err := core.MakeDir(cdir); err != nil {
		return nil, err
	}

	calls := make([]string, len(checks))
	for i, c := range checks {
		calls[i] = c.call
	}

	goCode, err := AssembleCalls(ctx, cdir, dir, calls)
	if err != nil {
		return nil, err
	}

	ref, err := AssembleIntel(ctx, cdir, g.o.Zig(), checks)
	if err != nil {
		return nil, err
	}

	for i := range checks {
		checks[i].goCode, checks[i].ref = goCode[i], ref[i]
	}

	return CompareChecks(ctx, cdir, checks)
}

// CompareChecks compares the machine code of each check, byte for byte and then as
// decoded text.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func CompareChecks(
	ctx context.Context,
	dir string,
	checks []MacroCheck,
) (map[string]string, error) {
	var (
		bad   = map[string]string{}
		codes [][]byte
		pairs []int
	)

	for i, c := range checks {
		switch {
		case c.goCode == nil:
			bad[c.macro.name] = "the Go assembler rejects " + c.call
		case c.ref == nil:
			bad[c.macro.name] = "the reference assembler rejects " + strings.Join(
				c.intel,
				"; ",
			)
		case !bytes.Equal(c.goCode, c.ref):
			pairs = append(pairs, i)
			codes = append(codes, c.goCode, c.ref)
		}
	}

	texts, err := DecodeSeqs(ctx, dir, codes)
	if err != nil {
		return nil, err
	}

	for j, i := range pairs {
		if texts[2*j] != texts[2*j+1] {
			name := checks[i].macro.name
			bad[name] = "different code: " + texts[2*j] + " | " + texts[2*j+1]
		}
	}

	return bad, nil
}

// AssembleCalls assembles a Go file with one function for each macro call, with the
// headers of dir, and gives the machine code of each function.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func AssembleCalls(ctx context.Context, work, dir string, calls []string) ([][]byte, error) {
	headers, err := core.Glob(filepath.Join(dir, "*.h"))
	if err != nil {
		return nil, err
	}

	var src strings.Builder

	src.WriteString("#include \"textflag.h\"\n")

	for _, h := range headers {
		src.WriteString("#include \"" + filepath.Base(h) + "\"\n")
	}

	for i, c := range calls {
		src.WriteString(
			"TEXT ·P" + strconv.Itoa(i) + "(SB), NOSPLIT|NOFRAME, $0\n\t" + c + "\n",
		)
	}

	sfile := filepath.Join(work, "calls.s")
	if err := core.WriteFile(sfile, []byte(src.String())); err != nil {
		return nil, err
	}

	return core.AssembleFile(ctx, sfile, dir, len(calls))
}

// AssembleIntel assembles the Intel instructions of the checks with the driver of the
// compiler of each unit, or with the reference assembler, and gives the machine code of
// each check.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func AssembleIntel(ctx context.Context, dir, zig string, checks []MacroCheck) ([][]byte, error) {
	out := make([][]byte, len(checks))

	ref, err := AssembleRef(ctx, filepath.Join(dir, "zig"), zig, checks)
	if err != nil {
		return nil, err
	}

	for _, cc := range []string{core.CompilerGCC, core.CompilerClang} {
		maps.Copy(ref, AssembleWith(ctx, filepath.Join(dir, cc), cc, checks))
	}

	for i, code := range ref {
		out[i] = code
	}

	return out, nil
}

// AssembleRef assembles the checks of the reference assembler and gives the machine code
// by the index of the check.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func AssembleRef(
	ctx context.Context,
	dir, zig string,
	checks []MacroCheck,
) (map[int][]byte, error) {
	var (
		at    []int
		funcs [][]string
	)

	for i, c := range checks {
		if c.zig {
			at, funcs = append(at, i), append(funcs, c.intel)
		}
	}

	code, err := RefAssemble(ctx, zig, dir, funcs)
	if err != nil {
		return nil, err
	}

	out := map[int][]byte{}
	for k, i := range at {
		out[i] = code[k]
	}

	return out, nil
}

// AssembleWith assembles the checks of the units of the compiler with its driver and
// gives the machine code by the index of the check.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func AssembleWith(ctx context.Context, dir, cc string, checks []MacroCheck) map[int][]byte {
	var (
		src  strings.Builder
		code = map[string]*Compiled{}
	)

	src.WriteString(".intel_syntax noprefix\n.text\n")

	for i, c := range checks {
		if c.macro.unit.compiler != cc || c.zig {
			continue
		}

		name := "C" + strconv.Itoa(i)
		src.WriteString(
			".globl " + name + "\n" + name + ":\n\t" + strings.Join(
				c.intel,
				"\n\t",
			) + "\n",
		)
		code[name] = &Compiled{lines: c.intel, code: nil, err: ""}
	}

	Assemble(ctx, AsmRun{dir: dir, cmd: []string{cc}, src: src.String()}, code)

	out := map[int][]byte{}

	for name, c := range code {
		if i, err := strconv.Atoi(
			strings.TrimPrefix(name, "C"),
		); err == nil &&
			c.code != nil {
			out[i] = bytes.Join(c.code, nil)
		}
	}

	return out
}

// DecodeSeqs gives the text that objdump decodes for each sequence of machine code: the
// texts of its instructions, joined.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func DecodeSeqs(ctx context.Context, dir string, codes [][]byte) ([]string, error) {
	out := make([]string, len(codes))

	for i, c := range codes {
		bin := filepath.Join(dir, "seq.bin")
		if err := core.WriteFile(bin, c); err != nil {
			return nil, err
		}

		dump, err := core.RunOutput(
			ctx,
			"objdump",
			"-D",
			"-b",
			"binary",
			"-m",
			"i386:x86-64",
			"-M",
			"intel",
			"--insn-width=16",
			bin,
		)
		if err != nil {
			return nil, err
		}

		var texts []string

		re := regexp.MustCompile(`^\s*[0-9a-f]+:\t[0-9a-f ]+\t(.*)$`)
		for line := range strings.SplitSeq(dump, "\n") {
			if m := re.FindStringSubmatch(line); m != nil {
				mnem, rest, _ := strings.Cut(strings.TrimSpace(m[1]), " ")
				texts = append(
					texts,
					strings.TrimSuffix(mnem, ".s")+" "+strings.TrimSpace(rest),
				)
			}
		}

		out[i] = strings.Join(texts, "; ")
	}

	return out, nil
}
