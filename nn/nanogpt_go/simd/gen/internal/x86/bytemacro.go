package x86

import (
	"cmp"
	"context"
	"fmt"
	"io"
	"math/rand/v2"
	"path/filepath"
	"slices"
	"sort"
	"strconv"
	"strings"

	"github.com/thebagchi/jexp/nn/nanogpt_go/simd/gen/internal/core"
)

// ByteSeed is the seed of the random register numbers of the encodings and the checks.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
const (
	ByteSeed = 1
)

// ByteUnit is a unit whose macro writes its machine code with BYTE: its shape, the
// binder of its parameters, the Go candidates of its core, and the encoding job and the
// encoding of each core instruction; why tells why it has no macro.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
type ByteUnit struct {
	unit  *Unit
	sh    *Shape
	b     *MacroBinder
	cands []Cand
	jobs  []*EncodeJob
	encs  []Encoding
	why   string
}

// NewByteUnit gives the BYTE unit of a unit, with the encoding job of each core
// instruction.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func NewByteUnit(u *Unit, sh *Shape, cands []Cand, rng *rand.Rand) *ByteUnit {
	bu := &ByteUnit{
		unit:  u,
		sh:    sh,
		b:     NewMacroBinder(u, sh),
		cands: cands,
		jobs:  nil,
		encs:  nil,
		why:   "",
	}

	// A register number has no views: X3, Y3 and Z3 are all 3.
	bu.b.widest = map[Reg]int{}

	for k, ins := range sh.core {
		if bu.UsesScaleArg(ins) {
			bu.why = "the scale of the index is a parameter"

			return bu
		}

		fields := slices.DeleteFunc(FieldsOf(ins, VecBitsOf(sh.code[k])),
			func(f Field) bool {
				return !bu.IsArg(ins, f)
			})
		if !SetBases(fields) {
			bu.why = "too many registers of one class"

			return bu
		}

		bu.jobs = append(bu.jobs, NewEncodeJob(ins, fields, sh.code[k], rng))
	}

	return bu
}

// IsEVEX tells whether the machine code is an EVEX instruction.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func IsEVEX(code []byte) bool {
	return len(code) > 0 && code[0] == EVEXPrefix
}

// UsesScaleArg tells whether the scale of a memory index of the instruction is a
// parameter; a BYTE macro cannot take it, since the code holds its logarithm.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func (bu *ByteUnit) UsesScaleArg(ins Ins) bool {
	if bu.b.scale == "" {
		return false
	}

	return slices.ContainsFunc(ins.ops, func(op Operand) bool {
		return op.kind == OpMem && op.mem.index.num >= 0 && op.mem.scale == ScaleArg
	})
}

// IsArg tells whether a macro argument sets the field: a register (unless the registers
// are fixed), an immediate that a parameter of the intrinsic gives, or a rounding control
// that a parameter gives.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func (bu *ByteUnit) IsArg(ins Ins, f Field) bool {
	switch f.kind {
	case FieldImm:
		_, ok := bu.b.immText[ins.ops[f.op].imm]

		return ok
	case FieldRound:
		return bu.b.round != ""
	}

	return !bu.sh.literal
}

// Limits gives the field of each register of the unit with the fewest bits and all its
// roles, over all core instructions.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func (bu *ByteUnit) Limits() map[Reg]Field {
	out := map[Reg]Field{}

	for _, j := range bu.jobs {
		for _, f := range j.fields {
			if f.kind != FieldReg {
				continue
			}

			if g, ok := out[f.reg]; ok {
				f.bits, f.role = min(f.bits, g.bits), f.role|g.role
			}

			out[f.reg] = f
		}
	}

	return out
}

// Macro gives the BYTE macro of the unit.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func (bu *ByteUnit) Macro() Macro {
	var (
		limits = bu.Limits()
		body   = make([]string, 0, len(bu.jobs))
	)

	for k, j := range bu.jobs {
		names := make([]string, len(j.fields))
		for fi, f := range j.fields {
			names[fi] = bu.FieldName(j.ins, f, limits[f.reg])
		}

		body = append(body, bu.encs[k].ByteLines(names)...)
	}

	notes := []string{
		"The Go assembler has no form of " + bu.Missing() + ", so the macro writes the",
		"machine code with BYTE and takes register numbers.",
	}

	var params []string

	if bu.sh.literal {
		params = bu.b.order
		notes = append(notes, LiteralNotes(bu.unit, bu.sh, bu.b)...)
	} else {
		params = bu.b.Params()
		notes = append(notes, bu.b.Notes()...)
	}

	return Macro{
		unit:   bu.unit,
		name:   MacroName(bu.unit),
		params: params,
		notes:  notes,
		body:   body,
	}
}

// Missing gives the mnemonics of the core instructions that have no Go form.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func (bu *ByteUnit) Missing() string {
	var out []string

	for k, ins := range bu.sh.core {
		if (k >= len(bu.cands) || bu.cands[k].mnem == "") &&
			!slices.Contains(out, ins.mnem) {
			out = append(out, ins.mnem)
		}
	}

	return strings.Join(out, ", ")
}

// FieldName gives the expression of a field in the BYTE lines: the parameter of a
// register, the constant parameter of an immediate, or the rounding parameter.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func (bu *ByteUnit) FieldName(ins Ins, f, limit Field) string {
	switch f.kind {
	case FieldImm:
		return strings.TrimPrefix(bu.b.Imm(ins.ops[f.op].imm), "$")
	case FieldRound:
		return bu.b.Use(
			bu.b.round,
			"the rounding as a number: 0 to nearest, 1 down, 2 up, 3 toward zero "+
				"(all with SAE)",
		)
	}

	return bu.b.Use(bu.b.Name(f.reg), NumNote(limit))
}

// NumNote gives the note of a register number parameter.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func NumNote(f Field) string {
	top := strconv.Itoa(1<<f.bits - 1)

	switch {
	case f.reg.class == ClassVec:
		return "the number of a vector register, 0 to " + top + " (3 means X3, Y3 or Z3)"
	case f.reg.class == ClassGPR && f.role&RoleBase != 0:
		return "the number of the general register of the address " +
			"(0 AX, 1 CX, 2 DX, 3 BX, 6 SI, " +
			"7 DI, 8 to 15 R8 to R15; not 4, 5, 12 or 13)"
	case f.reg.class == ClassGPR:
		return "the number of a general register " +
			"(0 AX, 1 CX, 2 DX, 3 BX, 5 BP, 6 SI, 7 DI, 8 to 15 " +
			"R8 to R15; not 4)"
	case f.reg.class == ClassMask:
		return "the number of a K register, 1 to 7"
	case f.reg.class == ClassMMX:
		return "the number of an M register, 0 to 7"
	case f.reg.class == ClassTile:
		return "the number of a tile register, 0 to 7"
	}

	return "a register number"
}

// Check gives the check of the BYTE macro: the call with random register numbers, and
// the Intel lines with the same numbers for the reference assembler.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func (bu *ByteUnit) Check(m Macro, rng *rand.Rand) MacroCheck {
	nums := bu.CheckNums(rng)

	return MacroCheck{
		macro:  m,
		call:   m.name + "(" + strings.Join(bu.CheckArgs(m, nums), ", ") + ")",
		intel:  bu.CheckIntel(nums),
		zig:    true,
		goCode: nil,
		ref:    nil,
	}
}

// CheckNums gives each register of the core a random number that its fields allow,
// different from the numbers of the other registers of its class.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func (bu *ByteUnit) CheckNums(rng *rand.Rand) map[Reg]int {
	var (
		limits = bu.Limits()
		nums   = map[Reg]int{}
		taken  = map[Reg]bool{}
	)

	for _, k := range CoreRegs(bu.sh.core) {
		f, ok := limits[k]

		for ok {
			var (
				v = rng.IntN(1 << f.bits)
				r = Reg{class: k.class, num: v, bits: 0}
			)

			if !taken[r] && Allowed(k.class, f.role, v) {
				nums[k], taken[r], ok = v, true, false
			}
		}
	}

	return nums
}

// CheckArgs gives the arguments of the check call: the register numbers, and the values
// of the constants and of the rounding that the oracle used.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func (bu *ByteUnit) CheckArgs(m Macro, nums map[Reg]int) []string {
	args := make([]string, len(m.params))

	for i, p := range m.params {
		v, isImm := bu.unit.imms[p]

		switch {
		case p == bu.b.round:
			args[i] = strconv.Itoa(slices.Index(RoundNames(), RoundOf(bu.sh)))
		case isImm:
			args[i] = strconv.Itoa(v)
		default:
			args[i] = strconv.Itoa(nums[bu.b.KeyOf(p)])
		}
	}

	return args
}

// CheckIntel gives the core instructions in Intel syntax with the register numbers.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func (bu *ByteUnit) CheckIntel(nums map[Reg]int) []string {
	intel := make([]string, len(bu.jobs))

	for k, j := range bu.jobs {
		vals := make([]int, len(j.fields))

		for fi, f := range j.fields {
			switch f.kind {
			case FieldReg:
				vals[fi] = nums[f.reg]
			case FieldImm:
				vals[fi] = int(j.ins.ops[f.op].imm)
			case FieldRound:
				vals[fi] = slices.Index(RoundNames(), j.ins.ops[f.op].round)
			}
		}

		intel[k] = IntelWith(j.ins, j.fields, vals, j.prefix)
	}

	return intel
}

// ByteMacros gives the BYTE macros, with their checks, of the units whose core has an
// instruction without a Go form; it writes the units without a macro, with the reason,
// in work/encode/failures.txt.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func (g *Gen) ByteMacros(ctx context.Context) ([]MacroCheck, error) {
	var (
		rng = rand.New(rand.NewPCG(ByteSeed, ByteSeed))
		bus = g.ByteUnits(rng)
		dir = filepath.Join(g.o.Work(), "encode")
	)

	if err := SolveAll(ctx, g.o.Zig(), dir, bus); err != nil {
		return nil, err
	}

	var checks []MacroCheck

	for _, bu := range bus {
		if bu.why == "" {
			checks = append(checks, bu.Check(bu.Macro(), rng))
		}
	}

	_, _ = fmt.Fprintf(g.log, "byte macros: %d of %d units\n", len(checks), len(bus))

	return checks, ReportBytes(g.log, filepath.Join(dir, "failures.txt"), bus)
}

// ByteUnits gives the BYTE units of the units with a shape whose core has an instruction
// without a Go form, and whose macro name is not taken.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func (g *Gen) ByteUnits(rng *rand.Rand) []*ByteUnit {
	var bus []*ByteUnit

	for _, u := range g.units {
		sh := g.shapes[u.fn]
		if sh == nil || sh.why != "" || sh.code == nil || Complete(g.chosen[u.fn]) ||
			g.seen[MacroName(u)] {
			continue
		}

		g.seen[MacroName(u)] = true
		bus = append(bus, NewByteUnit(u, sh, g.chosen[u.fn], rng))
	}

	return bus
}

// ReportBytes writes the units without a BYTE macro, with the reason, in the file, and
// the count of each reason in the log.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func ReportBytes(log io.Writer, file string, bus []*ByteUnit) error {
	var (
		failed []string
		whys   = map[string]int{}
	)

	for _, bu := range bus {
		if bu.why != "" {
			whys[core.FirstWords(bu.why)]++
			failed = append(failed, MacroName(bu.unit)+": "+bu.why)
		}
	}

	sort.Strings(failed)
	core.PrintCounts(log, whys)

	return core.WriteFile(file, []byte(strings.Join(failed, "\n")+"\n"))
}

// SolveAll assembles the lines of every job with the reference assembler, one function
// for each line, and solves the encodings.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func SolveAll(ctx context.Context, zig, dir string, bus []*ByteUnit) error {
	var funcs [][]string

	for _, bu := range bus {
		for _, j := range bu.Jobs() {
			for _, l := range j.lines {
				funcs = append(funcs, []string{l})
			}
		}
	}

	code, err := RefAssemble(ctx, zig, dir, funcs)
	if err != nil {
		return err
	}

	for _, bu := range bus {
		for _, j := range bu.Jobs() {
			enc, why := j.SolveWhy(code[:len(j.lines)])
			code = code[len(j.lines):]
			bu.why = cmp.Or(bu.why, why)
			bu.encs = append(bu.encs, enc)
		}
	}

	return nil
}

// Jobs gives the encoding jobs of the unit, or none when it has no macro.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func (bu *ByteUnit) Jobs() []*EncodeJob {
	if bu.why != "" {
		return nil
	}

	return bu.jobs
}

// SolveWhy solves the encoding of the job from the code of its lines, and gives why it
// has none.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func (j *EncodeJob) SolveWhy(code [][]byte) (Encoding, string) {
	enc, ok := j.Solve(code)

	switch {
	case ok:
		return enc, ""
	case slices.ContainsFunc(code, func(c []byte) bool {
		return c == nil
	}):
		return enc, "the reference assembler rejects " + FirstRejected(j.lines, code)
	}

	return enc, "the code does not follow the model: " + j.lines[0]
}

// FirstRejected gives the first line that has no code.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func FirstRejected(lines []string, code [][]byte) string {
	for i, c := range code {
		if c == nil {
			return lines[i]
		}
	}

	return ""
}

// FillCode gives the shapes without machine code (the assembler of the compiler does not
// know an instruction) the code of the reference assembler, and marks them.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func FillCode(ctx context.Context, zig, dir string, shapes map[string]*Shape) error {
	var (
		fns   []string
		funcs [][]string
	)

	for fn, sh := range shapes {
		if sh.why == "" && sh.code == nil {
			fns = append(fns, fn)
		}
	}

	sort.Strings(fns)

	for _, fn := range fns {
		for _, ins := range shapes[fn].core {
			funcs = append(funcs, []string{ins.text})
		}
	}

	code, err := RefAssemble(ctx, zig, dir, funcs)
	if err != nil {
		return err
	}

	k := 0

	for _, fn := range fns {
		var (
			sh   = shapes[fn]
			part = code[k : k+len(sh.core)]
		)

		k += len(sh.core)

		if !slices.ContainsFunc(part, func(c []byte) bool {
			return c == nil
		}) {
			sh.code, sh.zig = part, true
		}
	}

	return nil
}
