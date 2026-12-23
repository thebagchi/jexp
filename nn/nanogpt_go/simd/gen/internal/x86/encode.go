package x86

import (
	"bytes"
	"cmp"
	"context"
	"debug/elf"
	"fmt"
	"math/bits"
	"math/rand/v2"
	"slices"
	"strconv"
	"strings"

	"github.com/thebagchi/jexp/nn/nanogpt_go/simd/gen/internal/core"
)

// The kinds of a field of an encoding: a register, an immediate, the rounding control.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
const (
	FieldReg = iota + 1
	FieldImm
	FieldRound
)

// The roles of a general register in a memory operand: the base and the index.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
const (
	RoleBase = 1 << iota
	RoleIndex
)

// The width in bits of the fields: a vector register with VEX and legacy encodings and
// with EVEX, a general register, a mask, MMX or tile register, an immediate, and the
// rounding control; the number of random checks of an encoding.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
const (
	VecBitsVEX  = 4
	VecBitsEVEX = 5
	GPRBits     = 4
	SmallBits   = 3
	ImmBits     = 8
	RoundBits   = 2
	EncodeTries = 4
)

// Field is a part of an instruction that a macro argument sets: a physical register with
// its role in a memory operand, an immediate or the rounding control (by operand
// position), with its width in bits and its value in the base line.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
type Field struct {
	kind int
	reg  Reg
	op   int
	bits int
	base int
	role int
}

// Encoding is the machine code of an instruction as a function of its fields: the code at
// the base values of the fields, and for each bit of each field the bytes that change when
// that bit changes.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
type Encoding struct {
	fields []Field
	base   []byte
	delta  [][][]byte
}

// FieldsOf gives the fields of an instruction: its registers, its immediates and its
// rounding control; vecBits is the width of a vector register field.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func FieldsOf(ins Ins, vecBits int) []Field {
	l := FieldList{fields: nil, vecBits: vecBits}

	for i, op := range ins.ops {
		l.AddOperand(i, op)

		if op.mask > 0 {
			l.AddReg(Reg{class: ClassMask, num: op.mask, bits: 0}, 0)
		}
	}

	return l.fields
}

// FieldList is the list of fields that FieldsOf builds, with the width of a vector
// register field.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
type FieldList struct {
	fields  []Field
	vecBits int
}

// AddOperand adds the fields of operand i.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func (l *FieldList) AddOperand(i int, op Operand) {
	switch op.kind {
	case OpReg:
		l.AddReg(op.reg, 0)
	case OpMem:
		if op.mem.base.num >= 0 {
			l.AddReg(op.mem.base, RoleBase)
		}

		if op.mem.index.num >= 0 {
			l.AddReg(op.mem.index, RoleIndex)
		}
	case OpImm:
		l.fields = append(
			l.fields,
			Field{
				kind: FieldImm,
				reg:  NoReg(),
				op:   i,
				bits: ImmBits,
				base: 0,
				role: 0,
			},
		)
	case OpRound:
		if op.round != "sae" {
			l.fields = append(
				l.fields,
				Field{
					kind: FieldRound,
					reg:  NoReg(),
					op:   i,
					bits: RoundBits,
					base: 0,
					role: 0,
				},
			)
		}
	}
}

// AddReg adds the field of a register with its role, or adds the role to its field.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func (l *FieldList) AddReg(r Reg, role int) {
	k := Key(r)

	i := slices.IndexFunc(
		l.fields,
		func(f Field) bool {
			return f.kind == FieldReg && f.reg == k
		},
	)
	if i >= 0 {
		l.fields[i].role |= role

		return
	}

	bits := RegFieldBits(k.class, l.vecBits)
	l.fields = append(
		l.fields,
		Field{kind: FieldReg, reg: k, op: -1, bits: bits, base: 0, role: role},
	)
}

// RegFieldBits gives the number of bits of a register field of the class.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func RegFieldBits(class byte, vecBits int) int {
	switch class {
	case ClassVec:
		return vecBits
	case ClassGPR:
		return GPRBits
	}

	return SmallBits
}

// VecBitsOf gives the width of a vector register field of an instruction: five bits
// with EVEX, four with VEX and the legacy encodings.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func VecBitsOf(code []byte) int {
	if IsEVEX(code) {
		return VecBitsEVEX
	}

	return VecBitsVEX
}

// BaseChoices gives the values that a register field may have in the base line. They
// have an even number of set bits, so that no change of one bit makes two registers of a
// class equal. No change of one bit makes a memory base SP, BP, R12 or R13 (which change
// the length of the code), an index SP (which means no index), or a mask K0.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func BaseChoices(f Field) []int {
	switch {
	case f.reg.class == ClassGPR && f.role&RoleBase != 0:
		return []int{3, 10}
	case f.reg.class == ClassGPR && f.role&RoleIndex != 0:
		return []int{3, 9, 10, 15}
	case f.reg.class == ClassMask:
		return []int{3, 5, 6}
	case f.reg.class == ClassMMX || f.reg.class == ClassTile:
		return []int{0, 3, 5, 6}
	}

	return []int{0, 3, 5, 6, 9, 10, 12, 15}
}

// SetBases gives each register field a base value, the memory registers first. It
// reports false when a class has too many registers.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func SetBases(fields []Field) bool {
	var (
		taken = map[Reg]bool{}
		order = make([]int, 0, len(fields))
	)

	for i, f := range fields {
		if f.kind == FieldReg {
			order = append(order, i)
		}
	}

	slices.SortStableFunc(
		order,
		func(a, b int) int {
			return RoleRank(fields[a]) - RoleRank(fields[b])
		},
	)

	for _, i := range order {
		choices := BaseChoices(fields[i])

		c := slices.IndexFunc(choices, func(v int) bool {
			return !taken[Reg{class: fields[i].reg.class, num: v, bits: 0}]
		})
		if c < 0 {
			return false
		}

		fields[i].base = choices[c]
		taken[Reg{class: fields[i].reg.class, num: choices[c], bits: 0}] = true
	}

	return true
}

// RoleRank orders the register fields by their number of base choices: a memory base
// first, then an index, then the others.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func RoleRank(f Field) int {
	switch {
	case f.role&RoleBase != 0:
		return RankBase
	case f.role&RoleIndex != 0:
		return RankIndex
	}

	return RankOther
}

// The ranks of RoleRank.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
const (
	RankBase = iota
	RankIndex
	RankOther
)

// RoundNames are the rounding controls in the order of their code.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func RoundNames() []string {
	return []string{"rn-sae", "rd-sae", "ru-sae", "rz-sae"}
}

// IntelWith writes the instruction in Intel syntax with the fields set to the values and
// the prefix of the encoding before it.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func IntelWith(ins Ins, fields []Field, vals []int, prefix string) string {
	var (
		ren = map[Reg]Reg{}
		out = ins
	)

	out.ops = slices.Clone(ins.ops)

	for i, f := range fields {
		switch f.kind {
		case FieldReg:
			ren[f.reg] = Reg{class: f.reg.class, num: vals[i], bits: 0}
		case FieldImm:
			out.ops[f.op].imm = int64(vals[i])
		case FieldRound:
			out.ops[f.op].round = RoundNames()[vals[i]]
		}
	}

	return strings.TrimSpace(prefix + " " + RenderIntel(out, ren))
}

// Bases gives the base values of the fields.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func Bases(fields []Field) []int {
	out := make([]int, len(fields))
	for i, f := range fields {
		out[i] = f.base
	}

	return out
}

// PrefixOf gives the pseudo prefix that keeps the encoding of the compiler for every value
// of the fields: {evex} for EVEX, {vex3} for VEX (never the short VEX form), and {rex} for
// the legacy encodings (always a REX byte), so that the length of the code does not
// depend on the register numbers.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func PrefixOf(code []byte) string {
	switch {
	case len(code) == 0:
		return ""
	case code[0] == EVEXPrefix:
		return PrefixEVEX
	case code[0] == VEX2Prefix || code[0] == VEX3Prefix:
		return PrefixVEX3
	}

	return PrefixREX
}

// The first bytes of the VEX prefixes.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
const (
	VEX2Prefix = 0xc5
	VEX3Prefix = 0xc4
)

// EncodeJob is the inference of the encoding of one instruction: its fields, its prefix,
// and the Intel lines to assemble (the base, then one line for each bit of each field,
// then the random checks).
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
type EncodeJob struct {
	ins    Ins
	fields []Field
	prefix string
	lines  []string
	checks [][]int
}

// NewEncodeJob gives the job of an instruction with its fields and the code of the
// compiler.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func NewEncodeJob(ins Ins, fields []Field, code []byte, rng *rand.Rand) *EncodeJob {
	var (
		j = &EncodeJob{
			ins: ins, fields: fields, prefix: PrefixOf(code), lines: nil, checks: nil,
		}
		base = Bases(fields)
	)

	j.lines = append(j.lines, IntelWith(ins, fields, base, j.prefix))

	for fi, f := range fields {
		for b := range f.bits {
			vals := slices.Clone(base)
			vals[fi] ^= 1 << b
			j.lines = append(j.lines, IntelWith(ins, fields, vals, j.prefix))
		}
	}

	for range EncodeTries {
		vals := RandomVals(fields, rng)
		j.checks = append(j.checks, vals)
		j.lines = append(j.lines, IntelWith(ins, fields, vals, j.prefix))
	}

	return j
}

// RandomVals gives random values of the fields that the encoding allows.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func RandomVals(fields []Field, rng *rand.Rand) []int {
	var (
		out   = make([]int, len(fields))
		taken = map[Reg]bool{}
	)

	for i, f := range fields {
		for {
			var (
				v = rng.IntN(1 << f.bits)
				r = Reg{class: f.reg.class, num: v, bits: 0}
			)

			if f.kind != FieldReg {
				out[i] = v

				break
			}

			if !taken[r] && Allowed(f.reg.class, f.role, v) {
				out[i], taken[r] = v, true

				break
			}
		}
	}

	return out
}

// Allowed tells whether a register number keeps the length and the meaning of the
// encoding: not SP for a general register, not SP, BP, R12 or R13 for a memory base,
// not K0 for a mask.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func Allowed(class byte, role, v int) bool {
	switch {
	case class == ClassGPR && role&RoleBase != 0:
		return v&GPRLowMask != RegSP && v&GPRLowMask != RegBP
	case class == ClassGPR:
		return v != RegSP
	case class == ClassMask:
		return v != 0
	}

	return true
}

// GPRLowMask is the mask of the low three bits of a register number.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
const (
	GPRLowMask = 7
)

// Solve finds the encoding from the code of the lines of the job, and checks it on the
// random values. It reports false when the code is missing or does not follow the model.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func (j *EncodeJob) Solve(code [][]byte) (Encoding, bool) {
	enc := Encoding{fields: j.fields, base: code[0], delta: nil}
	if code[0] == nil {
		return enc, false
	}

	k := 1

	for _, f := range j.fields {
		var deltas [][]byte

		for range f.bits {
			if len(code[k]) != len(code[0]) {
				return enc, false
			}

			deltas = append(deltas, XorBytes(code[k], code[0]))
			k++
		}

		enc.delta = append(enc.delta, deltas)
	}

	for _, vals := range j.checks {
		if !bytes.Equal(enc.Predict(vals), code[k]) {
			return enc, false
		}

		k++
	}

	return enc, true
}

// XorBytes gives a ^ b for two codes of the same length.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func XorBytes(a, b []byte) []byte {
	out := make([]byte, len(a))
	for i := range a {
		out[i] = a[i] ^ b[i]
	}

	return out
}

// Predict gives the code of the encoding for the values of the fields.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func (e Encoding) Predict(vals []int) []byte {
	out := slices.Clone(e.base)

	for fi, f := range e.fields {
		for b := range f.bits {
			if (vals[fi]^f.base)>>b&1 == 1 {
				for i := range out {
					out[i] ^= e.delta[fi][b][i]
				}
			}
		}
	}

	return out
}

// ByteLines gives the BYTE lines of the encoding, with the expression of each field: the
// byte for all fields zero, XOR the bits of each field that land in it.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func (e Encoding) ByteLines(names []string) []string {
	out := make([]string, len(e.base))

	for i := range e.base {
		var (
			c     = e.base[i]
			terms []string
		)

		for fi, f := range e.fields {
			var (
				fbits []int
				ds    []byte
			)

			for b := range f.bits {
				d := e.delta[fi][b][i]
				if d == 0 {
					continue
				}

				if f.base>>b&1 == 1 {
					c ^= d
				}

				fbits, ds = append(fbits, b), append(ds, d)
			}

			if len(fbits) > 0 {
				terms = append(terms, Term(names[fi], fbits, ds))
			}
		}

		out[i] = fmt.Sprintf("BYTE $0x%02x", c)
		if len(terms) > 0 {
			out[i] = fmt.Sprintf("BYTE $(0x%02x ^ %s)", c, strings.Join(terms, " ^ "))
		}
	}

	return out
}

// Term gives the expression of the bits of a field in one byte: a mask and a shift when
// each bit b of the field moves one bit of the byte by the same distance, else one
// product for each bit.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func Term(name string, fbits []int, ds []byte) string {
	shift, uniform := 0, true

	for k, b := range fbits {
		if bits.OnesCount8(ds[k]) != 1 {
			uniform = false

			break
		}

		s := bits.TrailingZeros8(ds[k]) - b
		if k == 0 {
			shift = s
		}

		uniform = uniform && s == shift
	}

	if !uniform {
		parts := make([]string, len(fbits))
		for k, b := range fbits {
			parts[k] = fmt.Sprintf("((((%s)>>%d)&1)*0x%02x)", name, b, ds[k])
		}

		return strings.Join(parts, " ^ ")
	}

	mask := 0
	for _, b := range fbits {
		mask |= 1 << b
	}

	switch {
	case shift > 0:
		return fmt.Sprintf("(((%s)&%d)<<%d)", name, mask, shift)
	case shift < 0:
		return fmt.Sprintf("(((%s)&%d)>>%d)", name, mask, -shift)
	}

	return fmt.Sprintf("((%s)&%d)", name, mask)
}

// RefAssemble assembles functions of Intel lines with the reference assembler (zig cc)
// and gives the machine code of each function; a function that it rejects gets nil.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func RefAssemble(ctx context.Context, zig, dir string, funcs [][]string) ([][]byte, error) {
	var src strings.Builder

	src.WriteString(".intel_syntax noprefix\n.text\n")

	for i, lines := range funcs {
		name := "E" + strconv.Itoa(i)
		src.WriteString(
			".globl " + name + "\n" + name + ":\n\t" + strings.Join(
				lines,
				"\n\t",
			) + "\n",
		)
	}

	r := AsmRun{
		dir: dir,
		cmd: []string{zig, "cc", "-target", "x86_64-linux"},
		src: src.String(),
	}

	ofile, failed, ok := r.Run(ctx)
	if !ok {
		return make([][]byte, len(funcs)), nil
	}

	return FunctionCode(ofile, len(funcs), failed)
}

// FunctionCode gives the machine code of each function E0, E1, ... of an object, read
// from the symbols and the text section (objdump would decode, and an instruction it
// does not know can run into the next function); a failed function gets nil.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func FunctionCode(ofile string, n int, failed map[string]bool) ([][]byte, error) {
	data, starts, err := TextSymbols(ofile)
	if err != nil {
		return nil, err
	}

	out := make([][]byte, n)

	for i, sym := range starts {
		fn, err := strconv.Atoi(strings.TrimPrefix(sym.Name, "E"))
		if err != nil || fn < 0 || fn >= n || failed[sym.Name] {
			continue
		}

		end := uint64(len(data))
		if i+1 < len(starts) {
			end = starts[i+1].Value
		}

		out[fn] = slices.Clone(data[sym.Value:end])
	}

	return out, nil
}

// TextSymbols gives the text section of an object and its symbols E0, E1, ... in the
// order of their address.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func TextSymbols(ofile string) ([]byte, []elf.Symbol, error) {
	f, err := elf.Open(ofile)
	if err != nil {
		return nil, nil, fmt.Errorf("open object: %w", err)
	}

	defer func() {
		_ = f.Close()
	}()

	text := f.Section(".text")
	if text == nil {
		return nil, nil, fmt.Errorf("%w: %s has no text section", core.ErrNoData, ofile)
	}

	data, err := text.Data()
	if err != nil {
		return nil, nil, fmt.Errorf("read text section: %w", err)
	}

	syms, err := f.Symbols()
	if err != nil {
		return nil, nil, fmt.Errorf("read symbols: %w", err)
	}

	starts := slices.DeleteFunc(syms, func(sym elf.Symbol) bool {
		return !strings.HasPrefix(sym.Name, "E") || int(sym.Section) >= len(f.Sections) ||
			f.Sections[sym.Section] != text
	})
	slices.SortFunc(starts, func(a, b elf.Symbol) int {
		return cmp.Compare(a.Value, b.Value)
	})

	return data, starts, nil
}
