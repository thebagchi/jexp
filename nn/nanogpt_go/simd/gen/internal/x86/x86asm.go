package x86

import (
	"regexp"
	"slices"
	"strconv"
	"strings"
)

// The register classes: vector (xmm, ymm, zmm), mask (k), general purpose, MMX and AMX
// tile.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
const (
	ClassVec  = 'v'
	ClassMask = 'k'
	ClassGPR  = 'g'
	ClassMMX  = 'm'
	ClassTile = 't'
)

// Reg is a register: its class, its number, and the width of this view of it in bits.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
type Reg struct {
	class byte
	num   int
	bits  int
}

// The kinds of operand.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
const (
	OpReg = iota + 1
	OpMem
	OpImm
	OpRound
)

// Operand is one operand of an instruction in Intel syntax.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
type Operand struct {
	kind  int
	reg   Reg
	mask  int
	zero  bool
	mem   Mem
	imm   int64
	round string
}

// Mem is a memory operand: base and index registers (num -1 when absent), scale,
// displacement, and the broadcast factor ({1toN}, 0 for none).
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
type Mem struct {
	base  Reg
	index Reg
	scale int
	disp  int64
	bcst  int
	size  string
}

// Ins is one instruction in Intel syntax.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
type Ins struct {
	mnem string
	ops  []Operand
	text string
}

// The pseudo prefixes of the Intel syntax that choose an encoding: VEX (either form),
// EVEX, the three-byte VEX form, and a REX byte.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
const (
	PrefixVEX  = "{vex}"
	PrefixEVEX = "{evex}"
	PrefixVEX3 = "{vex3}"
	PrefixREX  = "{rex}"
)

// NoReg is the absent register of a memory operand.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func NoReg() Reg {
	return Reg{class: 0, num: -1, bits: 0}
}

// ParseIns parses an instruction of the compiler (Intel syntax, no prefix). It reports
// false for an operand that a macro cannot take (a symbol, a segment, a high byte).
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func ParseIns(text string) (Ins, bool) {
	mnem, rest, _ := strings.Cut(text, " ")
	if mnem == PrefixVEX || mnem == PrefixEVEX {
		mnem, rest, _ = strings.Cut(rest, " ")
	}

	ins := Ins{mnem: mnem, ops: nil, text: text}

	if rest != "" {
		for _, s := range SplitOperands(rest) {
			op, ok := ParseOperand(s)
			if !ok {
				return ins, false
			}

			ins.ops = append(ins.ops, op)
		}
	}

	if base, pred, ok := CmpAlias(mnem); ok {
		ins.mnem = base
		ins.ops = append(ins.ops, Operand{
			kind:  OpImm,
			reg:   NoReg(),
			mask:  0,
			zero:  false,
			mem:   NoMem(),
			imm:   int64(pred),
			round: "",
		})
	}

	return ins, true
}

// CmpAlias gives the mnemonic and the predicate of a compare alias: vcmpltps is vcmpps
// with predicate 1, vpcmpnequd is vpcmpud with predicate 4. The real instructions
// pcmpeq* and pcmpgt* are not aliases.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
//   - 2026-12-19 10:31: quantized matrices, Q1_0, SWAR decoders, var blocks
func CmpAlias(mnem string) (string, int, bool) {
	var (
		floats = strings.Split(
			"eq,lt,le,unord,neq,nlt,nle,ord,eq_uq,nge,ngt,false,neq_oq,"+
				"ge,gt,true,eq_os,lt_oq,le_oq,unord_s,neq_us,"+
				"nlt_uq,nle_uq,ord_s,eq_us,nge_uq,"+
				"ngt_uq,false_os,neq_os,ge_oq,gt_oq,true_us",
			",",
		)
		ints = strings.Split("eq,lt,le,false,neq,nlt,nle,true", ",")
	)

	m := regexp.MustCompile(`^(v?)cmp([a-z_]+?)(ps|pd|ss|sd|ph|sh)$`).FindStringSubmatch(mnem)
	if m != nil {
		if i := slices.Index(floats, m[2]); i >= 0 {
			return m[1] + "cmp" + m[3], i, true
		}
	}

	m = regexp.MustCompile(`^vpcmp([a-z]+?)(u?[bwdq])$`).FindStringSubmatch(mnem)
	if m == nil || (len(m[2]) == 1 && (m[1] == "eq" || m[1] == "gt")) {
		return "", 0, false
	}

	if i := slices.Index(ints, m[1]); i >= 0 {
		return "vpcmp" + m[2], i, true
	}

	return "", 0, false
}

// SplitOperands splits the operands at the commas outside brackets and braces.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func SplitOperands(s string) []string {
	var (
		out   []string
		depth int
		start int
	)

	for i, c := range s {
		switch c {
		case '[', '{':
			depth++
		case ']', '}':
			depth--
		case ',':
			if depth == 0 {
				out = append(out, strings.TrimSpace(s[start:i]))
				start = i + 1
			}
		}
	}

	return append(out, strings.TrimSpace(s[start:]))
}

// ParseOperand parses one operand.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func ParseOperand(s string) (Operand, bool) {
	op := Operand{kind: 0, reg: NoReg(), mask: 0, zero: false, mem: NoMem(), imm: 0, round: ""}

	switch {
	case s == "{sae}" || strings.HasSuffix(s, "-sae}"):
		op.kind, op.round = OpRound, strings.Trim(s, "{}")

		return op, true
	case strings.Contains(s, "["):
		return ParseMemOperand(s, op)
	}

	if v, err := strconv.ParseInt(s, 0, 64); err == nil {
		op.kind, op.imm = OpImm, v

		return op, true
	}

	name, deco, _ := strings.Cut(s, "{")
	if deco != "" {
		ParseDecorations("{"+deco, &op)
	}

	r, ok := ParseReg(name)
	op.kind, op.reg = OpReg, r

	return op, ok
}

// NoMem is an empty memory operand.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func NoMem() Mem {
	return Mem{base: NoReg(), index: NoReg(), scale: 1, disp: 0, bcst: 0, size: ""}
}

// ParseDecorations reads {kN}, {z} and {1toN} after an operand.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func ParseDecorations(s string, op *Operand) {
	for part := range strings.SplitSeq(s, "{") {
		part = strings.TrimSuffix(part, "}")

		switch {
		case part == "z":
			op.zero = true
		case strings.HasPrefix(part, "k"):
			op.mask, _ = strconv.Atoi(part[1:])
		case strings.HasPrefix(part, "1to"):
			op.mem.bcst, _ = strconv.Atoi(part[len("1to"):])
		}
	}
}

// ParseMemOperand parses "SIZE PTR [base+index*scale+disp]{decorations}".
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func ParseMemOperand(s string, op Operand) (Operand, bool) {
	open, closing := strings.Index(s, "["), strings.LastIndex(s, "]")
	if closing < open || strings.Contains(s[:open], ":") {
		return op, false
	}

	op.kind = OpMem
	ParseDecorations(s[closing+1:], &op)

	for f := range strings.FieldsSeq(s[:open]) {
		if v, err := strconv.ParseInt(f, 0, 64); err == nil {
			op.mem.disp += v
		} else if !strings.EqualFold(f, "PTR") {
			op.mem.size = strings.ToUpper(f)
		}
	}

	addr := strings.ReplaceAll(s[open+1:closing], "-", "+-")
	for term := range strings.SplitSeq(addr, "+") {
		if !AddTerm(&op.mem, term) {
			return op, false
		}
	}

	return op, true
}

// AddTerm adds one term of an address (a register, register*scale or a number).
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func AddTerm(m *Mem, term string) bool {
	if term == "" {
		return true
	}

	if v, err := strconv.ParseInt(term, 0, 64); err == nil {
		m.disp += v

		return true
	}

	name, scale, scaled := strings.Cut(term, "*")

	r, ok := ParseReg(name)
	if !ok {
		return false
	}

	if scaled || m.base.num >= 0 {
		m.index = r
		m.scale = 1

		if scaled {
			m.scale, _ = strconv.Atoi(scale)
		}

		return true
	}

	m.base = r

	return true
}

// ParseReg parses a register name of the Intel syntax.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func ParseReg(name string) (Reg, bool) {
	vec := regexp.MustCompile(`^([xyz])mm(\d+)$`)
	if m := vec.FindStringSubmatch(name); m != nil {
		n, _ := strconv.Atoi(m[2])
		bits := map[string]int{"x": XmmBits, "y": YmmBits, "z": ZmmBits}[m[1]]

		return Reg{class: ClassVec, num: n, bits: bits}, true
	}

	classes := map[string]byte{"k": ClassMask, "mm": ClassMMX, "tmm": ClassTile}
	for prefix, class := range classes {
		if n, err := strconv.Atoi(strings.TrimPrefix(name, prefix)); err == nil &&
			strings.HasPrefix(name, prefix) {
			return Reg{class: class, num: n, bits: 0}, true
		}
	}

	if n, bits, ok := GPRNumber(name); ok {
		return Reg{class: ClassGPR, num: n, bits: bits}, true
	}

	return NoReg(), false
}

// The widths of the vector registers in bits.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
const (
	XmmBits = 128
	YmmBits = 256
	ZmmBits = 512
)

// GPRNumber gives the number and width of a general purpose register name.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
//   - 2026-12-19 10:31: quantized matrices, Q1_0, SWAR decoders, var blocks
func GPRNumber(name string) (int, int, bool) {
	var (
		names = [][]string{
			{"rax", "eax", "ax", "al"},
			{"rcx", "ecx", "cx", "cl"},
			{"rdx", "edx", "dx", "dl"},
			{"rbx", "ebx", "bx", "bl"},
			{"rsp", "esp", "sp", "spl"},
			{"rbp", "ebp", "bp", "bpl"},
			{"rsi", "esi", "si", "sil"},
			{"rdi", "edi", "di", "dil"},
		}
		widths = []int{QwordBits, DwordBits, WordBits, ByteBits}
	)

	for n, row := range names {
		for w, s := range row {
			if s == name {
				return n, widths[w], true
			}
		}
	}

	m := regexp.MustCompile(`^r(\d+)([dwb]?)$`).FindStringSubmatch(name)
	if m == nil {
		return 0, 0, false
	}

	n, _ := strconv.Atoi(m[1])
	bits := map[string]int{"": QwordBits, "d": DwordBits, "w": WordBits, "b": ByteBits}[m[2]]

	return n, bits, true
}

// The widths of the general purpose registers in bits.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
const (
	QwordBits = 64
	DwordBits = 32
	WordBits  = 16
)

// SameReg tells whether two registers are views of one physical register.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func SameReg(a, b Reg) bool {
	return a.class == b.class && a.num == b.num
}

// Regs gives the registers that the operand names, with the mask register of a {k}.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func (op Operand) Regs() []Reg {
	var out []Reg

	switch op.kind {
	case OpReg:
		out = append(out, op.reg)
	case OpMem:
		if op.mem.base.num >= 0 {
			out = append(out, op.mem.base)
		}

		if op.mem.index.num >= 0 {
			out = append(out, op.mem.index)
		}
	}

	if op.mask > 0 {
		out = append(out, Reg{class: ClassMask, num: op.mask, bits: 0})
	}

	return out
}
