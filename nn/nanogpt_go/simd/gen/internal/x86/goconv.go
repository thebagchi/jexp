package x86

import (
	"slices"
	"strconv"
	"strings"
)

// The operand orders of a Go instruction: the Intel operands reversed (the usual Go
// order, an immediate first), reversed with the immediate last (CMPPS and its kind), and
// the Intel order.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
const (
	OrderRev = iota
	OrderRevImmLast
	OrderIntel
	OrderCount
)

// Cand is a way to write an Intel instruction in Go: the Go mnemonic and the order.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
type Cand struct {
	mnem  string
	order int
}

// Binder gives the Go text of the operands of an instruction: concrete registers for a
// check, or the parameter names of a macro.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
type Binder interface {
	Reg(r Reg) string
	Mem(m Mem) string
	Imm(v int64) string
	Round(r string) string
}

// Concrete is the Binder of the registers themselves.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
type Concrete struct{}

// Reg gives the Go name of the register.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func (Concrete) Reg(r Reg) string {
	return GoReg(r)
}

// Mem gives the Go syntax of the memory operand.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func (Concrete) Mem(m Mem) string {
	return GoMem(m, GoReg(m.base))
}

// Imm gives the Go syntax of the immediate.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func (Concrete) Imm(v int64) string {
	return "$" + strconv.FormatInt(v, 10)
}

// Round gives the Go suffix of a rounding operand.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func (Concrete) Round(r string) string {
	return GoRound(r)
}

// GoRound gives the Go suffix of a rounding operand: rn-sae is RN_SAE.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func GoRound(r string) string {
	return strings.ToUpper(strings.ReplaceAll(r, "-", "_"))
}

// GoReg gives the Go name of a register.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func GoReg(r Reg) string {
	gprs := []string{"AX", "CX", "DX", "BX", "SP", "BP", "SI", "DI"}

	switch r.class {
	case ClassVec:
		prefix := map[int]string{XmmBits: "X", YmmBits: "Y", ZmmBits: "Z"}[r.bits]

		return prefix + strconv.Itoa(r.num)
	case ClassMask:
		return "K" + strconv.Itoa(r.num)
	case ClassMMX:
		return "M" + strconv.Itoa(r.num)
	case ClassGPR:
		if r.bits == ByteBits {
			return GoByteReg(r.num)
		}

		if r.num < len(gprs) {
			return gprs[r.num]
		}

		return "R" + strconv.Itoa(r.num)
	}

	return "?"
}

// GoByteReg gives the Go name of the low byte of a general purpose register.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func GoByteReg(n int) string {
	names := []string{"AL", "CL", "DL", "BL", "SPB", "BPB", "SIB", "DIB"}
	if n < len(names) {
		return names[n]
	}

	return "R" + strconv.Itoa(n) + "B"
}

// GoMem gives the Go syntax of a memory operand with the base written as base:
// disp(base)(index*scale).
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func GoMem(m Mem, base string) string {
	var b strings.Builder

	if m.disp != 0 {
		b.WriteString(strconv.FormatInt(m.disp, 10))
	}

	b.WriteString("(" + base + ")")

	if m.index.num >= 0 {
		b.WriteString("(" + GoReg(m.index) + "*" + strconv.Itoa(m.scale) + ")")
	}

	return b.String()
}

// RenderGo writes the instruction in Go syntax with the candidate and the binder.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func RenderGo(ins Ins, c Cand, b Binder) string {
	o := GoOpsOf(ins, b)

	var (
		ops  = o.Order(c.order)
		mnem = strings.Join(append([]string{c.mnem}, o.suffix...), ".")
	)

	if len(ops) == 0 {
		return mnem
	}

	return mnem + " " + strings.Join(ops, ", ")
}

// GoOps are the Go operands of an instruction in Intel order: the operands, the suffixes
// of the mnemonic, the mask register and the index of the operand it masks (-1 for
// none), and whether the last operand is an immediate.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
type GoOps struct {
	ops      []string
	suffix   []string
	mask     string
	maskAt   int
	immAtEnd bool
}

// GoOpsOf gives the Go operands of the instruction with the binder.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func GoOpsOf(ins Ins, b Binder) GoOps {
	var (
		o    = GoOps{ops: nil, suffix: nil, mask: "", maskAt: -1, immAtEnd: false}
		zero = false
	)

	for _, op := range ins.ops {
		o.Add(op, b)

		if op.kind != OpRound {
			o.immAtEnd = op.kind == OpImm
		}

		if op.mask > 0 {
			o.mask = b.Reg(Reg{class: ClassMask, num: op.mask, bits: 0})
			o.maskAt = len(o.ops) - 1
		}

		zero = zero || op.zero
	}

	if zero {
		o.suffix = append(o.suffix, "Z")
	}

	return o
}

// Add adds the Go operand or the suffix of an operand.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func (o *GoOps) Add(op Operand, b Binder) {
	switch op.kind {
	case OpReg:
		o.ops = append(o.ops, b.Reg(op.reg))
	case OpMem:
		o.ops = append(o.ops, b.Mem(op.mem))

		if op.mem.bcst > 0 {
			o.suffix = append(o.suffix, "BCST")
		}
	case OpImm:
		o.ops = append(o.ops, b.Imm(op.imm))
	case OpRound:
		o.suffix = append(o.suffix, b.Round(op.round))
	}
}

// Order puts the Go operands in the order of the candidate, with the mask register just
// before the operand that it masks.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func (o *GoOps) Order(order int) []string {
	if order == OrderIntel {
		return o.ops
	}

	var (
		n   = len(o.ops)
		out = make([]string, 0, n+1)
	)

	for i := n - 1; i >= 0; i-- {
		if i == o.maskAt {
			out = append(out, o.mask)
		}

		out = append(out, o.ops[i])
	}

	if order == OrderRevImmLast && o.immAtEnd && n > 0 {
		out = append(out[1:], out[0])
	}

	return out
}

// GoNames gives the Go mnemonics to try for an Intel mnemonic: those of the table, and
// the mnemonic in capitals, alone and with a size letter, when the assembler knows it.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
//   - 2026-12-18 00:17: Fix the SIMD generator and remove the Intel and Arm descriptions
func GoNames(mnem string, table map[string][]string, known map[string]bool) []string {
	var out []string

	add := func(name string) {
		if known[name] && !slices.Contains(out, name) {
			out = append(out, name)
		}
	}

	for _, name := range table[mnem] {
		add(name)
	}

	for _, name := range table[ConditionAlias(mnem)] {
		add(name)
	}

	// The Go assembler has no MOVD for amd64: MOVL moves 32 bits to and from an X register.
	if mnem == "movd" {
		add("MOVL")
	}

	up := strings.ToUpper(mnem)
	add(up)

	for _, size := range []string{"L", "Q", "W", "B"} {
		add(up + size)
	}

	return out
}

// Cands gives the candidates of an Intel instruction.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func Cands(ins Ins, table map[string][]string, known map[string]bool) []Cand {
	var (
		names = GoNames(ins.mnem, table, known)
		out   = make([]Cand, 0, len(names)*OrderCount)
	)

	for _, name := range names {
		for order := range OrderCount {
			out = append(out, Cand{mnem: name, order: order})
		}
	}

	return out
}

// ConditionAlias gives the spelling that objdump uses for a conditional mnemonic of the
// compiler (setc is setb, setnb is setae), so that the table finds its Go name.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func ConditionAlias(mnem string) string {
	aliases := map[string]string{
		"c": "b", "nc": "ae", "nb": "ae", "nae": "b", "z": "e", "nz": "ne",
		"na": "be", "nbe": "a", "nge": "l", "nl": "ge", "ng": "le", "nle": "g",
		"pe": "p", "po": "np",
	}

	for _, prefix := range []string{"set", "cmov", "j"} {
		if cond, ok := strings.CutPrefix(mnem, prefix); ok {
			if a, ok := aliases[cond]; ok {
				return prefix + a
			}
		}
	}

	return mnem
}
