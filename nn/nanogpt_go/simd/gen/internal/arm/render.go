package arm

import (
	"strconv"
	"strings"
)

// Inst is one instance of a form: the number of the (first) register of each slot,
// and the value of each constant.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
type Inst struct {
	num []int
	imm map[string]int
}

// GoCand is one way to write an instruction for the Go assembler: the mnemonic, the
// order of the operands, whether scalar registers are F registers, and whether a list
// with a lane of one register is written as an element.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
type GoCand struct {
	mnem  string
	order []int
	fp    bool
	elem1 bool
}

// The highest numbers of the registers in an instance.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
const (
	MaxV   = 31
	MaxGPR = 17
	MaxVm  = 15
)

// End is the end of the numbers of the registers and of the values of the constants
// that an instance takes: the lowest or the highest.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
type End int

// The ends of an instance: the registers from V1 counting up and the lowest constants, or
// the registers from V31 counting down and the highest constants.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
const (
	Low End = iota
	High
)

// InstOf gives an instance of the form at the end: the registers from the first (counting
// up) or from the top (counting down), and the constants at their lowest or highest
// value.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func (f *Form) InstOf(end End) Inst {
	inst := Inst{num: make([]int, len(f.slots)), imm: map[string]int{}}

	f.Registers(inst, end)

	for _, p := range f.params {
		if p.imm {
			inst.imm[p.name] = p.lo
			if end == High {
				inst.imm[p.name] = p.hi
			}
		}
	}

	return inst
}

// Registers sets the number of the register of each slot of the instance at the end.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func (f *Form) Registers(inst Inst, end End) {
	var (
		nextV   = 1
		nextR   = 1
		nextLow = 1
	)

	if end == High {
		nextV, nextR, nextLow = MaxV, MaxGPR, MaxVm
	}

	for s, slot := range f.slots {
		n := len(slot.members)

		switch {
		case slot.class != ClassSIMD:
			inst.num[s] = nextR
			nextR += Step(end, 1)
		case end == High && f.LowOnly(s):
			inst.num[s] = nextLow
			nextLow += Step(end, n)
		case end == High:
			inst.num[s] = nextV - n + 1
			nextV -= n + 1
		default:
			inst.num[s] = nextV
			nextV += n + 1
		}
	}
}

// Step gives the step to the next free register after n registers: up by n+1 from the
// lowest end, down by n+1 from the highest.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func Step(end End, n int) int {
	if end == High {
		return -(n + 1)
	}

	return n + 1
}

// LowOnly tells whether the slot is the element of a 16-bit lane, whose register is V0 to
// V15.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func (f *Form) LowOnly(s int) bool {
	op := f.slots[s].op

	return op.kind == Elem && op.size == "H"
}

// GNU gives the instruction of the instance in the syntax of the reference assembler.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func (f *Form) GNU(inst Inst) string {
	parts := make([]string, len(f.ops))
	for i, op := range f.ops {
		parts[i] = f.GNUOp(op, inst)
	}

	return strings.ToLower(f.mnem) + " " + strings.Join(parts, ", ")
}

// GNUOp gives one operand of the instance in the syntax of the reference assembler.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
//   - 2026-12-19 10:31: quantized matrices, Q1_0, SWAR decoders, var blocks
func (f *Form) GNUOp(op Op, inst Inst) string {
	var (
		num = func(k int) string {
			return strconv.Itoa(inst.num[f.SlotOf(op)] + k)
		}
		lower = strings.ToLower
	)

	switch op.kind {
	case Vec:
		return "v" + num(0) + "." + lower(op.arr)
	case Scalar:
		return lower(op.size) + num(0)
	case Elem:
		return "v" + num(0) + "." + lower(op.arr) + "[" + EvalArm(op.index, inst.imm) + "]"
	case Indexed:
		return "v" + num(0) + "[" + EvalArm(op.index, inst.imm) + "]"
	case VecList:
		return f.GNUList(op, inst)
	case Mem:
		return "[x" + num(0) + "]"
	case Imm:
		return "#" + EvalArm(op.expr, inst.imm)
	case GPR:
		return f.GNUGPR(op, inst)
	}

	return ""
}

// GNUList gives a list of registers of the instance in the syntax of the reference
// assembler: {v4.4h, v5.4h}, {v4.h, v5.h}[3].
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func (f *Form) GNUList(op Op, inst Inst) string {
	var (
		first = inst.num[f.SlotOf(op)]
		regs  = make([]string, len(op.members))
	)

	for k := range regs {
		regs[k] = "v" + strconv.Itoa(first+k) + "." + strings.ToLower(Or(op.arr, op.size))
	}

	text := "{" + strings.Join(regs, ", ") + "}"
	if op.index != "" {
		text += "[" + EvalArm(op.index, inst.imm) + "]"
	}

	return text
}

// GNUGPR gives a general register of the instance in the syntax of the reference
// assembler: x3 for a 64-bit register, w3 for a 32-bit one.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func (f *Form) GNUGPR(op Op, inst Inst) string {
	s := f.SlotOf(op)
	if f.slots[s].wide {
		return "x" + strconv.Itoa(inst.num[s])
	}

	return "w" + strconv.Itoa(inst.num[s])
}

// SlotOf gives the slot of the register of an operand.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func (f *Form) SlotOf(op Op) int {
	if len(op.members) == 0 {
		return -1
	}

	for s, slot := range f.slots {
		if slot.members[0] == op.members[0] {
			return s
		}
	}

	return -1
}

// Or gives a, or b when a is empty.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func Or(a, b string) string {
	if a == "" {
		return b
	}

	return a
}

// GoNames gives the text of each register and constant in Go syntax: the registers of
// an instance (V3, F3, R3), or the parameters of the macro.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
type GoNames struct {
	inst  *Inst
	names [][]string
	imm   map[string]string
}

// ConcreteNames gives the Go names of an instance.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func ConcreteNames(inst Inst) GoNames {
	return GoNames{inst: &inst, names: nil, imm: nil}
}

// ParamNames gives the Go names of the parameters of the macro.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func (f *Form) ParamNames() GoNames {
	n := GoNames{inst: nil, names: make([][]string, len(f.slots)), imm: map[string]string{}}
	for s := range f.slots {
		n.names[s] = make([]string, len(f.slots[s].members))
	}

	for _, p := range f.params {
		if p.imm {
			n.imm[p.name] = "(" + p.name + ")"
		} else {
			n.names[p.slot][p.member] = p.name
		}
	}

	return n
}

// Reg gives the Go text of register k of slot s, with the prefix of an instance.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func (n GoNames) Reg(s, k int, prefix string) string {
	if n.inst == nil {
		return n.names[s][k]
	}

	return prefix + strconv.Itoa(n.inst.num[s]+k)
}

// Expr gives the Go text of a lane or constant expression.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func (n GoNames) Expr(expr string) string {
	if n.inst != nil {
		return EvalArm(expr, n.inst.imm)
	}

	return NameRe.ReplaceAllStringFunc(expr, func(name string) string {
		if t, ok := n.imm[name]; ok {
			return t
		}

		return name
	})
}

// Index gives the Go text of a lane: a number, or the bare name of a parameter, since the
// Go assembler takes no expression in a lane.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func (n GoNames) Index(expr string) string {
	if n.inst != nil {
		return EvalArm(expr, n.inst.imm)
	}

	if _, ok := n.imm[expr]; ok {
		return expr
	}

	return n.Expr(expr)
}

// GoLine gives the instruction in Go syntax with the candidate and the names.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func (f *Form) GoLine(c GoCand, n GoNames) string {
	parts := make([]string, len(c.order))
	for i, at := range c.order {
		parts[i] = f.GoOp(f.ops[at], c, n)
	}

	return c.mnem + " " + strings.Join(parts, ", ")
}

// GoOp gives one operand in Go syntax.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func (f *Form) GoOp(op Op, c GoCand, n GoNames) string {
	s := f.SlotOf(op)

	switch op.kind {
	case Vec:
		return n.Reg(s, 0, "V") + "." + GoArr(op.arr)
	case Scalar:
		if c.fp {
			return n.Reg(s, 0, "F")
		}

		return n.Reg(s, 0, "V")
	case Elem:
		return n.Reg(s, 0, "V") + "." + op.size + "[" + n.Index(op.index) + "]"
	case Indexed:
		return n.Reg(s, 0, "V") + "[" + n.Index(op.index) + "]"
	case VecList:
		return f.GoList(op, s, c, n)
	case Mem:
		return "(" + n.Reg(s, 0, "R") + ")"
	case Imm:
		return "$" + n.Expr(op.expr)
	case GPR:
		return n.Reg(s, 0, "R")
	}

	return ""
}

// GoList gives a list of registers in Go syntax: [V1.H4, V2.H4], [V1.H, V2.H][3], or
// V1.H[3] for one register with a lane.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func (f *Form) GoList(op Op, s int, c GoCand, n GoNames) string {
	lane := ""
	if op.index != "" {
		lane = "[" + n.Index(op.index) + "]"
	}

	if c.elem1 && len(op.members) == 1 && lane != "" {
		return n.Reg(s, 0, "V") + "." + op.size + lane
	}

	regs := make([]string, len(op.members))
	for k := range regs {
		suffix := op.size
		if op.arr != "" {
			suffix = GoArr(op.arr)
		}

		regs[k] = n.Reg(s, k, "V") + "." + suffix
	}

	return "[" + strings.Join(regs, ", ") + "]" + lane
}

// GoArr gives the Go arrangement of an Arm arrangement: 4S gives S4, 16B gives B16.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func GoArr(arr string) string {
	if arr == "" {
		return ""
	}

	return arr[len(arr)-1:] + arr[:len(arr)-1]
}

// EvalArm gives the value of a lane or constant expression with the values of the
// constants: "n", "0", "(n<<1)".
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func EvalArm(expr string, imm map[string]int) string {
	e := strings.TrimSpace(expr)
	for strings.HasPrefix(e, "(") && strings.HasSuffix(e, ")") {
		e = strings.TrimSpace(e[1 : len(e)-1])
	}

	if a, b, ok := strings.Cut(e, "<<"); ok {
		x, _ := strconv.Atoi(EvalArm(a, imm))
		y, _ := strconv.Atoi(EvalArm(b, imm))

		return strconv.Itoa(x << y)
	}

	if v, ok := imm[e]; ok {
		return strconv.Itoa(v)
	}

	return e
}

// GoCands gives the candidate Go forms of the instruction of the form, the most likely
// first.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func (f *Form) GoCands() []GoCand {
	var (
		n      = len(f.ops)
		orders = [][]int{Reversed(n), Identity(n), RotateLeft(n)}
		out    []GoCand
		seen   = map[string]bool{}
	)

	for _, m := range f.GoMnems() {
		for _, fp := range []bool{false, true} {
			for _, elem1 := range []bool{false, true} {
				for _, o := range orders {
					c := GoCand{mnem: m, order: o, fp: fp, elem1: elem1}

					key := f.GoLine(c, ConcreteNames(f.InstOf(Low)))
					if !seen[key] {
						seen[key] = true

						out = append(out, c)
					}
				}
			}
		}
	}

	return out
}

// The Go mnemonics that are aliases of more than one Arm instruction.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
const (
	GoVMOV  = "VMOV"
	GoVDUP  = "VDUP"
	GoVNOT  = "VNOT"
	GoFMOVQ = "FMOVQ"
	GoFMOVD = "FMOVD"
	GoFMOVS = "FMOVS"
)

// GoAliases gives other Go mnemonics of some Arm instructions.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func GoAliases() map[string][]string {
	return map[string][]string{
		"DUP":  {GoVDUP, GoVMOV},
		"INS":  {GoVMOV, "VINS"},
		"UMOV": {GoVMOV, "VUMOV"},
		"SMOV": {"VSMOV", GoVMOV},
		"MOV":  {GoVMOV, "VORR", GoVDUP},
		"MVN":  {GoVNOT},
		"NOT":  {GoVNOT},
		"MOVI": {"VMOVI"},
		"LDR":  {GoFMOVQ, GoFMOVD, GoFMOVS},
		"STR":  {GoFMOVQ, GoFMOVD, GoFMOVS},
		"FMOV": {GoFMOVD, GoFMOVS, "FMOVH", GoVMOV},
	}
}

// GoMnems gives the candidate Go mnemonics of the instruction: V and the Arm mnemonic,
// the Arm mnemonic, with the size of a scalar (FADDS), and the aliases.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func (f *Form) GoMnems() []string {
	out := []string{"V" + f.mnem, f.mnem}

	for _, op := range f.ops {
		if op.kind == Scalar {
			out = append(out, f.mnem+op.size)

			break
		}
	}

	return append(out, GoAliases()[f.mnem]...)
}

// Reversed gives n-1, ..., 0.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func Reversed(n int) []int {
	out := make([]int, n)
	for i := range n {
		out[i] = n - 1 - i
	}

	return out
}

// Identity gives 0, ..., n-1.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func Identity(n int) []int {
	out := make([]int, n)
	for i := range n {
		out[i] = i
	}

	return out
}

// RotateLeft gives 1, ..., n-1, 0: the destination last, the sources in their order.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func RotateLeft(n int) []int {
	out := make([]int, n)
	for i := range n {
		out[i] = (i + 1) % n
	}

	return out
}
