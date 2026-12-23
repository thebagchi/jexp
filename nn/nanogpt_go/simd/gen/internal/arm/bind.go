package arm

import (
	"regexp"
	"slices"
	"strconv"
	"strings"
)

// Slot is a register of the instruction, or a list of registers: the keys of its
// registers, its class (ArmClassSIMD, ArmClassGPR, ArmClassMem), the first operand that
// names it, and for a general register whether it is a 64-bit X register.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
type Slot struct {
	members []string
	class   byte
	op      Op
	wide    bool
}

// Param is one parameter of a macro: its name, and the slot and the register in the
// slot that it names, or the parameter of the intrinsic of a constant.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
type Param struct {
	name   string
	slot   int
	member int
	imm    bool
	lo     int
	hi     int
	note   string
}

// Form is an intrinsic with one instruction whose registers are bound to the
// parameters: the mnemonic, the operands, the slots, the slot of the result (-1 for
// none), the parameter of the intrinsic that gets the result (-1 for none), and the
// parameters of the macro.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
type Form struct {
	in     *In
	mnem   string
	ops    []Op
	slots  []Slot
	result int
	tied   int
	params []Param
}

// CTypeRe matches a C type of NEON: the lane bits, the lanes and the registers.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
var (
	CTypeRe = regexp.MustCompile(
		`(?:u?int|float|poly|bfloat|mfloat)(\d+)(?:x(\d+))?(?:x(\d+))?_t`,
	)
)

// The widths of the elements and registers of the operands, in bits: B, H, S, D and Q.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
const (
	BBits = 8
	HBits = 16
	SBits = 32
	DBits = 64
	QBits = 128
)

// FormOf binds the registers of the one instruction of the intrinsic to its
// parameters, or tells why it cannot.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
//   - 2026-12-19 10:31: quantized matrices, Q1_0, SWAR decoders, var blocks
func FormOf(in *In) (*Form, string) {
	if len(in.instrs) != 1 {
		return nil, strconv.Itoa(len(in.instrs)) + " instructions"
	}

	ins := in.instrs[0]
	if ins.mnem == "NOP" {
		ins = CopyOf(in)
	}

	ops, err := ParseArmOps(ins.ops)
	if err != nil {
		return nil, err.Error()
	}

	ops = DropZeroFraction(ins.mnem, ops)

	var (
		f = &Form{
			in:     in,
			mnem:   ins.mnem,
			ops:    ops,
			slots:  nil,
			result: -1,
			tied:   -1,
			params: nil,
		}
		keys = f.BindSlots()
	)

	owner, why := f.Bind(keys)
	if why != "" {
		return nil, why
	}

	if why := f.CheckTypes(owner); why != "" {
		return nil, why
	}

	f.BindParams(owner)

	return f, ""
}

// CopyOf gives the instruction of a cast that takes none (the data gives NOP): a copy
// of the register, so that the macro has its result in a register of its own.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func CopyOf(in *In) Instr {
	arr := "8B"
	if RegBits(in.ret) == QBits {
		arr = "16B"
	}

	for i := range in.args {
		in.args[i].reg = "Vn." + arr
	}

	in.results = []Result{{reg: "Vd." + arr, what: "result"}}

	return Instr{mnem: "MOV", ops: "Vd." + arr + ",Vn." + arr}
}

// BindSlots makes the slots of the operands and gives the slot of each register key.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func (f *Form) BindSlots() map[string]int {
	keys := map[string]int{}

	for _, op := range f.ops {
		if op.kind == Imm || len(op.members) == 0 {
			continue
		}

		if _, seen := keys[op.members[0]]; seen {
			continue
		}

		class := byte(ClassSIMD)

		switch op.kind {
		case Mem:
			class = ClassMem
		case GPR:
			class = ClassGPR
		}

		for _, k := range op.members {
			keys[k] = len(f.slots)
		}

		f.slots = append(f.slots, Slot{
			members: op.members, class: class, op: op, wide: op.gpr == "X",
		})
	}

	return keys
}

// Bind finds the slot of the result and the parameter of the intrinsic that each slot
// holds (-1 for none), or tells why it cannot.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func (f *Form) Bind(keys map[string]int) ([]int, string) {
	if why := f.BindResult(keys); why != "" {
		return nil, why
	}

	owner := make([]int, len(f.slots))
	for i := range owner {
		owner[i] = -1
	}

	var pending []int

	for i, a := range f.in.args {
		if a.imm {
			if why := f.CheckImm(a); why != "" {
				return nil, why
			}

			continue
		}

		s, ok := keys[ArgKey(a)]
		if !ok || a.reg == "" {
			pending = append(pending, i)

			continue
		}

		if owner[s] >= 0 {
			return nil, "two parameters in one register"
		}

		owner[s] = i
	}

	return owner, f.BindPending(owner, pending)
}

// CheckImm tells why a constant parameter cannot be bound: a constant of more than one
// value that no operand names.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func (f *Form) CheckImm(a Arg) string {
	if a.lo != a.hi && !f.Names(a.name) {
		return "constant " + a.name + " not in the operands"
	}

	return ""
}

// ArgKey gives the key of the register that the data gives a parameter: "Mn" for the
// address of a pointer.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func ArgKey(a Arg) string {
	if strings.Contains(a.ctype, "*") {
		return "M" + strings.TrimPrefix(a.reg, "X")
	}

	return KeyOf(a.reg)
}

// ArgClass gives the class of the slot of a parameter: the address of a pointer, or a
// SIMD register.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func ArgClass(a Arg) byte {
	if strings.Contains(a.ctype, "*") {
		return ClassMem
	}

	return ClassSIMD
}

// BindResult finds the slot of the result.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func (f *Form) BindResult(keys map[string]int) string {
	for _, r := range f.in.results {
		if r.reg == "void" {
			continue
		}

		s, ok := keys[KeyOf(r.reg)]
		if !ok {
			return "result register " + r.reg + " not in the operands"
		}

		if f.result >= 0 && f.result != s {
			return "result in two registers"
		}

		f.result = s
	}

	return ""
}

// BindPending binds the parameters that the data gives no register to the free slots of
// their class, in the order of the operands, and tells why it cannot.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func (f *Form) BindPending(owner, pending []int) string {
	for _, i := range pending {
		free := f.FreeSlot(owner, ArgClass(f.in.args[i]))
		if free < 0 {
			return "no register for " + f.in.args[i].name
		}

		owner[free] = i
	}

	if why := f.Unbound(owner); why != "" {
		return why
	}

	if f.result >= 0 {
		f.tied = owner[f.result]
	}

	return ""
}

// FreeSlot gives the first slot of the class that holds no parameter and not the result,
// or -1.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func (f *Form) FreeSlot(owner []int, class byte) int {
	for s := range f.slots {
		if owner[s] < 0 && s != f.result && f.slots[s].class == class {
			return s
		}
	}

	return -1
}

// Unbound tells why a slot holds no parameter and not the result, or gives "".
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func (f *Form) Unbound(owner []int) string {
	for s := range f.slots {
		if owner[s] < 0 && s != f.result {
			return "register " + f.slots[s].members[0] + " of no parameter"
		}
	}

	return ""
}

// Names tells whether a lane or constant of the operands names the parameter.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func (f *Form) Names(name string) bool {
	for _, op := range f.ops {
		if slices.Contains(Names(op.expr), name) ||
			slices.Contains(Names(op.index), name) {
			return true
		}
	}

	return false
}

// CheckTypes tells why the C type of a parameter or of the result does not fit its
// register, or gives "".
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func (f *Form) CheckTypes(owner []int) string {
	for s, a := range owner {
		// The parameter that gets the result may be its low half (vaddhn_high).
		if a >= 0 && s != f.result {
			if why := f.CheckType(f.in.args[a].ctype, s); why != "" {
				return f.in.args[a].name + ": " + why
			}
		}
	}

	if f.result >= 0 {
		return f.CheckType(f.in.ret, f.result)
	}

	return ""
}

// CheckType tells why the C type does not fit the slot, or gives "". It also makes a
// general register wide for a 64-bit type.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func (f *Form) CheckType(ctype string, s int) string {
	slot := &f.slots[s]

	if strings.Contains(ctype, "*") {
		return ""
	}

	m := CTypeRe.FindStringSubmatch(ctype)
	if m == nil {
		return ""
	}

	var (
		lane, _  = strconv.Atoi(m[1])
		lanes    = Atoi1(m[2])
		regs     = Atoi1(m[3])
		bits     = lane * lanes
		opBits   = OpBits(slot.op)
		multiple = regs > 1
	)

	if slot.class == ClassGPR {
		slot.wide = slot.wide || bits == DBits

		return ""
	}

	if multiple && len(slot.members) != regs {
		return "the type has " + m[3] + " registers"
	}

	// An instruction may read part of a parameter (FMLAL Vn.2H of a float16x4_t).
	if opBits > bits {
		return ctype + " in " + strconv.Itoa(opBits) + " bits"
	}

	return ""
}

// Atoi1 gives the number of s, or 1 when s is empty.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func Atoi1(s string) int {
	if s == "" {
		return 1
	}

	n, _ := strconv.Atoi(s)

	return n
}

// RegBits gives the bits of one register of the C type, or 0.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func RegBits(ctype string) int {
	m := CTypeRe.FindStringSubmatch(ctype)
	if m == nil {
		return 0
	}

	lane, _ := strconv.Atoi(m[1])

	return lane * Atoi1(m[2])
}

// OpBits gives the bits of one register of the operand, or 0 when the operand does
// not tell (an element, a vector with an index).
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func OpBits(op Op) int {
	switch op.kind {
	case Vec, VecList:
		if op.arr == "" {
			return 0
		}

		return Atoi1(op.arr[:len(op.arr)-1]) * SizeBits(op.arr[len(op.arr)-1:])
	case Scalar:
		return SizeBits(op.size)
	}

	return 0
}

// SizeBits gives the bits of an element size letter: B 8, H 16, S 32, D 64, Q 128.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func SizeBits(size string) int {
	sizes := map[string]int{
		"B": BBits,
		"H": HBits,
		"S": SBits,
		"D": DBits,
		"Q": QBits,
	}

	return sizes[strings.ToUpper(size)]
}

// BindParams makes the parameters of the macro: the result unless a parameter of the
// intrinsic gets it, then the parameters of the intrinsic in their order. A list has a
// parameter for each register.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func (f *Form) BindParams(owner []int) {
	slotOf := map[int]int{}

	for s, a := range owner {
		if a >= 0 {
			slotOf[a] = s
		}
	}

	if f.result >= 0 && f.tied < 0 {
		f.AddSlot("result", f.result, "it gets the result")
	}

	for i, a := range f.in.args {
		if a.imm {
			f.params = append(f.params, Param{
				name:   a.name,
				slot:   -1,
				member: 0,
				imm:    true,
				lo:     a.lo,
				hi:     a.hi,
				note:   "",
			})

			continue
		}

		note := ""
		if i == f.tied {
			note = "it gets the result"
		}

		f.AddSlot(a.name, slotOf[i], note)
	}
}

// AddSlot adds the parameters of the registers of a slot: name, or name0, name1, ... for
// a list.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func (f *Form) AddSlot(name string, s int, note string) {
	members := f.slots[s].members
	for k := range members {
		n := name
		if len(members) > 1 {
			n += strconv.Itoa(k)
		}

		f.params = append(f.params, Param{
			name: n, slot: s, member: k, imm: false, lo: 0, hi: 0, note: note,
		})
	}
}
