package arm

// Ctype gives the C type of the argument.
func (a Arg) Ctype() string {
	return a.ctype
}

// Name gives the name of the argument.
func (a Arg) Name() string {
	return a.name
}

// Lo gives the lowest value of a constant argument.
func (a Arg) Lo() int {
	return a.lo
}

// Hi gives the highest value of a constant argument.
func (a Arg) Hi() int {
	return a.hi
}

// Imm gives whether the argument is a constant.
func (a Arg) Imm() bool {
	return a.imm
}

// Ret gives the C type of the result of the intrinsic.
func (in *In) Ret() string {
	return in.ret
}

// Args gives the arguments of the intrinsic.
func (in *In) Args() []Arg {
	return in.args
}

// Desc gives the description of the intrinsic.
func (in *In) Desc() string {
	return in.desc
}

// Op gives the id of the operation of the intrinsic.
func (in *In) Op() string {
	return in.op
}

// In gives the intrinsic of the form.
func (f *Form) In() *In {
	return f.in
}

// Mnem gives the mnemonic of the instruction.
func (f *Form) Mnem() string {
	return f.mnem
}

// Ops gives the operands of the instruction.
func (f *Form) Ops() []Op {
	return f.ops
}

// Slots gives the register slots of the operands (BindSlots makes them).
func (f *Form) Slots() []Slot {
	return f.slots
}

// Result gives the slot of the result, or -1.
func (f *Form) Result() int {
	return f.result
}

// Params gives the parameters of the macro.
func (f *Form) Params() []Param {
	return f.params
}

// Kind gives the kind of the operand.
func (op Op) Kind() int {
	return op.kind
}

// Members gives the register keys of the operand.
func (op Op) Members() []string {
	return op.members
}

// Arr gives the arrangement of the operand.
func (op Op) Arr() string {
	return op.arr
}

// Size gives the element size of the operand.
func (op Op) Size() string {
	return op.size
}

// Index gives the lane index of the operand.
func (op Op) Index() string {
	return op.index
}

// Expr gives the expression of a constant operand.
func (op Op) Expr() string {
	return op.expr
}

// Name gives the name of the parameter.
func (p Param) Name() string {
	return p.name
}

// Slot gives the slot of the parameter.
func (p Param) Slot() int {
	return p.slot
}

// Imm gives whether the parameter is a constant.
func (p Param) Imm() bool {
	return p.imm
}

// Members gives the register keys of the slot.
func (s Slot) Members() []string {
	return s.members
}

// Class gives the register class of the slot.
func (s Slot) Class() byte {
	return s.class
}

// Op gives the operand of the slot.
func (s Slot) Op() Op {
	return s.op
}

// Wide gives whether the slot is a 64-bit general register.
func (s Slot) Wide() bool {
	return s.wide
}

// SetMnem sets the mnemonic of the instruction.
func (f *Form) SetMnem(mnem string) {
	f.mnem = mnem
}
