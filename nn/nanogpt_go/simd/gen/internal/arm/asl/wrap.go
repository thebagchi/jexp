package asl

import (
	"fmt"
	"slices"
	"sort"
	"strconv"
	"strings"

	"github.com/thebagchi/jexp/nn/nanogpt_go/simd/gen/internal/arm"
)

// The addresses of the memory of the pointer parameters of a wrapper, one block each;
// the operation of a move, the mnemonic MOV, and the name of the result of a wrapper.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
const (
	ArmMemBase  = 0x10000
	ArmMemBlock = 0x10000
	ArmMoveOp   = "Move"
	ArmMOV      = "MOV"
	ArmRetName  = "ret"
)

// The operations that the wrappers treat apart: the id of the intrinsics without one, and
// by Go name the shifts by a register and by a constant, INS and DUP of an element, the
// loads and stores of several and of single structures, the reductions across the lanes,
// UMOV and SMOV, the loads and stores of a register, and CRC32.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
const (
	ArmOpNoneID    = arm.OpIDPrefix + "00015"
	ArmOpShiftReg  = "NeonOp00038"
	ArmOpShiftImm  = "NeonOp00041"
	ArmOpIns       = "NeonOp00073"
	ArmOpDup       = "NeonOp00074"
	ArmOpMultiple  = "NeonOp00076"
	ArmOpSingle    = "NeonOp00077"
	ArmOpReduce    = "NeonOp00084"
	ArmOpReduceNum = "NeonOp00085"
	ArmOpUMov      = "NeonOp00092"
	ArmOpSMov      = "NeonOp00093"
	ArmOpLoadStore = "NeonOp00095"
	ArmOpCRC       = "NeonOp00107"
)

// ArmRegs is the number of vector registers.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
const (
	ArmRegs = 32
)

// ArmWrap is the Go equivalent of one intrinsic: a wrapper that loads the arguments into
// the registers of the instruction, runs the Go of its operation with the decode, and
// reads the result back.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
type ArmWrap struct {
	form    *arm.Form
	name    string
	feature string
	code    string
}

// ArmWrapper builds the wrapper of one form.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
type ArmWrapper struct {
	f      *arm.Form
	op     string
	fields map[string]Free
	reg    []int
	dec    map[string]string
	lines  []string
	why    string
}

// ArmOpOf gives the Go operation of a form: its own, the one of the intrinsics with the
// same instruction and kinds of operands, or a move for a cast.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func ArmOpOf(f *arm.Form, byInstr map[string]string) string {
	if op := ArmAcrossOp(f); op != "" {
		return op
	}

	if ArmHasOp(f) {
		return ArmFixOp(f, ArmOpGoName(f.In().Op()))
	}

	if f.Mnem() == ArmMOV && len(f.Ops()) == 2 && f.Ops()[0].Kind() == arm.Vec &&
		f.Ops()[1].Kind() == arm.Vec {
		return ArmMoveOp
	}

	if op, ok := byInstr[ArmInstrKey(f)]; ok {
		return op
	}

	return ArmAliasOp(f, byInstr)
}

// ArmHasOp tells whether the Arm data gives the form an operation of its own.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func ArmHasOp(f *arm.Form) bool {
	return strings.HasPrefix(f.In().Op(), arm.OpIDPrefix) && f.In().Op() != ArmOpNoneID
}

// ArmAliasOp gives the operation of MOV as an alias of INS, UMOV or DUP, by its operands,
// or "".
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func ArmAliasOp(f *arm.Form, byInstr map[string]string) string {
	if f.Mnem() != ArmMOV {
		return ""
	}

	for _, alias := range []string{"INS", "UMOV", "DUP"} {
		key := alias + strings.TrimPrefix(ArmInstrKey(f), f.Mnem())
		if op, ok := byInstr[key]; ok {
			return op
		}
	}

	return ""
}

// ArmAcrossOp gives the reduction of a pairwise instruction that the Arm data gives an
// intrinsic across more than two lanes (vmaxv_f16 as FMAXP Hd, Vn.4H), or "".
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func ArmAcrossOp(f *arm.Form) string {
	ops := map[string]string{
		"FMAXP": ArmOpReduce, "FMINP": ArmOpReduce, "FMAXNMP": ArmOpReduceNum,
		"FMINNMP": ArmOpReduceNum,
	}

	op, ok := ops[f.Mnem()]
	if !ok || len(f.Ops()) != 2 || f.Ops()[0].Kind() != arm.Scalar ||
		f.Ops()[1].Kind() != arm.Vec ||
		arm.Atoi1(f.Ops()[1].Arr()[:len(f.Ops()[1].Arr())-1]) <= 2 {
		return ""
	}

	f.SetMnem(strings.TrimSuffix(f.Mnem(), "P") + "V")

	return op
}

// ArmFixOp gives the operation that the form needs when the Arm data gives the one of a
// related form: a load or store of one lane is a single-structure access, SQSHL and UQSHL
// of a constant are not the shifts by a register.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func ArmFixOp(f *arm.Form, op string) string {
	for _, o := range f.Ops() {
		switch {
		case op == ArmOpMultiple && o.Kind() == arm.VecList && o.Index() != "":
			return ArmOpSingle
		case op == ArmOpShiftReg && o.Kind() == arm.Imm:
			return ArmOpShiftImm
		}
	}

	return op
}

// ArmInstrKey gives the key of the instruction of a form: the mnemonic and the kinds of
// its operands.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func ArmInstrKey(f *arm.Form) string {
	var b strings.Builder

	b.WriteString(f.Mnem())

	for _, op := range f.Ops() {
		b.WriteString(" " + strconv.Itoa(op.Kind()))
	}

	return b.String()
}

// ArmOpsByInstr gives the operation of each instruction key, from the forms that have one.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func ArmOpsByInstr(forms []*arm.Form) map[string]string {
	count := map[string]map[string]int{}

	for _, f := range forms {
		if !ArmHasOp(f) {
			continue
		}

		k := ArmInstrKey(f)
		if count[k] == nil {
			count[k] = map[string]int{}
		}

		count[k][ArmOpGoName(f.In().Op())]++
	}

	out := map[string]string{}

	for k, ops := range count {
		out[k] = ArmMostOp(ops)
	}

	return out
}

// ArmMostOp gives the operation of the largest count, the first by name of a tie.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func ArmMostOp(ops map[string]int) string {
	best := ""

	for op, n := range ops {
		if best == "" || n > ops[best] || n == ops[best] && op < best {
			best = op
		}
	}

	return best
}

// NewArmWrapper gives the builder of the wrapper of a form with its operation, whose
// decode fields are fields.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func NewArmWrapper(f *arm.Form, op string, fields map[string]Free) *ArmWrapper {
	w := &ArmWrapper{
		f: f, op: op, fields: fields, reg: make([]int, 0, len(f.Slots())),
		dec: map[string]string{}, lines: nil, why: "",
	}

	// One numbering for all the registers: a general register that the operation reads as
	// a vector register (DUP and INS of a general register) gets a vector of its own.
	next := 0

	for _, s := range f.Slots() {
		w.reg = append(w.reg, next)
		next += len(s.Members())
	}

	return w
}

// Wrap gives the Go function of the wrapper, or why there is none.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func (w *ArmWrapper) Wrap(name, doc string) (string, string) {
	params, result, why := w.Signature()
	if why != "" {
		return "", why
	}

	for _, s := range w.f.Slots() {
		if s.Class() == arm.ClassGPR && !w.ReadsGPR() {
			return "", "general register of " + w.op
		}
	}

	w.lines = []string{"s := NewArmState()"}
	w.Load()

	if w.op == ArmMoveOp {
		w.lines = append(w.lines, fmt.Sprintf("s.SetV(%d, s.V(%d))", w.reg[0], w.reg[1]))
	} else {
		w.Decode()

		if w.why != "" {
			return "", w.why
		}

		w.lines = append(w.lines, w.op+"(s, "+w.DecodeLit()+")")
	}

	w.Store()
	w.Return()

	if w.why != "" {
		return "", w.why
	}

	var b strings.Builder

	fmt.Fprintf(&b, "%s\nfunc %s(%s) %s {\n", doc, name, params, result)

	for _, l := range w.lines {
		b.WriteString("\t" + l + "\n")
	}

	b.WriteString("}\n")

	return b.String(), ""
}

// Signature gives the parameters and the result of the Go function.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func (w *ArmWrapper) Signature() (string, string, string) {
	ps := make([]string, 0, len(w.f.In().Args()))

	for _, a := range w.f.In().Args() {
		t, ok := ArmGoTypeOf(a.Ctype())
		if !ok {
			return "", "", "no Go type for " + a.Ctype()
		}

		ps = append(ps, GoName(a.Name())+" "+t.name)
	}

	if w.f.In().Ret() == TypeVoid {
		return strings.Join(ps, ", "), "", ""
	}

	t, ok := ArmGoTypeOf(w.f.In().Ret())
	if !ok {
		return "", "", "no Go type for " + w.f.In().Ret()
	}

	return strings.Join(ps, ", "), t.name, ""
}

// SlotOfArg gives the slot of a parameter of the intrinsic that is a register, or -1.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func (w *ArmWrapper) SlotOfArg(name string) int {
	for _, p := range w.f.Params() {
		if !p.Imm() && (p.Name() == name || p.Name() == name+"0") && p.Slot() >= 0 {
			return p.Slot()
		}
	}

	return -1
}

// LaneOf gives the parameter or the number of the lane of an element operand.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func LaneOf(op arm.Op) string {
	return op.Index()
}

// Load gives the lines that put the arguments into their registers or memory.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func (w *ArmWrapper) Load() {
	mem := 0

	for _, a := range w.f.In().Args() {
		if a.Imm() {
			continue
		}

		s := w.SlotOfArg(a.Name())
		if s < 0 {
			w.why = "no register for " + a.Name()

			return
		}

		if w.f.Slots()[s].Class() != arm.ClassMem {
			w.LoadReg(a, s)

			continue
		}

		at := ArmMemBase + mem*ArmMemBlock
		mem++

		w.lines = append(w.lines, fmt.Sprintf("s.ArmMap(%#x, %s)", at, GoName(a.Name())),
			fmt.Sprintf("s.SetX(%d, N(%#x))", w.reg[s], at))
	}
}

// LoadReg gives the lines that put an argument into the registers of slot s.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func (w *ArmWrapper) LoadReg(a arm.Arg, s int) {
	var (
		slot = w.f.Slots()[s]
		g    = GoName(a.Name())
		r    = w.reg[s]
		t, _ = ArmGoTypeOf(a.Ctype())
	)

	switch {
	case slot.Class() == arm.ClassGPR && w.ReadsVector():
		w.lines = append(w.lines, fmt.Sprintf("s.SetV(%d, ArmBytes(%s))", r, g))
	case slot.Class() == arm.ClassGPR:
		w.lines = append(w.lines, fmt.Sprintf("s.SetX(%d, ArmBytes(%s))", r, g))
	case t.count > 0:
		for k := range t.count {
			const line = "s.SetV(%d, ArmBytes(%s[%d]))"

			w.lines = append(w.lines, fmt.Sprintf(line, (r+k)%ArmRegs, g, k))
		}
	case w.ByElement(slot.Op()):
		const line = "s.SetV(%d, ArmDup(ArmBytes(%s), %s, %d))"

		var (
			lane = GoName(LaneOf(slot.Op()))
			bits = ElemGroupBits(slot.Op(), a.Ctype())
		)

		w.lines = append(w.lines, fmt.Sprintf(line, r, g, lane, bits))
	default:
		w.lines = append(w.lines, fmt.Sprintf("s.SetV(%d, ArmBytes(%s))", r, g))
	}
}

// ReadsVector tells whether the operation reads its source as a vector register: DUP and
// INS of an element, which the Arm data also gives to DUP and INS of a general register.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func (w *ArmWrapper) ReadsVector() bool {
	return w.op == ArmOpDup || w.op == ArmOpIns
}

// ReadsGPR tells whether the operation reads or writes general registers, or reads a
// general register as a vector register; the others have no form with one.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func (w *ArmWrapper) ReadsGPR() bool {
	switch w.op {
	case ArmOpUMov, ArmOpSMov, ArmOpMultiple, ArmOpSingle, ArmOpLoadStore, ArmOpCRC:
		return true
	}

	return w.ReadsVector()
}

// ByElement tells whether an operand is one element of a vector that the operation reads
// as a whole vector: the wrapper fills the register with that element.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func (w *ArmWrapper) ByElement(op arm.Op) bool {
	if op.Kind() != arm.Elem && op.Kind() != arm.Indexed {
		return false
	}

	return !slices.ContainsFunc([]string{"index", "i", "dst_index", ArmFieldSrcIndex}, w.Has)
}

// ElemGroupBits gives the bits of the element that a by-element operand names: a group of
// 4B or 2H for the dot products, else a lane of the C type (the Arm data gives some
// lanes the wrong size).
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func ElemGroupBits(op arm.Op, ctype string) int {
	if op.Arr() != "" && len(op.Arr()) > 1 {
		return arm.Atoi1(
			op.Arr()[:len(op.Arr())-1],
		) * arm.SizeBits(
			op.Arr()[len(op.Arr())-1:],
		)
	}

	if m := arm.CTypeRe.FindStringSubmatch(ctype); m != nil {
		return arm.Atoi1(m[1])
	}

	return arm.SizeBits(op.Size())
}

// Store gives the lines that read memory back into the slices that a store writes.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func (w *ArmWrapper) Store() {
	mem := 0

	for _, a := range w.f.In().Args() {
		s := w.SlotOfArg(a.Name())
		if a.Imm() || s < 0 || w.f.Slots()[s].Class() != arm.ClassMem {
			continue
		}

		at := ArmMemBase + mem*ArmMemBlock
		mem++

		if !strings.HasPrefix(strings.TrimSpace(a.Ctype()), "const") {
			line := fmt.Sprintf("s.ArmUnmap(%#x, %s)", at, GoName(a.Name()))
			w.lines = append(w.lines, line)
		}
	}
}

// Return gives the lines that read the result.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func (w *ArmWrapper) Return() {
	if w.f.In().Ret() == TypeVoid {
		return
	}

	t, _ := ArmGoTypeOf(w.f.In().Ret())
	if w.f.Result() < 0 {
		w.why = "no register for the result"

		return
	}

	var (
		slot = w.f.Slots()[w.f.Result()]
		r    = w.reg[w.f.Result()]
	)

	w.lines = append(w.lines, "var ret "+t.name)

	switch {
	case slot.Class() == arm.ClassGPR:
		w.lines = append(w.lines, fmt.Sprintf("ArmInto(s.X(%d), &ret)", r))
	case t.count > 0:
		for k := range t.count {
			line := fmt.Sprintf("ArmInto(s.V(%d), &ret[%d])", (r+k)%ArmRegs, k)
			w.lines = append(w.lines, line)
		}
	default:
		w.lines = append(w.lines, fmt.Sprintf("ArmInto(s.V(%d), &ret)", r))
	}

	w.lines = append(w.lines, "return ret")
}

// DecodeLit gives the Decode literal of the fields that the operation reads.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func (w *ArmWrapper) DecodeLit() string {
	names := make([]string, 0, len(w.dec))
	for n := range w.dec {
		names = append(names, n)
	}

	sort.Strings(names)

	parts := make([]string, len(names))
	for i, n := range names {
		parts[i] = n + ": " + w.dec[n]
	}

	return "Decode{" + strings.Join(parts, ", ") + "}"
}
