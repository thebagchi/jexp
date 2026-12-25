package x86

import (
	"regexp"
	"slices"
	"strconv"
	"strings"
)

// Macro is one Go assembler macro of an intrinsic: its name, its parameters in order, a
// note for each parameter, and the Go instructions of its body.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
type Macro struct {
	unit   *Unit
	name   string
	params []string
	notes  []string
	body   []string
}

// MacroBinder names the operands of a shape with the parameters of a macro.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
type MacroBinder struct {
	unit    *Unit
	sh      *Shape
	base    map[Reg]string
	widest  map[Reg]int
	memArg  map[Reg]bool
	immText map[int64]string
	immArgs map[int64][]string
	scale   string
	round   string
	temps   int
	order   []string
	notes   map[string]string
}

// NewMacroBinder gives the binder of a unit and its shape: it names the register of each
// parameter after the parameter, the result after the result, and the other registers
// t0, t1, ...
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func NewMacroBinder(u *Unit, sh *Shape) *MacroBinder {
	b := &MacroBinder{
		unit: u, sh: sh, base: map[Reg]string{}, widest: map[Reg]int{},
		memArg: map[Reg]bool{}, immText: map[int64]string{}, immArgs: map[int64][]string{},
		scale: "", round: "",
		temps: 0, order: nil, notes: map[string]string{},
	}

	b.NameParams()
	b.NameImms()

	return b
}

// NameParams names the registers that hold parameters or the result, and finds the
// pointer parameters that the core uses only as a plain memory operand.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func (b *MacroBinder) NameParams() {
	for _, ins := range b.sh.core {
		for _, op := range ins.ops {
			r := op.reg
			if op.kind == OpMem {
				r = op.mem.index
			}

			if op.kind != OpImm && r.class == ClassVec {
				b.widest[Key(r)] = max(b.widest[Key(r)], r.bits)
			}
		}
	}

	for reg, p := range b.sh.holders {
		b.base[reg] = b.unit.in.params[p].name
		b.memArg[reg] = OnlyPlainMem(b.sh.core, reg)
	}

	if !b.sh.void {
		if _, tied := b.sh.holders[Key(b.sh.result)]; !tied {
			b.base[Key(b.sh.result)] = ResultName(b.unit.in)
		}
	}
}

// ResultName gives the macro name of the result: the name in the Intel data, or dst.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func ResultName(in *Intrinsic) string {
	name := in.ret.name
	if name == "" ||
		slices.ContainsFunc(in.params, func(p Param) bool {
			return p.name == name
		}) {
		return "dst"
	}

	return name
}

// NameImms finds the immediate parameters by the values that the oracle gave them.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
//   - 2026-12-25 15:30: ImmMantNorm and ImmMantSign
func (b *MacroBinder) NameImms() {
	var norm, sign string

	for _, p := range b.unit.in.params {
		switch {
		case p.immType == ImmMantNorm:
			norm = p.name
		case p.immType == ImmMantSign:
			sign = p.name
		case p.immType == ImmScale:
			b.scale = p.name
		case IsRoundParam(p):
			b.round = p.name
		case p.IsImm():
			v := int64(b.unit.imms[p.name])
			b.immText[v], b.immArgs[v] = "$("+p.name+")", []string{p.name}
		}
	}

	if norm != "" && sign != "" {
		v := int64(b.unit.imms[sign]<<MantSignShift | b.unit.imms[norm])
		b.immText[v] = "$((" + sign + ")<<" + strconv.Itoa(
			MantSignShift,
		) + "|(" + norm + "))"
		b.immArgs[v] = []string{norm, sign}
	}
}

// MantSignShift is the position of the sign control in the immediate of getmant.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
const (
	MantSignShift = 2
)

// OnlyPlainMem tells whether every use of the register in the core is as the base of a
// memory operand with no index and no displacement.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func OnlyPlainMem(core []Ins, reg Reg) bool {
	used := false

	for _, ins := range core {
		for _, op := range ins.ops {
			switch MemUse(op, reg) {
			case UseOther:
				return false
			case UsePlain:
				used = true
			}
		}
	}

	return used
}

// The uses of a register by an operand: none, as the base of a memory operand with no
// index and no displacement, or another use.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
const (
	UseNone = iota
	UsePlain
	UseOther
)

// MemUse gives the use of the register by the operand.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func MemUse(op Operand, reg Reg) int {
	switch {
	case op.kind == OpReg && SameReg(op.reg, reg):
		return UseOther
	case op.kind != OpMem:
		return UseNone
	case SameReg(op.mem.index, reg):
		return UseOther
	case !SameReg(op.mem.base, reg):
		return UseNone
	case op.mem.disp != 0 || op.mem.index.num >= 0:
		return UseOther
	}

	return UsePlain
}

// Use records that the macro uses the parameter, with its note.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func (b *MacroBinder) Use(name, note string) string {
	if _, ok := b.notes[name]; !ok {
		b.order = append(b.order, name)
		b.notes[name] = note
	}

	return name
}

// Reg names a register: the parameter it holds (with _x, _y or _b for a narrower view),
// the result, or a scratch register.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func (b *MacroBinder) Reg(r Reg) string {
	var (
		k    = Key(r)
		name = b.Name(k)
	)

	note := RegNote(r)
	if suffix := ViewSuffix(r, b.widest[k]); suffix != "" {
		note = "the " + ViewNote(r) + " of " + name + " (the same register)"
		name += suffix
	}

	return b.Use(name, note)
}

// Name gives the name of a physical register: the parameter or the result it holds, or a
// new scratch register t0, t1, ...
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func (b *MacroBinder) Name(k Reg) string {
	name, ok := b.base[k]
	if !ok {
		name = "t" + strconv.Itoa(b.temps)
		b.temps++
		b.base[k] = name
	}

	return name
}

// ViewSuffix gives the suffix of a narrower view of a register: _x or _y for a vector
// register used at a smaller width elsewhere, _b for the low byte of a general register.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func ViewSuffix(r Reg, widest int) string {
	switch {
	case r.class == ClassVec && r.bits < widest:
		return map[int]string{XmmBits: "_x", YmmBits: "_y"}[r.bits]
	case r.class == ClassGPR && r.bits == ByteBits:
		return "_b"
	}

	return ""
}

// ViewNote gives the name of a narrower view of a register.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func ViewNote(r Reg) string {
	if r.class == ClassGPR {
		return "byte register"
	}

	return map[int]string{XmmBits: "X register", YmmBits: "Y register"}[r.bits]
}

// RegNote gives the kind of register that a parameter takes.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func RegNote(r Reg) string {
	switch r.class {
	case ClassVec:
		return map[int]string{
			XmmBits: "an X register", YmmBits: "a Y register", ZmmBits: "a Z register",
		}[r.bits]
	case ClassMask:
		return "a K register"
	case ClassMMX:
		return "an M register"
	case ClassGPR:
		if r.bits == ByteBits {
			return "a byte register (AL, SIB, R8B, ...)"
		}

		return "a general register"
	}

	return "a register"
}

// Mem names a memory operand: the parameter itself for a plain pointer, or the Go
// address with the parameters as base, index and scale.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func (b *MacroBinder) Mem(m Mem) string {
	if m.base.num >= 0 && b.memArg[Key(m.base)] {
		name := b.base[Key(m.base)]

		return b.Use(name, "a memory operand, such as (SI) or 16(SI)(CX*4)")
	}

	var s strings.Builder

	if m.disp != 0 {
		s.WriteString(strconv.FormatInt(m.disp, 10))
	}

	if m.base.num >= 0 {
		s.WriteString("(" + b.Reg(m.base) + ")")
	}

	if m.index.num >= 0 {
		scale := strconv.Itoa(m.scale)
		if b.scale != "" && m.scale == ScaleArg {
			scale = b.Use(b.scale, "the scale of the index: 1, 2, 4 or 8")
		}

		s.WriteString("(" + b.Reg(m.index) + "*" + scale + ")")
	}

	return s.String()
}

// Imm names an immediate: the parameter that the oracle gave this value, or the value.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func (b *MacroBinder) Imm(v int64) string {
	if text, ok := b.immText[v]; ok {
		for _, name := range b.immArgs[v] {
			b.Use(name, "a constant")
		}

		return text
	}

	return "$" + strconv.FormatInt(v, 10)
}

// Round names the rounding suffix: the parameter of the intrinsic, or the fixed suffix.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func (b *MacroBinder) Round(r string) string {
	if b.round == "" {
		return GoRound(r)
	}

	note := "RN_SAE, RD_SAE, RU_SAE or RZ_SAE (round to nearest, down, up, toward zero)"
	if r == "sae" {
		note = "SAE (suppress all exceptions)"
	}

	return b.Use(b.round, note)
}

// MacroOf gives the macro of a unit whose core instructions all have a Go form.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func MacroOf(u *Unit, sh *Shape, cands []Cand) Macro {
	b := NewMacroBinder(u, sh)
	if sh.literal {
		return LiteralMacro(u, sh, cands, b)
	}

	body := make([]string, len(sh.core))

	for i, ins := range sh.core {
		body[i] = RenderGo(ins, cands[i], b)
	}

	return Macro{unit: u, name: MacroName(u), params: b.Params(), notes: b.Notes(), body: body}
}

// LiteralBinder names the registers of a core with fixed registers by their Go names; it
// names only the constants and the rounding after parameters.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
type LiteralBinder struct {
	*MacroBinder
}

// Reg gives the Go name of the register.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func (LiteralBinder) Reg(r Reg) string {
	return GoReg(r)
}

// Mem gives the Go syntax of the memory operand.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func (LiteralBinder) Mem(m Mem) string {
	return Concrete{}.Mem(m)
}

// LiteralMacro gives the macro of a core with fixed registers: the code of the compiler,
// with the arguments in the registers of the C calling convention.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func LiteralMacro(u *Unit, sh *Shape, cands []Cand, b *MacroBinder) Macro {
	var (
		lb   = LiteralBinder{MacroBinder: b}
		body = make([]string, len(sh.core))
	)

	for i, ins := range sh.core {
		body[i] = RenderGo(ins, cands[i], lb)
	}

	return Macro{
		unit:   u,
		name:   MacroName(u),
		params: b.order,
		notes:  LiteralNotes(u, sh, b),
		body:   body,
	}
}

// LiteralNotes gives the notes of a macro with fixed registers: where the arguments and
// the result are, and the note of each parameter.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func LiteralNotes(u *Unit, sh *Shape, b *MacroBinder) []string {
	where := make([]string, 0, len(sh.holders))

	for reg, p := range sh.holders {
		where = append(
			where,
			u.in.params[p].name+" in "+GoReg(ArgView(reg, u.in.params[p])),
		)
	}

	slices.Sort(where)

	notes := []string{"The registers are fixed: " + strings.Join(where, ", ") + "."}
	if !sh.void {
		notes = append(notes, "The result is in "+GoReg(ArgView(sh.result, u.in.ret))+".")
	}

	for _, p := range b.order {
		notes = append(notes, p+": "+b.notes[p])
	}

	return notes
}

// ArgView gives the view of an argument register that fits the C type of the value.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func ArgView(r Reg, p Param) Reg {
	if r.class == ClassVec {
		return Reg{class: ClassVec, num: r.num, bits: ResultBits(p.ctype)}
	}

	return Reg{class: r.class, num: r.num, bits: QwordBits}
}

// MacroName gives the name of the macro of a unit in capital snake case: the feature of
// its header, then the name of the intrinsic without its leading underscores, then the
// value of the immediate of a split unit, then _VEX for the VEX form of an SSE intrinsic.
// _addcarryx_u64 in adx.h is ADX_ADDCARRYX_U64; _mm_prefetch(p, 3) in sse.h is
// SSE_MM_PREFETCH_3.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
//   - 2026-12-25 16:00: the value of the immediate of a split unit
func MacroName(u *Unit) string {
	var (
		feature = strings.TrimSuffix(FileOf(FeatureOf(u.in)), ".h")
		name    = strings.ToUpper(feature + "_" + strings.TrimLeft(u.in.name, "_"))
	)

	if u.split != "" {
		name += "_" + strconv.Itoa(u.imms[u.split])
	}

	if u.variant == VariantVEX {
		return name + "_VEX"
	}

	return name
}

// Params gives the parameters of the macro: the result first when it has its own
// register, then the parameters of the intrinsic in their order (each view after its
// register), then the scratch registers.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func (b *MacroBinder) Params() []string {
	var out []string

	for _, n := range b.ParamNames() {
		for _, used := range b.order {
			if used == n ||
				strings.HasPrefix(used, n+"_") && len(used) == len(n)+len("_x") {
				out = append(out, used)
			}
		}
	}

	for _, used := range b.order {
		if !slices.Contains(out, used) {
			out = append(out, used)
		}
	}

	return out
}

// ParamNames gives the names of the result, when it has its own register, and of the
// parameters of the intrinsic.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func (b *MacroBinder) ParamNames() []string {
	var names []string

	if !b.sh.void {
		if _, tied := b.sh.holders[Key(b.sh.result)]; !tied {
			names = append(names, ResultName(b.unit.in))
		}
	}

	for _, p := range b.unit.in.params {
		names = append(names, p.name)
	}

	return names
}

// Notes gives the note of each parameter, in the order of Params.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func (b *MacroBinder) Notes() []string {
	var (
		params = b.Params()
		out    = make([]string, len(params))
	)

	var (
		result  = b.ResultParam()
		written = Written(b.sh.core)
	)

	for i, p := range params {
		out[i] = p + ": " + b.notes[p]

		switch {
		case p == result:
			out[i] += "; it gets the result"
		case strings.HasPrefix(p, "t") && b.temps > 0 && IsTemp(p):
		case written[b.KeyOf(p)] && len(b.sh.core) > 1:
			out[i] += "; the macro overwrites it"
		}
	}

	return out
}

// ResultParam gives the parameter (or view) that holds the result, or "".
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func (b *MacroBinder) ResultParam() string {
	if b.sh.void {
		return ""
	}

	var (
		k    = Key(b.sh.result)
		name = b.base[k]
	)

	if k.class == ClassVec {
		bits := ResultBits(b.unit.in.ret.ctype)
		name += ViewSuffix(Reg{class: ClassVec, num: k.num, bits: bits}, b.widest[k])
	}

	return name
}

// ResultBits gives the width of the vector register of a C result type.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func ResultBits(ctype string) int {
	switch {
	case strings.HasPrefix(ctype, "__m512"):
		return ZmmBits
	case strings.HasPrefix(ctype, "__m256"):
		return YmmBits
	}

	return XmmBits
}

// IsTemp tells whether the parameter is a scratch register (t0, t1_x, ...).
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func IsTemp(p string) bool {
	return regexp.MustCompile(`^t\d+(_[xyb])?$`).MatchString(p)
}

// KeyOf gives the physical register of a parameter name.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func (b *MacroBinder) KeyOf(p string) Reg {
	base, _ := SplitView(p)
	for k, name := range b.base {
		if name == p || name == base {
			return k
		}
	}

	return NoReg()
}

// Written gives the registers that the instructions write: the first operand of each
// instruction, except for the instructions that only read it.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
//   - 2026-12-19 10:31: quantized matrices, Q1_0, SWAR decoders, var blocks
func Written(core []Ins) map[Reg]bool {
	var (
		readOnly = regexp.MustCompile(
			`^(v?u?comis[sdh]|v?ptest|vtestp[sd]|` +
				`kortest[bwdq]|ktest[bwdq]|cmp|test|bt)$`,
		)
		out = map[Reg]bool{}
	)

	for _, ins := range core {
		if len(ins.ops) == 0 || readOnly.MatchString(ins.mnem) ||
			ins.ops[0].kind != OpReg {
			continue
		}

		out[Key(ins.ops[0].reg)] = true
	}

	return out
}

// SplitView splits a parameter name into its register name and its view suffix (x, y or
// b), when it has one.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func SplitView(p string) (string, string) {
	for _, v := range []string{"x", "y", "b"} {
		if base, ok := strings.CutSuffix(p, "_"+v); ok {
			return base, v
		}
	}

	return p, ""
}
