package x86

import (
	"regexp"
	"slices"
	"strconv"
	"strings"
)

// Shape is the code of an intrinsic as a macro: the core instructions (the function
// without the moves of the calling convention), their machine code, the register that
// holds each parameter at the start of the core, and the register of the result.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
type Shape struct {
	core    []Ins
	code    [][]byte
	holders map[Reg]int
	result  Reg
	void    bool
	literal bool
	zig     bool
	why     string
}

// The registers of the System V calling convention: the general purpose registers of
// the integer arguments in order, and the number of vector argument registers.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
const (
	GPRArgs = "7,6,2,1,8,9"
	VecArgs = 8
	RetGPR  = 0
	RetVec  = 0
	RegCX   = 1
	RegSP   = 4
	RegBP   = 5
)

// IsVecType tells whether a C type is passed in a vector register.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func IsVecType(ctype string) bool {
	if strings.HasPrefix(ctype, "__mmask") || strings.Contains(ctype, "*") {
		return false
	}

	return strings.HasPrefix(ctype, "__m") || ctype == "float" || ctype == "double" ||
		strings.HasPrefix(ctype, "_Float16") || ctype == "__bf16" || ctype == "__bfloat16"
}

// ArgRegs gives the register of each parameter of the intrinsic (by index), as the
// calling convention passes it to the C function of the unit. Immediates have none.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func ArgRegs(u *Unit) map[int]Reg {
	var (
		out     = map[int]Reg{}
		gprs    = strings.Split(GPRArgs, ",")
		nv, ngp int
	)

	if u.pad {
		nv++
	}

	for _, i := range u.ParamOrder() {
		p := u.in.params[i]

		switch {
		case p.IsImm():
		case IsVecType(p.ctype) && nv < VecArgs:
			out[i] = Reg{class: ClassVec, num: nv, bits: XmmBits}
			nv++
		case !IsVecType(p.ctype) && ngp < len(gprs):
			n, _ := strconv.Atoi(gprs[ngp])
			out[i] = Reg{class: ClassGPR, num: n, bits: QwordBits}
			ngp++
		}
	}

	return out
}

// Key gives the physical register of a view: the same class and number, no width.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func Key(r Reg) Reg {
	return Reg{class: r.class, num: r.num, bits: 0}
}

// ShapeOf gives the macro shape of the compiled code of a unit.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
//   - 2026-12-18 00:17: Fix the SIMD generator and remove the Intel and Arm descriptions
//   - 2027-01-02 12:18: CommuteSources
func ShapeOf(u *Unit, c *Compiled) Shape {
	sh, isMove := KMovShape(u.in)
	if isMove {
		return sh
	}

	for i, r := range ArgRegs(u) {
		sh.holders[Key(r)] = i
	}

	if sh.core, sh.code, sh.why = CoreOf(c); sh.why != "" {
		return sh
	}

	if Mentions(sh.core, Reg{class: ClassGPR, num: RegSP, bits: 0}) ||
		Mentions(sh.core, Reg{class: ClassGPR, num: RegBP, bits: 0}) {
		sh.why = "uses the stack"

		return sh
	}

	if UsesFixedRegs(sh.core) {
		sh.literal = true
		sh.result = ReturnReg(u.in)
	} else {
		StripMoves(u, &sh)
		HoistMasks(u, &sh)
		CommuteSources(&sh)
	}

	if len(sh.core) == 0 {
		sh.why = "no instruction"
	}

	return sh
}

// Commutative matches the Intel mnemonics whose two sources can change places: integer
// add, saturating add, min, max, low multiply, and, or and xor (not andn, not the float
// min and max, which give the second source for NaN and for -0 and +0).
//
// Revisions:
//   - 2027-01-02 12:18: initial creation
var (
	Commutative = regexp.MustCompile(`^v?p(add[bwdq]|adds[bw]|addus[bw]|m(ax|in)[su][bwdq]|` +
		`mull[wdq]|and[dq]?|x?or[dq]?)$`)
)

// CommuteSources puts the later parameter into the last Intel source (the r/m operand, the
// first Go operand) of a commutative instruction, as for the other intrinsics: the macro
// AVX512F_MM512_MAX_EPI32(dst, a, b) gives VPMAXSD b, a, dst, so that b can be a memory
// operand. The compiler can give the sources in either order. The machine code of the compiler
// has its order, thus a shape with a new order has no code: FillCode gives it the code of the
// reference assembler for the new text.
//
// Revisions:
//   - 2027-01-02 12:18: initial creation
//   - 2027-01-02 13:12: the new text, without the machine code of the compiler
func CommuteSources(sh *Shape) {
	for i, ins := range sh.core {
		if !Commutative.MatchString(ins.mnem) || len(ins.ops) != CommuteOps {
			continue
		}

		if mid, last := ins.ops[1], ins.ops[2]; EarlierParam(sh, last, mid) {
			sh.core[i].ops[1], sh.core[i].ops[2] = last, mid
			sh.core[i].text = RenderIntel(sh.core[i], nil)
			sh.code = nil
		}
	}
}

// EarlierParam tells if the operands a and b are vector registers that hold parameters of the
// intrinsic, and the parameter of a is before that of b.
//
// Revisions:
//   - 2027-01-02 13:08: initial creation (from CommuteSources)
func EarlierParam(sh *Shape, a, b Operand) bool {
	for _, o := range []Operand{a, b} {
		if o.kind != OpReg || o.reg.class != ClassVec {
			return false
		}
	}

	pa, okA := sh.holders[Key(a.reg)]
	pb, okB := sh.holders[Key(b.reg)]

	return okA && okB && pa < pb
}

// CommuteOps is the number of Intel operands of the instructions of CommuteSources: the
// destination and two sources.
//
// Revisions:
//   - 2027-01-02 12:18: initial creation
const (
	CommuteOps = 3
)

// CoreOf gives the instructions of the compiled code without ret, vzeroupper and
// endbr64, with their machine code (nil when the code is text only), or why a macro
// cannot take them.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func CoreOf(c *Compiled) ([]Ins, [][]byte, string) {
	var (
		core []Ins
		code [][]byte
	)

	for i, line := range c.lines {
		if line == "ret" || line == "vzeroupper" || line == "endbr64" {
			continue
		}

		ins, ok := ParseIns(line)
		if !ok {
			return nil, nil, "operand a macro cannot take: " + line
		}

		core = append(core, ins)

		if c.code != nil {
			code = append(code, c.code[i])
		}
	}

	return core, code, ""
}

// StripMoves removes the moves of the calling convention at the start and at the end of
// the core, and records which register holds each parameter and the result.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func StripMoves(u *Unit, sh *Shape) {
	sh.result = ReturnReg(u.in)

	for len(sh.core) > 1 && StripFirst(u, sh) {
		sh.core = sh.core[1:]
		if sh.code != nil {
			sh.code = sh.code[1:]
		}
	}

	for len(sh.core) > 1 && StripLast(u, sh) {
		sh.core = sh.core[:len(sh.core)-1]
		if sh.code != nil {
			sh.code = sh.code[:len(sh.code)-1]
		}
	}
}

// StripFirst tells whether the first instruction of the core is a move of a parameter
// into the register where the core uses it; it moves the parameter to that register.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func StripFirst(u *Unit, sh *Shape) bool {
	dst, src, ok := MoveRegs(sh.core[0])
	if !ok {
		return false
	}

	p, held := sh.holders[Key(src)]
	if !held || !ConventionMove(u.in.params[p].ctype, dst, src) {
		return false
	}

	rest := sh.core[1:]
	if Mentions(rest, src) || !Mentions(rest, dst) {
		return false
	}

	delete(sh.holders, Key(src))
	sh.holders[Key(dst)] = p

	return true
}

// StripLast tells whether the last instruction of the core moves the result into the
// return register; the source of the move becomes the result.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func StripLast(u *Unit, sh *Shape) bool {
	dst, src, ok := MoveRegs(sh.core[len(sh.core)-1])
	if !ok || sh.void || !SameReg(dst, sh.result) {
		return false
	}

	if !ConventionMove(u.in.ret.ctype, src, dst) {
		return false
	}

	if !Mentions(sh.core[:len(sh.core)-1], src) {
		return false
	}

	sh.result = Key(src)

	return true
}

// ConventionMove tells whether a move between the registers only follows the calling
// convention for a value of the C type: a copy in one class, a mask moved between a
// general register and a k register, an __m64 moved between an xmm and an mm register.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func ConventionMove(ctype string, inside, outside Reg) bool {
	switch {
	case inside.class == outside.class:
		return true
	case strings.HasPrefix(ctype, "__mmask"):
		return inside.class == ClassMask && outside.class == ClassGPR
	case strings.HasPrefix(ctype, "__m64"):
		return inside.class == ClassMMX && outside.class == ClassVec
	}

	return false
}

// MoveRegs gives the destination and source of a register-to-register move.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func MoveRegs(ins Ins) (Reg, Reg, bool) {
	moves := []string{
		"mov", "movaps", "movups", "movapd", "movupd", "movdqa", "movdqu",
		"vmovaps", "vmovups", "vmovapd", "vmovupd", "vmovdqa", "vmovdqu",
		"vmovdqa32", "vmovdqa64", "vmovdqu8", "vmovdqu16", "vmovdqu32", "vmovdqu64",
		"kmovb", "kmovw", "kmovd", "kmovq", "movdq2q", "movq2dq",
	}

	if !slices.Contains(moves, ins.mnem) || len(ins.ops) != 2 {
		return NoReg(), NoReg(), false
	}

	d, s := ins.ops[0], ins.ops[1]
	if d.kind != OpReg || s.kind != OpReg || d.mask != 0 || d.zero {
		return NoReg(), NoReg(), false
	}

	return d.reg, s.reg, true
}

// Mentions tells whether an instruction of the list names the register.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func Mentions(list []Ins, r Reg) bool {
	for _, ins := range list {
		for _, op := range ins.ops {
			for _, x := range op.Regs() {
				if SameReg(x, r) {
					return true
				}
			}
		}
	}

	return false
}

// ReturnReg gives the register of the result in the calling convention: AX or X0, or
// no register for a void intrinsic.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func ReturnReg(in *Intrinsic) Reg {
	switch {
	case in.ret.IsVoid():
		return NoReg()
	case IsVecType(in.ret.ctype):
		return Reg{class: ClassVec, num: RetVec, bits: 0}
	}

	return Reg{class: ClassGPR, num: RetGPR, bits: 0}
}

// UsesFixedRegs tells whether an instruction of the core reads or writes a register that
// its operands do not name, or takes only one register for an operand: the string
// compares, the legacy blends with X0, SHA256RNDS2, MULX with DX, the shifts by CL, the
// instructions with EDX:EAX, and their kind. The macro of such a core keeps the
// registers of the compiler.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func UsesFixedRegs(core []Ins) bool {
	fixed := regexp.MustCompile(`^(v?pcmp[ei]str[im]|blendvp[sd]|pblendvb|sha256rnds2|` +
		`mulx|mul|imul|div|idiv|cpuid|rdtscp?|rdpmc|xgetbv|xsetbv|xsave\w*|xrstor\w*|` +
		`cmpxchg\w*|v?maskmov\w*|monitor\w*|mwait\w*|umonitor|umwait|tpause|rep\w*|` +
		`movs[bwdq]|stos[bwdq]|wrmsr\w*|rdmsr\w*|urdmsr|uwrmsr|rdpkru|wrpkru|` +
		`loadiwkey|encodekey\d+|aes(enc|dec)wide\w*|enqcmds?|pconfig|senduipi|` +
		`cdq|cqo|cwde|cdqe|lahf|sahf)$`)

	for _, ins := range core {
		if fixed.MatchString(ins.mnem) {
			return true
		}

		for _, op := range ins.ops {
			if op.kind == OpReg && op.reg.class == ClassGPR && op.reg.num == RegCX &&
				op.reg.bits == ByteBits {
				return true
			}
		}
	}

	return false
}
