package x86

import (
	"regexp"
	"slices"
	"strings"
)

// A mask in C is an integer, thus the compiler passes it in a general register, and an
// intrinsic that only moves a mask (_cvtu32_mask32, _load_mask8) becomes a MOV. A macro
// must work with the K registers that the other macros use. Thus the generator does not
// take the code of the compiler for these intrinsics, but the KMOV of the Intel data.

// The registers of a KMOV: the general registers of a result and of the first argument in the
// calling convention, and the K registers of the two operands.
//
// Revisions:
//   - 2026-12-18 00:17: initial creation
const (
	MoveRet = 0
	MoveArg = 7
	MaskDst = 1
	MaskSrc = 2
)

// KMovOp gives an operand of a KMOV for its form in the Intel data (k, r32, r64, m8, ...),
// with the numbers of its K register and its general register, or "" for another form.
//
// Revisions:
//   - 2026-12-18 00:17: initial creation
func KMovOp(form string, mask, gpr int) string {
	sizes := map[string]string{"m8": "BYTE", "m16": "WORD", "m32": "DWORD", "m64": "QWORD"}

	switch form {
	case "k":
		return IntelReg(Reg{class: ClassMask, num: mask, bits: 0})
	case "r32":
		return IntelGPR(Reg{class: ClassGPR, num: gpr, bits: DwordBits})
	case "r64":
		return IntelGPR(Reg{class: ClassGPR, num: gpr, bits: QwordBits})
	}

	if size, ok := sizes[form]; ok {
		base := IntelGPR(Reg{class: ClassGPR, num: MoveArg, bits: QwordBits})

		return size + " PTR [" + base + "]"
	}

	return ""
}

// IsKMov tells whether the Intel data names only a move of a mask for the intrinsic.
//
// Revisions:
//   - 2026-12-18 00:17: initial creation
func IsKMov(in *Intrinsic) bool {
	return len(in.instrs) == 1 && strings.HasPrefix(strings.ToLower(in.instrs[0].name), "kmov")
}

// KMovShape gives the shape of an intrinsic that only moves a mask, or false if the
// generator does not know the operands. The shape has no machine code: the reference
// assembler gives it.
//
// Revisions:
//   - 2026-12-18 00:17: initial creation
func KMovShape(in *Intrinsic) (Shape, bool) {
	sh := Shape{
		core: nil, code: nil, holders: map[Reg]int{}, result: NoReg(),
		void: in.ret.IsVoid(), literal: false, zig: false, why: "",
	}

	if !IsKMov(in) {
		return sh, false
	}

	to, from, _ := strings.Cut(strings.ReplaceAll(in.instrs[0].form, " ", ""), ",")
	dst, src := KMovOp(to, MaskDst, MoveRet), KMovOp(from, MaskSrc, MoveArg)

	ins, ok := ParseIns(strings.ToLower(in.instrs[0].name) + " " + dst + "," + src)
	if !ok || dst == "" || src == "" {
		return sh, false
	}

	sh.core = []Ins{ins}
	sh.HoldMove(len(in.params))

	return sh, true
}

// HoldMove records which registers of the only instruction, a move, hold the result and the n
// parameters. The address comes first if the destination is in memory.
//
// Revisions:
//   - 2026-12-18 00:17: initial creation
func (sh *Shape) HoldMove(n int) {
	dst, src := sh.core[0].ops[0], sh.core[0].ops[1]

	from := Key(src.reg)
	if src.kind == OpMem {
		from = Key(src.mem.base)
	}

	sh.holders[from] = n - 1

	if dst.kind == OpMem {
		sh.holders[Key(dst.mem.base)] = 0
	}

	if !sh.void {
		sh.result = Key(dst.reg)
	}
}

// IsMask tells whether a C type is a mask, and not a pointer to a mask.
//
// Revisions:
//   - 2026-12-18 00:17: initial creation
func IsMask(ctype string) bool {
	return strings.HasPrefix(ctype, "__mmask") && !strings.Contains(ctype, "*")
}

// HoistMasks removes the moves of mask parameters into K registers that are not at the
// start of the core: the parameter is in the K register from the start. The general
// register must have no other use, and no instruction before the move can name the K
// register.
//
// Revisions:
//   - 2026-12-18 00:17: initial creation
func HoistMasks(u *Unit, sh *Shape) {
	for i := 0; i < len(sh.core) && len(sh.core) > 1; {
		if !CanHoist(u, sh, i) {
			i++

			continue
		}

		dst, src, _ := MoveRegs(sh.core[i])
		sh.holders[Key(dst)] = sh.holders[Key(src)]
		delete(sh.holders, Key(src))

		sh.core = slices.Delete(slices.Clone(sh.core), i, i+1)
		if sh.code != nil {
			sh.code = slices.Delete(slices.Clone(sh.code), i, i+1)
		}
	}
}

// CanHoist tells whether HoistMasks can remove instruction i.
//
// Revisions:
//   - 2026-12-18 00:17: initial creation
func CanHoist(u *Unit, sh *Shape, i int) bool {
	dst, src, ok := MoveRegs(sh.core[i])
	if !ok || dst.class != ClassMask || src.class != ClassGPR {
		return false
	}

	p, held := sh.holders[Key(src)]
	before, after := sh.core[:i], sh.core[i+1:]

	return held && IsMask(u.in.params[p].ctype) && !Mentions(before, dst) &&
		!Mentions(before, src) && !Mentions(after, src)
}

// GeneralMasks gives the mask parameters of a shape that are not in K registers.
//
// Revisions:
//   - 2026-12-18 00:17: initial creation
func GeneralMasks(u *Unit, sh *Shape) []string {
	var out []string

	for reg, p := range sh.holders {
		if IsMask(u.in.params[p].ctype) && reg.class != ClassMask {
			out = append(out, u.in.params[p].name)
		}
	}

	slices.Sort(out)

	return out
}

// BrokenMask is the mask that gcc 13 writes for a masked load of a scalar (_mm_mask_load_ss):
// the number of an operand of its own template, {3}, in place of the K register.
//
// Revisions:
//   - 2026-12-18 00:17: initial creation
var (
	BrokenMask = regexp.MustCompile(`\{\d\}`)
)

// RepairMasks puts the K register into the broken masks of a function: the register of the
// only KMOV before them.
//
// Revisions:
//   - 2026-12-18 00:17: initial creation
func RepairMasks(lines []string) []string {
	var (
		out  = slices.Clone(lines)
		mask = ""
	)

	for i, line := range lines {
		mnem, ops, _ := strings.Cut(line, " ")
		if strings.HasPrefix(mnem, "kmov") {
			mask, _, _ = strings.Cut(ops, ",")
		}

		if mask != "" {
			out[i] = BrokenMask.ReplaceAllString(line, "{"+mask+"}")
		}
	}

	return out
}
