package arm

import (
	"regexp"
	"strings"
)

// The intrinsics whose entries in the Arm data have a wrong instruction: the compares,
// whose operands are in an order that does not match the registers of a and b, the
// conversions of half precision to and from 32 and 64-bit integers, and two mnemonics.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
var (
	CompareRe  = regexp.MustCompile(`^vc(a?)(ge|gt|le|lt)[qhsd]?_`)
	CvthFromRe = regexp.MustCompile(`^vcvth_(?:n_)?f16_[su](32|64)$`)
	CvthToRe   = regexp.MustCompile(`^vcvt[a-z]?h_(?:n_)?[su](32|64)_f16$`)
)

// FCMZeroOp is the operation of the compares of floats with zero.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
const (
	FCMZeroOp = OpIDPrefix + "00030"
)

// Fix corrects the entry of an intrinsic where the Arm data is wrong, and gives it.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func Fix(in *In) *In {
	if len(in.instrs) != 1 {
		return in
	}

	ins := &in.instrs[0]

	switch {
	case CompareRe.MatchString(in.name):
		FixCompare(in, ins)
	case ins.mnem == "FCVTZS" && strings.Contains(in.name, "_u"):
		// vcvt_u16_f16 is FCVTZU.
		ins.mnem = "FCVTZU"
	case strings.HasPrefix(ins.mnem, "CM") && strings.HasSuffix(in.name, "_f32"):
		// vclez_f32 is FCMLE, whose operation compares floats with zero.
		ins.mnem = "F" + ins.mnem
		in.op = FCMZeroOp
	default:
		FixRdm(in, ins)
	}

	FixCvth(in, ins)

	return in
}

// FixRdm gives vqrdmlah SQRDMLAH and vqrdmlsh SQRDMLSH: the data swaps some of them.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func FixRdm(in *In, ins *Instr) {
	switch {
	case strings.HasPrefix(in.name, "vqrdmlah") && ins.mnem == "SQRDMLSH":
		ins.mnem = "SQRDMLAH"
	case strings.HasPrefix(in.name, "vqrdmlsh") && ins.mnem == "SQRDMLAH":
		ins.mnem = "SQRDMLSH"
	}
}

// FixCompare puts the operands of a compare of two registers in the order of the
// intrinsic: a then b for ge and gt, b then a for le and lt.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func FixCompare(in *In, ins *Instr) {
	parts := strings.Split(ins.ops, ",")
	if len(parts) != 3 || len(in.args) != 2 || strings.Contains(ins.ops, "#") {
		return
	}

	a, b := in.args[0].reg, in.args[1].reg

	if (parts[1] != a || parts[2] != b) && (parts[1] != b || parts[2] != a) {
		return
	}

	m := CompareRe.FindStringSubmatch(in.name)
	if m[2] == "ge" || m[2] == "gt" {
		parts[1], parts[2] = a, b
	} else {
		parts[1], parts[2] = b, a
	}

	ins.ops = strings.Join(parts, ",")
}

// FixCvth puts the integer of 32 or 64 bits of a conversion to or from half precision
// in a general register: SCVTF Hd, Wn and FCVTZS Wd, Hn, not Hn and Hd. The forms of
// FPRCVT, with Sd or Dd, are right.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func FixCvth(in *In, ins *Instr) {
	gpr := map[string]string{"32": "W", "64": "X"}

	from := CvthFromRe.FindStringSubmatch(in.name)
	if from != nil && len(in.args) > 0 && in.args[0].reg == "Hn" {
		ins.ops = strings.Replace(ins.ops, "Hn", gpr[from[1]]+"n", 1)
		in.args[0].reg = gpr[from[1]] + "n"
	}

	to := CvthToRe.FindStringSubmatch(in.name)
	if to != nil && len(in.results) > 0 && in.results[0].reg == "Hd" {
		ins.ops = strings.Replace(ins.ops, "Hd", gpr[to[1]]+"d", 1)
		in.results[0].reg = gpr[to[1]] + "d"
	}
}
