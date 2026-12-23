package arm

import (
	"errors"
	"fmt"
	"regexp"
	"strconv"
	"strings"
)

// The prefix of the id of an operation of the Arm data, and of the Go function of one.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
const (
	OpIDPrefix = "NeonOperationId_"
	OpGoPrefix = "NeonOp"
)

// The kinds of an operand of the Arm data.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
const (
	Vec     = iota // a vector with an arrangement: Vn.4S
	Scalar         // a scalar SIMD register: Sn (B, H, S, D or Q)
	Elem           // an element of a vector: Vm.S[lane], Vm.4B[lane]
	Indexed        // a vector with an index: Vm[index]
	VecList        // a list of vectors: {Vt.4H - Vt2.4H}, {Vt.h}[lane]
	Mem            // the address in a general register: [Xn]
	Imm            // a constant: #n, #(n<<1), #0
	GPR            // a general register: Wd, Xn, Rd
)

// The register classes of a slot: SIMD, general, and the address of a memory operand.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
const (
	ClassSIMD = 'V'
	ClassGPR  = 'R'
	ClassMem  = 'M'
)

// Op is one operand of an instruction of the Arm data: its kind, the key of its
// (first) register ("Vn", "Rd"), the number of registers of a list, the arrangement
// ("4S"), the letter of the element size ("S"), the expression of a lane, the expression
// of a constant, and the width letter of a general register (W, X or R).
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
type Op struct {
	kind    int
	key     string
	members []string
	arr     string
	size    string
	index   string
	expr    string
	gpr     string
}

// The expressions of the operands of the Arm data.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
var (
	OpToken  = regexp.MustCompile(`\{[^}]*\}(?:\[\w+\])?|\[[^\]]*\]|#\([^)]*\)|#\w+|[^,]+`)
	VecRe    = regexp.MustCompile(`^(V[\w+]+)\.(\d+[BHSDQ])$`)
	ElemRe   = regexp.MustCompile(`^[VBHSDQ]([a-z]\w*)\.(\d*[BHSD])\[(\w+)\]$`)
	IdxRe    = regexp.MustCompile(`^(V\w+)\[(\w+)\]$`)
	ScalarRe = regexp.MustCompile(`^([BHSDQ])([a-z]\w*)$`)
	GPRRe    = regexp.MustCompile(`^([WXRrx])([a-z]\w*)$`)
	ListRe   = regexp.MustCompile(`^\{(.*)\}(?:\[(\w+)\])?$`)
	MemberRe = regexp.MustCompile(`^(V[a-z]+)(\d*|\+\d+)\.(\d*[BHSDbhsd])$`)
	NameRe   = regexp.MustCompile(`[A-Za-z_]\w*`)
)

// ErrArmOperand reports an operand that the generator does not know.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
var (
	ErrArmOperand = errors.New("unknown operand")
)

// ParseArmOps gives the operands of the operand text of the Arm data.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func ParseArmOps(text string) ([]Op, error) {
	text = strings.TrimPrefix(strings.TrimSpace(text), "(scalar) ")

	var ops []Op

	for _, t := range OpToken.FindAllString(text, -1) {
		t = strings.TrimSpace(t)
		if t == "" {
			continue
		}

		op, err := ParseArmOp(t)
		if err != nil {
			return nil, err
		}

		ops = append(ops, op)
	}

	return ops, nil
}

// FixedPoint gives the set of the conversions whose #0 in the Arm data means no
// fraction bits: the form without the constant.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func FixedPoint() map[string]bool {
	return map[string]bool{
		"SCVTF":  true,
		"UCVTF":  true,
		"FCVTZS": true,
		"FCVTZU": true,
	}
}

// DropZeroFraction removes the constant #0 of a conversion to or from fixed point.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func DropZeroFraction(mnem string, ops []Op) []Op {
	last := len(ops) - 1
	if FixedPoint()[mnem] && last >= 0 &&
		ops[last].kind == Imm && ops[last].expr == "0" {
		return ops[:last]
	}

	return ops
}

// NewArmOp gives an operand of the kind with no register, arrangement or expression.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func NewArmOp(kind int) Op {
	return Op{
		kind: kind, key: "", members: nil, arr: "", size: "", index: "", expr: "", gpr: "",
	}
}

// ParseArmOp gives the operand of one token of the operand text.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func ParseArmOp(t string) (Op, error) {
	op := NewArmOp(Imm)

	switch {
	case strings.HasPrefix(t, "#"):
		op.kind, op.expr = Imm, strings.TrimPrefix(t, "#")
	case strings.HasPrefix(t, "{"):
		return ParseArmList(t)
	case strings.HasPrefix(t, "[X") && strings.HasSuffix(t, "]"):
		op.kind, op.key = Mem, "M"+t[2:len(t)-1]
		op.members = []string{op.key}
	default:
		return ParseArmReg(t)
	}

	return op, nil
}

// ParseArmReg gives the operand of a register token.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func ParseArmReg(t string) (Op, error) {
	op, ok := MatchArmReg(t)
	if !ok {
		return op, fmt.Errorf("%w: %s", ErrArmOperand, t)
	}

	op.members = []string{op.key}

	return op, nil
}

// MatchArmReg gives the operand of a register token without its members, and tells
// whether the token is a register.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func MatchArmReg(t string) (Op, bool) {
	op := NewArmOp(Vec)

	if m := VecRe.FindStringSubmatch(t); m != nil {
		op.key, op.arr = m[1], m[2]

		return op, true
	}

	if m := ElemRe.FindStringSubmatch(t); m != nil {
		op.kind, op.key, op.arr, op.index = Elem, "V"+m[1], m[2], m[3]
		op.size = m[2][len(m[2])-1:]

		return op, true
	}

	if m := IdxRe.FindStringSubmatch(t); m != nil {
		op.kind, op.key, op.index = Indexed, m[1], m[2]

		return op, true
	}

	if m := ScalarRe.FindStringSubmatch(t); m != nil {
		op.kind, op.key, op.size = Scalar, "V"+m[2], m[1]

		return op, true
	}

	if m := GPRRe.FindStringSubmatch(t); m != nil {
		op.kind, op.key, op.gpr = GPR, "R"+m[2], strings.ToUpper(m[1])

		return op, true
	}

	return op, false
}

// ParseArmList gives the operand of a list of vectors: {Vt.4H - Vt2.4H}, {Vn.16B,
// Vn+1.16B}, {Vt.h}[lane].
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func ParseArmList(t string) (Op, error) {
	op := NewArmOp(VecList)

	m := ListRe.FindStringSubmatch(t)
	if m == nil {
		return op, fmt.Errorf("%w: %s", ErrArmOperand, t)
	}

	op.index = m[2]
	rng := strings.Contains(m[1], " - ")

	var regs [][]string

	for _, p := range strings.FieldsFunc(m[1], func(r rune) bool {
		return r == ',' || r == '-'
	}) {
		p = strings.TrimSpace(p)
		if p == "" {
			continue
		}

		r := MemberRe.FindStringSubmatch(p)
		if r == nil {
			return op, fmt.Errorf("%w: %s", ErrArmOperand, t)
		}

		regs = append(regs, r)
	}

	if len(regs) == 0 {
		return op, fmt.Errorf("%w: %s", ErrArmOperand, t)
	}

	first := regs[0]
	op.arr = strings.ToUpper(first[3])
	op.size = op.arr[len(op.arr)-1:]

	if op.arr == op.size {
		op.arr = ""
	}

	last := regs[len(regs)-1][2]

	count := len(regs)
	if rng {
		count = Offset(last) - Offset(first[2]) + 1
	}

	op.members = Members(first[1], first[2], last, count)
	op.key = op.members[0]

	return op, nil
}

// Members gives the keys of the count registers of a list from the base name of its
// first register and the suffixes of the first and the last register. Vt, Vt2, Vt3; Vn,
// Vn+1; Vn1, Vn2.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func Members(base, first, last string, count int) []string {
	out := make([]string, count)
	for k := range count {
		switch {
		case k == 0 && first == "":
			out[k] = base
		case strings.HasPrefix(last, "+"):
			out[k] = base + "+" + strconv.Itoa(k)
		default:
			out[k] = base + strconv.Itoa(Offset(first)+k+1)
		}
	}

	return out
}

// Offset gives the place of a register in its list from its suffix: "" and "1" are
// the first, "2" and "+1" the second.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func Offset(suffix string) int {
	if suffix == "" {
		return 0
	}

	n, _ := strconv.Atoi(strings.TrimPrefix(suffix, "+"))
	if strings.HasPrefix(suffix, "+") {
		return n
	}

	return n - 1
}

// KeyOf gives the key of a register of the data: "Vn.4S" and "Sn" give "Vn", "Xn" in a
// memory operand "Mn", "Rn" and "rn" give "Rn".
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func KeyOf(reg string) string {
	reg = strings.TrimPrefix(strings.TrimSpace(reg), "{")
	reg, _, _ = strings.Cut(reg, ".")
	reg, _, _ = strings.Cut(reg, "[")

	if reg == "" {
		return ""
	}

	switch reg[0] {
	case 'V':
		return reg
	case 'B', 'H', 'S', 'D', 'Q':
		return "V" + reg[1:]
	case 'W', 'X', 'R', 'r', 'x':
		return "R" + reg[1:]
	}

	return reg
}

// Names gives the names in an expression of a constant or a lane: "(n<<1)" gives n.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func Names(expr string) []string {
	return NameRe.FindAllString(expr, -1)
}
