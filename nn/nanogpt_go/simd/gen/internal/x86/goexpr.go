package x86

import (
	"fmt"
	"math/big"
	"strconv"
	"strings"

	"github.com/thebagchi/jexp/nn/nanogpt_go/simd/gen/internal/core"
)

// MaxGoInt is the largest constant that stays a Go int; larger ones are values. Base10
// and Base16 are the bases of the numbers.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
const (
	MaxGoInt = 1 << 62
	Base10   = 10
	Base16   = 16
)

// AsV gives a translated expression as a value.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func AsV(code, typ string) string {
	switch typ {
	case TypInt:
		return "N(" + code + ")"
	case TypBool:
		return "Bool(" + code + ")"
	}

	return code
}

// AsInt gives a translated expression as a Go int.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func AsInt(code, typ string) string {
	switch typ {
	case TypInt:
		return code
	case TypBool:
		return "IfInt(" + code + ", 1, 0)"
	}

	return code + ".Int()"
}

// AsBool gives a translated expression as a Go bool.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func AsBool(code, typ string) string {
	switch typ {
	case TypBool:
		return code
	case TypInt:
		return code + " != 0"
	}

	return code + ".B()"
}

// VExpr translates an expression to a value.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func (t *Translator) VExpr(n *PNode) (string, error) {
	code, typ, err := t.Expr(n)

	return AsV(code, typ), err
}

// IntExpr translates an expression to a Go int.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func (t *Translator) IntExpr(n *PNode) (string, error) {
	code, typ, err := t.Expr(n)

	return AsInt(code, typ), err
}

// Cond translates an expression to a Go bool.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func (t *Translator) Cond(n *PNode) (string, error) {
	code, typ, err := t.Expr(n)

	return AsBool(code, typ), err
}

// Operand translates the operand of an operator, in parentheses when it is itself an
// operation, so that the grouping of the pseudocode stays.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func (t *Translator) Operand(n *PNode) (string, string, error) {
	code, typ, err := t.Expr(n)
	if err == nil && typ != TypV && IsOperation(n) {
		code = "(" + code + ")"
	}

	return code, typ, err
}

// IsOperation tells whether an expression is an operation: binary, unary or a choice.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func IsOperation(n *PNode) bool {
	return n.kind == KindBinary || n.kind == KindUnary || n.kind == KindChoice
}

// Expr translates an expression: its Go code and Go type.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func (t *Translator) Expr(n *PNode) (string, string, error) {
	switch n.kind {
	case KindNum:
		return Number(n.text)
	case KindName:
		return t.Name(n.text)
	case KindBinary:
		return t.Binary(n)
	case KindUnary:
		return t.Unary(n)
	case KindChoice:
		return t.Choice(n)
	case KindSlice, KindIndex, KindField:
		p, err := t.Place(n)
		if err != nil {
			return "", "", err
		}

		return p.Read(), TypV, nil
	case KindCall:
		return t.Call(n)
	}

	return "", "", fmt.Errorf("%w: expression %s", core.ErrPseudo, n.kind)
}

// Number translates a number: a Go int, or a value when it is large or has a fraction.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func Number(text string) (string, string, error) {
	if strings.Contains(text, ".") {
		return fmt.Sprintf("Float(%q)", text), TypV, nil
	}

	n, ok := new(big.Int).SetString(strings.ToLower(text), 0)
	if !ok {
		// A decimal with leading zeros, which SetString reads as octal.
		n, ok = new(big.Int).SetString(strings.TrimLeft(text, "0")+"0", Base10)
		if !ok {
			return "", "", fmt.Errorf("%w: number %s", core.ErrPseudo, text)
		}

		n.Div(n, big.NewInt(Base10))
	}

	if n.Cmp(big.NewInt(MaxGoInt)) >= 0 {
		return fmt.Sprintf("Hex(%q)", "0x"+n.Text(Base16)), TypV, nil
	}

	if strings.HasPrefix(strings.ToLower(text), "0x") {
		return "0x" + strings.ToUpper(n.Text(Base16)), TypInt, nil
	}

	return n.String(), TypInt, nil
}

// Name translates a name: a variable, an enum constant, or a constant of the
// pseudocode.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func (t *Translator) Name(name string) (string, string, error) {
	if typ, ok := t.scope.Lookup(name); ok {
		if typ == TypFunc {
			return "", "", fmt.Errorf(
				"%w: DEFINE %s used as a value",
				core.ErrPseudo,
				name,
			)
		}

		return t.GoName(name), typ, nil
	}

	if _, ok := t.consts[name]; ok {
		return t.GoName(name), TypInt, nil
	}

	if goName := t.rt.ConstName(name); goName != "" {
		return goName, TypInt, nil
	}

	if t.rt.values[CapName(name)] {
		return CapName(name) + "()", TypV, nil
	}

	return "", "", fmt.Errorf("%w: unknown name %s", core.ErrPseudo, name)
}

// IntOps are the operators of Go ints, by the operator of the pseudocode.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func IntOps() map[string]string {
	return map[string]string{
		"+": "+", "-": "-", "*": "*", "/": "/", "%": "%", "<<": "<<", ">>": ">>",
		"&": "&", "|": "|", "^": "^", OpAnd: "&", OpOr: "|", OpXor: "^",
		"<": "<", ">": ">", "<=": "<=", ">=": ">=", "==": "==", "!=": "!=",
	}
}

// ValueOps are the runtime functions of the operators on values.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func ValueOps() map[string]string {
	return map[string]string{
		"+":   "Add",
		"-":   "Sub",
		"*":   "Mul",
		"/":   "Div",
		"%":   "Mod",
		"<<":  "Shl",
		">>":  "Shr",
		"&":   "And",
		"|":   "Or",
		"^":   "Xor",
		OpAnd: "And",
		OpOr:  "Or",
		OpXor: "Xor",
		"<":   "Lt",
		">":   "Gt",
		"<=":  "Le",
		">=":  "Ge",
		"==":  "Eq",
		"!=":  "Ne",
	}
}

// IsCompare tells whether the operator compares.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func IsCompare(op string) bool {
	switch op {
	case "<", ">", "<=", ">=", "==", "!=":
		return true
	}

	return false
}

// Binary translates a binary operation: on Go ints or bools when both sides are, else
// on values. AND, OR and XOR of conditions are logical.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func (t *Translator) Binary(n *PNode) (string, string, error) {
	op := strings.ToUpper(n.text)

	if op == "&&" || op == "||" {
		return t.Logical(n, op)
	}

	if code, ok, err := t.Folded(n, op); ok {
		return code, TypV, err
	}

	s, err := t.Sides(n)
	if err != nil {
		return "", "", err
	}

	return t.Operation(n, op, s)
}

// Operation translates a binary operation of the operands s: a compare with the
// predicate OP, a logical operation, an operation on Go ints, or one on values.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func (t *Translator) Operation(n *PNode, op string, s Sides) (string, string, error) {
	switch {
	case op == "OP":
		return t.CmpOP(n, s)
	case s.ta == TypBool && s.tb == TypBool && IsWordOp(op):
		return t.Logical(n, map[string]string{OpAnd: "&&", OpOr: "||", OpXor: "!="}[op])
	case s.ta == TypInt && s.tb == TypInt:
		return IntBinary(op, s)
	}

	return t.ValueBinary(n, op, s)
}

// Sides is the translated operands of a binary operation and their Go types.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
type Sides struct {
	a, ta string
	b, tb string
}

// Sides translates the operands of a binary operation.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func (t *Translator) Sides(n *PNode) (Sides, error) {
	a, ta, err := t.Operand(n.kids[0])
	if err != nil {
		return Sides{}, err
	}

	b, tb, err := t.Operand(n.kids[1])

	return Sides{a: a, ta: ta, b: b, tb: tb}, err
}

// ValueArgs gives the operands of a binary operation as values, the arguments of a call.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func (t *Translator) ValueArgs(n *PNode, s Sides) (string, string) {
	return AsV(t.Unparen(n.kids[0], s.a), s.ta), AsV(t.Unparen(n.kids[1], s.b), s.tb)
}

// Folded translates the binary operations that are not operators of Go or of the
// runtime: a test of the class of a float (x == NaN), and a shift that does not fit a Go
// int.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func (t *Translator) Folded(n *PNode, op string) (string, bool, error) {
	if code, ok, err := t.NaNTest(n, op); ok || err != nil {
		return code, ok, err
	}

	code, ok := FoldShift(n, op)

	return code, ok, nil
}

// CmpOP translates a compare whose predicate is the variable OP, which the body sets from
// the immediate.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func (t *Translator) CmpOP(n *PNode, s Sides) (string, string, error) {
	pred, tp, err := t.Name("OP")
	if err != nil {
		return "", "", err
	}

	a, b := t.ValueArgs(n, s)

	return fmt.Sprintf("Cmp(%s, %s, %s)", a, AsV(pred, tp), b), TypV, nil
}

// IntBinary translates a binary operation on Go ints.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func IntBinary(op string, s Sides) (string, string, error) {
	goOp, ok := IntOps()[op]
	if !ok {
		return "", "", fmt.Errorf("%w: operator %s", core.ErrPseudo, op)
	}

	typ := TypInt
	if IsCompare(op) {
		typ = TypBool
	}

	return s.a + " " + goOp + " " + s.b, typ, nil
}

// ValueBinary translates a binary operation on values: a function of the runtime, which
// does not round in a fused intrinsic.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func (t *Translator) ValueBinary(n *PNode, op string, s Sides) (string, string, error) {
	fn, ok := ValueOps()[op]
	if !ok {
		return "", "", fmt.Errorf("%w: operator %s", core.ErrPseudo, op)
	}

	if t.fused && (op == "+" || op == "-" || op == "*" || op == "/") {
		fn += "Exact"
	}

	a, b := t.ValueArgs(n, s)

	return fmt.Sprintf("%s(%s, %s)", fn, a, b), TypV, nil
}

// Unparen gives the code of an operand without the parentheses that Operand added,
// for an operand that becomes the argument of a call.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func (t *Translator) Unparen(n *PNode, code string) string {
	if IsOperation(n) && strings.HasPrefix(code, "(") && strings.HasSuffix(code, ")") {
		return code[1 : len(code)-1]
	}

	return code
}

// NaNTest translates x == NaN (and SNaN, QNaN) to a test of the class of x, and x != NaN
// to its negation.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func (t *Translator) NaNTest(n *PNode, op string) (string, bool, error) {
	tests := map[string]string{
		"NaN":  "IsNaN",
		"QNaN": "IsQNaN",
		"QNAN": "IsQNaN",
		"SNaN": "IsSNaN",
	}

	if op != "==" && op != "!=" {
		return "", false, nil
	}

	x, class := n.kids[0], n.kids[1]
	if class.kind != KindName || tests[class.text] == "" {
		x, class = class, x
	}

	if class.kind != KindName || tests[class.text] == "" {
		return "", false, nil
	}

	code, err := t.VExpr(x)
	code = tests[class.text] + "(" + code + ")"

	if op == "!=" {
		code = "LogicalNot(" + code + ")"
	}

	return code, true, err
}

// FoldShift computes a shift of two numbers that does not fit a Go int (1 << 63) as a
// value.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func FoldShift(n *PNode, op string) (string, bool) {
	a, b := n.kids[0], n.kids[1]
	if op != "<<" || a.kind != KindNum || b.kind != KindNum {
		return "", false
	}

	x, okA := new(big.Int).SetString(a.text, 0)
	s, okB := new(big.Int).SetString(b.text, 0)

	if !okA || !okB || !s.IsInt64() || s.Int64() > MaxFoldShift {
		return "", false
	}

	x.Lsh(x, uint(max(s.Int64(), 0)))

	if x.Cmp(big.NewInt(MaxGoInt)) < 0 {
		return "", false
	}

	return fmt.Sprintf("Hex(%q)", "0x"+x.Text(Base16)), true
}

// MaxFoldShift is the largest shift that FoldShift computes.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
const (
	MaxFoldShift = 4096
)

// Logical translates && or || of two conditions.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func (t *Translator) Logical(n *PNode, goOp string) (string, string, error) {
	var sides [2]string

	for i, k := range n.kids {
		code, typ, err := t.Operand(k)
		if err != nil {
			return "", "", err
		}

		sides[i] = AsBool(code, typ)
		if typ != TypBool {
			sides[i] = "(" + sides[i] + ")"
		}
	}

	return sides[0] + " " + goOp + " " + sides[1], TypBool, nil
}

// Unary translates a unary operation.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func (t *Translator) Unary(n *PNode) (string, string, error) {
	x, typ, err := t.Operand(n.kids[0])
	if err != nil {
		return "", "", err
	}

	switch n.text {
	case "+":
		return x, typ, nil
	case "-":
		if typ == TypInt {
			return "-" + x, TypInt, nil
		}

		return "Neg(" + AsV(t.Unparen(n.kids[0], x), typ) + ")", TypV, nil
	case "!", OpNot:
		// NOT is the complement of bits, except of a condition or of a test, as in
		// NOT IsNaN(x).
		switch {
		case typ == TypBool:
			return "!" + x, TypBool, nil
		case n.text == OpNot && n.kids[0].kind != KindCall:
			return "Not(" + AsV(t.Unparen(n.kids[0], x), typ) + ")", TypV, nil
		}

		return "LogicalNot(" + AsV(t.Unparen(n.kids[0], x), typ) + ")", TypV, nil
	case "~":
		return "Not(" + AsV(t.Unparen(n.kids[0], x), typ) + ")", TypV, nil
	}

	return "", "", fmt.Errorf("%w: operator %s", core.ErrPseudo, n.text)
}

// Choice translates cond ? yes : no.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func (t *Translator) Choice(n *PNode) (string, string, error) {
	cond, err := t.Cond(n.kids[0])
	if err != nil {
		return "", "", err
	}

	yes, ty, err := t.Expr(n.kids[1])
	if err != nil {
		return "", "", err
	}

	no, tn, err := t.Expr(n.kids[2])
	if err != nil {
		return "", "", err
	}

	if ty == TypInt && tn == TypInt {
		return fmt.Sprintf("IfInt(%s, %s, %s)", cond, yes, no), TypInt, nil
	}

	return fmt.Sprintf("If(%s, %s, %s)", cond, AsV(yes, ty), AsV(no, tn)), TypV, nil
}

// Call translates a call of a DEFINE or of a function of the runtime. The type of a call
// without a result is empty.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func (t *Translator) Call(n *PNode) (string, string, error) {
	// REMAINDER(a / b) is the remainder of the division.
	if IsRemainder(n) {
		return t.Binary(&PNode{kind: KindBinary, text: "%", kids: n.kids[0].kids})
	}

	args := make([]string, len(n.kids))

	for i, k := range n.kids {
		code, err := t.VExpr(k)
		if err != nil {
			return "", "", err
		}

		args[i] = code
	}

	if typ, ok := t.scope.Lookup(n.text); ok && typ == TypFunc {
		return t.GoName(n.text) + "(" + strings.Join(args, ", ") + ")", TypV, nil
	}

	return t.RtCall(n.text, args)
}

// IsRemainder tells whether a call is REMAINDER(a / b).
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func IsRemainder(n *PNode) bool {
	return n.text == "REMAINDER" && len(n.kids) == 1 && n.kids[0].kind == KindBinary &&
		n.kids[0].text == "/"
}

// RtCall translates a call of a function of the runtime with the arguments.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func (t *Translator) RtCall(fn string, args []string) (string, string, error) {
	name := CapName(fn)

	f, ok := t.rt.funcs[name]
	if !ok {
		return "", "", fmt.Errorf("%w: unknown function %s", core.ErrPseudo, fn)
	}

	if f.params >= 0 && f.params != len(args) {
		return "", "", fmt.Errorf(
			"%w: %s takes %d arguments",
			core.ErrPseudo,
			fn,
			f.params,
		)
	}

	typ := TypV
	if !f.result {
		typ = ""
	}

	return name + "(" + strings.Join(args, ", ") + ")", typ, nil
}

// CapName gives the Go name of a function of the pseudocode: its first letter in upper
// case.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func CapName(name string) string {
	if name == "" {
		return name
	}

	return strings.ToUpper(name[:1]) + name[1:]
}

// Place is the bits of an lvalue, or of a part that an expression reads: the value
// (a variable when isVar), the top and bottom bit (Go ints; empty for all the bits),
// the kind of a float lane, and whether the bits are in reverse order (x[0:31]). In
// memory (mem) the base is the bit address of bit 0.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
type Place struct {
	base  string
	isVar bool
	mem   bool
	rev   bool
	hi    string
	lo    string
	kind  string
}

// ValuePlace gives all the bits of a value that is not a variable.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func ValuePlace(base string) Place {
	return Place{base: base, isVar: false, mem: false, rev: false, hi: "", lo: "", kind: ""}
}

// MemPlace gives the bits of memory from the bit address base up to the bit hi.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func MemPlace(base, hi string) Place {
	return Place{base: base, isVar: false, mem: true, rev: false, hi: hi, lo: "", kind: ""}
}

// Lo gives the bottom bit of the place.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func (p Place) Lo() string {
	if p.lo == "" {
		return "0"
	}

	return p.lo
}

// Kind gives the kind of the place, KU when it has none.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func (p Place) Kind() string {
	if p.kind == "" {
		return RtKU
	}

	return p.kind
}

// Addrs gives the bit addresses of the top and the bottom bit of a place in memory.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func (p Place) Addrs() (string, string) {
	at := func(off string) string {
		if off == "" || off == "0" {
			return p.base
		}

		return "Add(" + p.base + ", N(" + off + "))"
	}

	return at(p.hi), at(p.lo)
}

// Read gives the code that reads the place.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func (p Place) Read() string {
	if p.rev {
		q := p
		q.rev = false

		return fmt.Sprintf("ReverseBits(%s, %s-%s+1)", q.Read(), p.hi, p.Lo())
	}

	switch {
	case p.mem:
		hi, lo := p.Addrs()

		return fmt.Sprintf("LoadK(%s, %s, %s)", hi, lo, p.Kind())
	case p.hi == "":
		return p.base
	case p.kind != "":
		return fmt.Sprintf("%s.GetK(%s, %s, %s)", p.base, p.hi, p.Lo(), p.kind)
	}

	return fmt.Sprintf("%s.Get(%s, %s)", p.base, p.hi, p.Lo())
}

// Lane is a lane field of a value (x.word[i], x.fp32[i]): its bits, and the kind that a
// float lane forces.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
type Lane struct {
	bits int
	kind string
}

// Lanes gives the lane fields by name.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func Lanes() map[string]Lane {
	return map[string]Lane{
		"bit":   {bits: 1, kind: ""},
		"byte":  {bits: ByteBits, kind: ""},
		"word":  {bits: WordBits, kind: ""},
		"dword": {bits: DwordBits, kind: ""},
		"qword": {bits: QwordBits, kind: ""},
		"m128":  {bits: XmmBits, kind: ""},
		"m256":  {bits: YmmBits, kind: ""},
		"fp16":  {bits: WordBits, kind: RtKF16},
		"bf16":  {bits: WordBits, kind: RtKBF16},
		"fp32":  {bits: DwordBits, kind: RtKF32},
		"fp64":  {bits: QwordBits, kind: RtKF64},
	}
}

// Place gives the bits of an expression: a variable, a part of one, a part of memory,
// or a part of any other value.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func (t *Translator) Place(n *PNode) (Place, error) {
	switch n.kind {
	case KindName:
		if typ, ok := t.scope.Lookup(n.text); ok && typ == TypV {
			p := ValuePlace(t.GoName(n.text))
			p.isVar = true

			return p, nil
		}
	case KindSlice:
		return t.SlicePlace(n)
	case KindIndex:
		return t.IndexPlace(n)
	case KindField:
		lane, ok := Lanes()[n.text]
		if !ok {
			return t.FieldPlace(n)
		}

		inner, err := t.Place(n.kids[0])
		if err != nil {
			return Place{}, err
		}

		inner.hi = Offset(inner.lo, strconv.Itoa(lane.bits-1))
		inner.lo = Offset(inner.lo, "0")
		inner.kind = lane.kind

		return inner, nil
	}

	code, err := t.VExpr(n)

	return ValuePlace(code), err
}

// FieldPlace gives a field of a value that is not a lane (MXCSR.DAZ, x.exp): the runtime
// function Field<Name> of the value.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func (t *Translator) FieldPlace(n *PNode) (Place, error) {
	fn := "Field" + CapName(n.text)
	if f, ok := t.rt.funcs[fn]; !ok || f.params != 1 {
		return Place{}, fmt.Errorf("%w: field %s", core.ErrPseudo, n.text)
	}

	code, err := t.VExpr(n.kids[0])

	return ValuePlace(fn + "(" + code + ")"), err
}

// SlicePlace gives the bits of x[hi:lo], and of MEM[hi:lo].
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func (t *Translator) SlicePlace(n *PNode) (Place, error) {
	if base := n.kids[0]; base.kind == KindName && base.text == MemName {
		return t.MemSlice(n)
	}

	inner, err := t.Place(n.kids[0])
	if err != nil {
		return Place{}, err
	}

	hi, err := t.SliceTop(n.kids[1], inner)
	if err != nil {
		return Place{}, err
	}

	lo, err := t.IntExpr(n.kids[2])
	if err != nil {
		return Place{}, err
	}

	// Constant bounds with the top below the bottom (x[0:31]) give the bits in reverse
	// order.
	if IsReversed(hi, lo) {
		hi, lo, inner.rev = lo, hi, true
	}

	inner.hi, inner.lo = hi, Offset(inner.lo, lo)

	return inner, nil
}

// MemSlice gives the bits of MEM[hi:lo].
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func (t *Translator) MemSlice(n *PNode) (Place, error) {
	hi, err := t.VExpr(n.kids[1])
	if err != nil {
		return Place{}, err
	}

	lo, err := t.VExpr(n.kids[2])

	return MemPlace(lo, "Sub("+hi+", "+lo+").Int()"), err
}

// SliceTop gives the top bit of a slice of the place inner: MAX is its top bit.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func (t *Translator) SliceTop(top *PNode, inner Place) (string, error) {
	switch {
	case top.kind == KindName && top.text == "MAX" && inner.hi != "":
		return inner.hi, nil
	case top.kind == KindName && top.text == "MAX":
		return inner.base + ".Width()-1", nil
	}

	hi, err := t.IntExpr(top)
	if err != nil {
		return "", err
	}

	return Offset(inner.lo, hi), nil
}

// IsReversed tells whether the bounds of a slice are constants with the top below the
// bottom.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func IsReversed(hi, lo string) bool {
	h, errH := strconv.Atoi(hi)
	l, errL := strconv.Atoi(lo)

	return errH == nil && errL == nil && h < l
}

// IndexPlace gives the bits of x[i]: lane i of a lane field, else bit i; and the byte
// at an address of memory, MEM[addr].
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func (t *Translator) IndexPlace(n *PNode) (Place, error) {
	base := n.kids[0]

	if base.kind == KindName && base.text == MemName {
		addr, err := t.VExpr(n.kids[1])

		return MemPlace(addr, "7"), err
	}

	i, err := t.IntExpr(n.kids[1])
	if err != nil {
		return Place{}, err
	}

	if lane, ok := Lanes()[base.text]; ok && base.kind == KindField {
		inner, err := t.Place(base.kids[0])
		if err != nil {
			return Place{}, err
		}

		lo := Offset(inner.lo, Scaled(i, lane.bits))
		inner.hi = Offset(lo, strconv.Itoa(lane.bits-1))
		inner.lo, inner.kind = lo, lane.kind

		return inner, nil
	}

	inner, err := t.Place(base)
	if err != nil {
		return Place{}, err
	}

	inner.hi, inner.lo, inner.kind = Offset(inner.lo, i), Offset(inner.lo, i), ""

	return inner, nil
}

// Scaled gives i*k as a Go int expression.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func Scaled(i string, k int) string {
	if i == "0" {
		return "0"
	}

	if k == 1 {
		return i
	}

	if IsSimple(i) {
		return i + "*" + strconv.Itoa(k)
	}

	return "(" + i + ")*" + strconv.Itoa(k)
}

// IsSimple tells whether a Go expression is a name, a number or a call, which needs no
// parentheses as an operand.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func IsSimple(code string) bool {
	if !strings.ContainsAny(code, " +-*/%<>&|^") {
		return true
	}

	open := strings.Index(code, "(")

	return open > 0 && strings.HasSuffix(code, ")") && strings.Count(code, "(") == 1 &&
		!strings.ContainsAny(code[:open], " +-*/")
}

// Offset gives base + x as a Go int expression; an empty base is 0.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func Offset(base, x string) string {
	switch {
	case base == "" || base == "0":
		return x
	case x == "0":
		return base
	case !IsSimple(x) && strings.HasPrefix(x, "-"):
		return base + "+(" + x + ")"
	}

	return base + "+" + x
}
