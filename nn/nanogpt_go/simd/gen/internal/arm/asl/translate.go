// Package asl translates the ASL of the NEON operations of the Arm data to Go, and writes
// the Go equivalent of each NEON intrinsic and a test of them for an arm64 CPU.
//
// No benchmark: a tool of the developers, not a part of the models.
package asl

import (
	"fmt"
	"go/format"
	"maps"
	"math/big"
	"slices"
	"sort"
	"strconv"
	"strings"

	"github.com/thebagchi/jexp/nn/nanogpt_go/simd/gen/internal/core"
)

// The Go types of ASL values: a Go int (the fields of the decode, loop counters,
// constants), an integer of any size (V), bits (V, stored), a truth value, and the pair
// that SatQ gives.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
const (
	GoNone = iota
	GoInt
	GoBig
	GoBits
	GoBool
	GoPair
)

// The Go of an integer zero and of false, the arguments of Elem[x, e, esize], and the
// place of the access type in the arguments of Mem[address, size, acctype].
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
const (
	GoZero     = "N(0)"
	GoFalse    = "false"
	ElemArgs   = 3
	MemAccType = 2
)

// The calls whose count of arguments picks a form: FPConvert with a rounding mode, Reduce,
// ZeroExtend, SignExtend and Replicate with their width or count; and the arguments that
// a call of AslFns may take after its own, FPCR and the width of the context.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
const (
	FPConvert       = "FPConvert"
	ConvertModeArgs = 3
	ReduceArgs      = 3
	SizedArgs       = 2
	ExtraArgs       = 2
)

// The passes of the translation: each pass learns the types of the fields of the decode
// from their use, so the translation repeats until they stay the same.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
const (
	Passes     = 5
	FreeBits   = "64"
	RegBits    = "128"
	XBits      = "64"
	TypeSuffix = "Type"
)

// GoX is a translated expression: its Go code, its type, the width of its bits when it
// is known (a bit string), and the field of the decode it reads when it is just one.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
type GoX struct {
	code string
	t    int
	w    string
	free string
}

// GoXOf gives the translated expression of the code and the type, of no known width.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func GoXOf(code string, t int) GoX {
	return GoX{code: code, t: t, w: "", free: ""}
}

// GoXW gives the translated expression of the code and the type, of w bits.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func GoXW(code string, t int, w string) GoX {
	return GoX{code: code, t: t, w: w, free: ""}
}

// Free is a field of the decode as an operation uses it: its type, and the width of
// bits.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
type Free struct {
	t int
	w string
}

// Tr translates the ASL of one operation to Go.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
type Tr struct {
	free    map[string]Free
	scopes  []map[string]int
	reads   map[string]bool
	readNow map[string]bool
	out     *strings.Builder
	depth   int
	tmp     int
	changed bool
	err     error
}

// Fn is a function of the ASL runtime: its Go name, its result, the types of its
// arguments, and whether it takes the width of its result (from the context) or FPCR
// after them.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
type Fn struct {
	name   string
	ret    int
	params []int
	ctx    bool
	fpcr   bool
}

// Fns are the functions of the ASL that the operations call.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func Fns() map[string]Fn {
	out := IntFns()
	maps.Copy(out, FPFns())

	b, t := GoBits, GoBool

	for _, n := range []string{
		"FPAdd", "FPSub", "FPMul", "FPDiv", "FPMax", "FPMin", "FPMaxNum", "FPMinNum",
		"FPMulX",
	} {
		out[n] = FnOf(n, b, b, b, b)
	}

	for _, n := range []string{"FPRSqrtEstimate", "FPRecipEstimate", "FPRecpX", "FPSqrt"} {
		out[n] = FnOf(n, b, b, b)
	}

	for _, n := range []string{"FPCompareEQ", "FPCompareGE", "FPCompareGT"} {
		out[n] = FnOf(n, t, b, b, b)
	}

	for _, n := range []string{
		"Sbox", "AESSubBytes", "AESInvSubBytes", "AESShiftRows", "AESInvShiftRows",
		"AESMixColumns", "AESInvMixColumns",
	} {
		out[n] = FnOf(n, b, b)
	}

	for _, n := range []string{"SHAchoose", "SHAmajority", "SHAparity"} {
		out[n] = FnOf(n, b, b, b, b)
	}

	return out
}

// IntFns are the functions of the ASL on integers and bits.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func IntFns() map[string]Fn {
	b, i, g, t := GoBits, GoInt, GoBig, GoBool

	return map[string]Fn{
		"Abs":                  FnOf("ArmAbs", g, g),
		"Min":                  FnOf("ArmMin", g, g, g),
		"Max":                  FnOf("ArmMax", g, g, g),
		"Int":                  FnOf("ArmInt", g, b, t),
		"UInt":                 FnOf("UInt", g, b),
		"SInt":                 FnOf("SInt", g, b),
		"IsZero":               FnOf("IsZero", t, b),
		"BitCount":             FnOf("BitCount", i, b),
		"CountLeadingZeroBits": FnOf("CountLeadingZeroBits", i, b),
		"CountLeadingSignBits": FnOf("CountLeadingSignBits", i, b),
		"BitReverse":           FnOf("BitReverse", b, b),
		"LSL":                  FnOf("LSL", b, b, i),
		"LSR":                  FnOf("LSR", b, b, i),
		"ROR":                  FnOf("ROR", b, b, i),
		"ROL":                  FnOf("ROL", b, b, i),
		"NOT":                  FnOf("ArmNot", b, b),
		"SatQ":                 FnOf("SatQ", GoPair, g, i, t),
		"SignedSatQ":           FnOf("SignedSatQ", GoPair, g, i),
		"UnsignedSatQ":         FnOf("UnsignedSatQ", GoPair, g, i),
		"PolynomialMult":       FnOf("PolynomialMult", b, b, b),
	}
}

// FPFns are the functions of the ASL on floats, matrices, crypto and estimates.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func FPFns() map[string]Fn {
	b, i, t := GoBits, GoInt, GoBool

	return map[string]Fn{
		"FPMulAdd":              FnOf("FPMulAdd", b, b, b, b, b),
		"FPMulAddH":             FnOf("FPMulAddH", b, b, b, b, b),
		"FPNeg":                 FnOf("FPNeg", b, b),
		"FPAbs":                 FnOf("FPAbs", b, b),
		"FPConvert":             FnOf("FPConvert", b, b, b).WithCtx(),
		"FPConvertBF":           FnOf("FPConvertBF", b, b, b),
		"FPRecipStepFused":      FnOf("FPRecipStepFused", b, b, b).WithFPCR(),
		"FPRSqrtStepFused":      FnOf("FPRSqrtStepFused", b, b, b).WithFPCR(),
		"FPRoundInt":            FnOf("FPRoundInt", b, b, b, i, t),
		"FPRoundIntN":           FnOf("FPRoundIntN", b, b, b, i, i),
		"FPToFixed":             FnOf("FPToFixed", b, b, i, t, b, i).WithCtx(),
		"FixedToFP":             FnOf("FixedToFP", b, b, i, t, b, i).WithCtx(),
		"FPZero":                FnOf("FPZero", b, b).WithCtx(),
		"BFDotAdd":              FnOf("BFDotAdd", b, b, b, b, b, b, b),
		"BFMatMulAdd":           FnOf("BFMatMulAdd", b, b, b, b),
		"BFMulAdd":              FnOf("BFMulAdd", b, b, b, b, b),
		"MatMulAdd":             FnOf("MatMulAdd", b, b, b, b, t, t),
		"IsMerging":             FnOf("IsMerging", t, b),
		"SHA256hash":            FnOf("SHA256hash", b, b, b, b, t),
		"Poly32Mod2":            FnOf("Poly32Mod2", b, b, b),
		"UnsignedRecipEstimate": FnOf("UnsignedRecipEstimate", b, b),
		"UnsignedRSqrtEstimate": FnOf("UnsignedRSqrtEstimate", b, b),
	}
}

// FnOf gives the function of the Go name, the result and the types of the arguments.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func FnOf(name string, ret int, params ...int) Fn {
	return Fn{name: name, ret: ret, params: params, ctx: false, fpcr: false}
}

// WithCtx gives the function with the width of its result as its last argument.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func (f Fn) WithCtx() Fn {
	f.ctx = true

	return f
}

// WithFPCR gives the function with FPCR as its last argument.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func (f Fn) WithFPCR() Fn {
	f.fpcr = true

	return f
}

// ArmOpTexts gives the ASL of the operations whose text in the Arm data refers to another
// instruction: MVN is NOT.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func ArmOpTexts() map[string]string {
	return map[string]string{
		"NeonOperationId_00070": "bits(datasize) operand = V[n];\nV[d] = NOT(operand);\n",
	}
}

// Skips are the calls that the Go equivalents leave out: checks of the state of the
// core and of the memory tags.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func Skips() map[string]bool {
	return map[string]bool{
		"CheckFPAdvSIMDEnabled64":  true,
		"CheckFPAdvSIMDEnabled":    true,
		"CheckSPAlignment":         true,
		"SetTagCheckedInstruction": true,
	}
}

// EnumPrefixes are the prefixes of the names of the enumerations of the ASL.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func EnumPrefixes() []string {
	return []string{
		"CompareOp_", "CountOp_", "LogicalOp_", "MemOp_", "VBitOp_", "ReduceOp_",
		"FPRounding_", "AccType_",
	}
}

// GoKeywords are the names of the ASL that Go reserves.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func GoKeywords() map[string]bool {
	return map[string]bool{
		"const": true, "type": true, "func": true, "range": true, "map": true, "var": true,
		"go": true, "select": true, "chan": true, "default": true, "package": true,
		"len": true, "s": true, "dv": true, ArmRetName: true,
	}
}

// GoName gives the Go name of an ASL name.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func GoName(name string) string {
	if GoKeywords()[name] {
		return name + "_"
	}

	return name
}

// TranslateAsl gives the Go function name of the ASL text: func name(s *ArmState, dv
// Decode), and the fields of the decode it reads with their types.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func TranslateAsl(name, text string) (string, map[string]Free, error) {
	stmts, err := ParseAsl(text)
	if err != nil {
		return "", nil, err
	}

	var (
		tr = &Tr{
			free: map[string]Free{}, scopes: nil, reads: map[string]bool{},
			readNow: nil, out: nil, depth: 0, tmp: 0, changed: false, err: nil,
		}
		locals = ImplicitLocals(stmts)
		body   string
	)

	for range Passes {
		tr.Reset()

		for _, n := range locals {
			tr.scopes[0][GoName(n)] = GoBig
			tr.Emitf("%s := %s", GoName(n), GoZero)
		}

		tr.Block(stmts)

		body = tr.out.String()
		settled := !tr.changed && SameKeys(tr.reads, tr.readNow)
		tr.reads = tr.readNow

		if settled {
			break
		}
	}

	if tr.err != nil {
		return "", nil, fmt.Errorf("%s: %w", name, tr.err)
	}

	var src strings.Builder

	fmt.Fprintf(&src, "func %s(s *ArmState, dv Decode) {\n", name)
	src.WriteString(tr.Prologue())
	src.WriteString(body)
	src.WriteString("}\n")

	return src.String(), tr.free, nil
}

// Reset starts a pass of the translation: one scope, no output, no reads, no error.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func (tr *Tr) Reset() {
	tr.scopes = []map[string]int{{}}
	tr.readNow = map[string]bool{}
	tr.out = &strings.Builder{}
	tr.depth, tr.tmp = 1, 0
	tr.changed, tr.err = false, nil
}

// LocalScan finds the names that an operation assigns before it reads them: whether
// the first use of each name is an assignment, the names it declares, and the assigned
// names in order.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
type LocalScan struct {
	first    map[string]bool
	declared map[string]bool
	order    []string
}

// ImplicitLocals gives the names that the operation assigns before it reads them and never
// declares: integers that the Arm data forgot to declare, such as accum of SQRDMLAH.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func ImplicitLocals(stmts []*Stmt) []string {
	sc := &LocalScan{first: map[string]bool{}, declared: map[string]bool{}, order: nil}
	sc.Walk(stmts)

	var out []string

	for _, n := range sc.order {
		if sc.first[n] && !sc.declared[n] {
			out = append(out, n)
		}
	}

	return out
}

// Walk scans the statements and their arms and bodies.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func (sc *LocalScan) Walk(ss []*Stmt) {
	for _, s := range ss {
		sc.Stmt(s)

		for _, c := range s.conds {
			for _, e := range c {
				sc.Read(e)
			}
		}

		for _, b := range s.bodies {
			sc.Walk(b)
		}
	}
}

// Stmt scans the declarations and the assignment of one statement.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func (sc *LocalScan) Stmt(s *Stmt) {
	switch s.kind {
	case Decl:
		for _, n := range s.names {
			sc.declared[n] = true
		}
	case Assign:
		sc.Read(s.rhs)

		if s.lhs.kind != Name {
			sc.Read(s.lhs)

			return
		}

		if _, seen := sc.first[s.lhs.text]; !seen {
			sc.first[s.lhs.text] = true
			sc.order = append(sc.order, s.lhs.text)
		}
	case For:
		sc.declared[s.names[0]] = true
	}
}

// Read notes the names that an expression reads.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func (sc *LocalScan) Read(n *Node) {
	WalkNames(n, func(name string) {
		if _, seen := sc.first[name]; !seen {
			sc.first[name] = false
		}
	})
}

// WalkNames calls f with each name that an expression reads.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func WalkNames(n *Node, f func(string)) {
	if n == nil {
		return
	}

	if n.kind == Name {
		f(n.text)
	}

	for _, a := range n.args {
		WalkNames(a, f)
	}
}

// SameKeys tells whether two sets hold the same names.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func SameKeys(a, b map[string]bool) bool {
	if len(a) != len(b) {
		return false
	}

	for k := range a {
		if !b[k] {
			return false
		}
	}

	return true
}

// Prologue gives the Go that reads the fields of the decode into variables.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func (tr *Tr) Prologue() string {
	names := make([]string, 0, len(tr.free))
	for n := range tr.free {
		names = append(names, n)
	}

	sort.Strings(names)

	var b strings.Builder

	for _, n := range names {
		g := GoName(n)

		switch f := tr.free[n]; f.t {
		case GoBool:
			fmt.Fprintf(&b, "\t%s := dv.%s != 0\n", g, n)
		case GoBits:
			fmt.Fprintf(&b, "\t%s := Fit(N(dv.%s), %s)\n", g, n, f.w)
		default:
			fmt.Fprintf(&b, "\t%s := dv.%s\n", g, n)
		}

		if !tr.reads[g] {
			fmt.Fprintf(&b, "\t_ = %s\n", g)
		}
	}

	return b.String()
}

// Failf records the first error of the translation.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func (tr *Tr) Failf(format string, args ...any) {
	if tr.err == nil {
		tr.err = fmt.Errorf("%w: %s", core.ErrAslGo, fmt.Sprintf(format, args...))
	}
}

// Emitf writes a line of Go at the depth.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func (tr *Tr) Emitf(format string, args ...any) {
	tr.out.WriteString(strings.Repeat("\t", tr.depth))
	fmt.Fprintf(tr.out, format, args...)
	tr.out.WriteString("\n")
}

// Temp gives a new name for a temporary.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func (tr *Tr) Temp() string {
	tr.tmp++

	return "t" + strconv.Itoa(tr.tmp)
}

// Block translates statements in a new scope.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func (tr *Tr) Block(stmts []*Stmt) {
	tr.scopes = append(tr.scopes, map[string]int{})

	for _, s := range stmts {
		tr.Stmt(s)
	}

	tr.scopes = tr.scopes[:len(tr.scopes)-1]
}

// Nested translates statements one level deeper, in a new scope.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func (tr *Tr) Nested(stmts []*Stmt) {
	tr.depth++
	tr.Block(stmts)
	tr.depth--
}

// Lookup gives the type of a variable, and whether it is one.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func (tr *Tr) Lookup(name string) (int, bool) {
	for _, scope := range slices.Backward(tr.scopes) {
		if t, ok := scope[name]; ok {
			return t, true
		}
	}

	return GoNone, false
}

// Declare declares a variable in the innermost scope, and tells whether it is new there.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func (tr *Tr) Declare(name string, t int) bool {
	scope := tr.scopes[len(tr.scopes)-1]
	_, old := scope[name]
	scope[name] = t

	return !old
}

// Stmt translates one statement.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func (tr *Tr) Stmt(s *Stmt) {
	switch s.kind {
	case Decl:
		tr.Decl(s)
	case Assign:
		tr.Assign(s.lhs, s.rhs)
	case Do:
		tr.Do(s.rhs)
	case IfStmt:
		tr.If(s)
	case For:
		tr.For(s)
	case Case:
		tr.Case(s)
	}
}

// DeclType gives the Go type and the width of a declaration.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func (tr *Tr) DeclType(t Type) (int, string) {
	switch {
	case t.name == TBits:
		return GoBits, tr.Want(tr.Expr(t.width, ""), GoInt, "")
	case t.name == TBit:
		return GoBits, "1"
	case t.name == "integer":
		return GoBig, ""
	case t.name == "boolean":
		return GoBool, ""
	case strings.HasSuffix(t.name, TypeSuffix):
		return GoBits, "32"
	}

	tr.Failf("type %s", t.name)

	return GoNone, ""
}

// Decl translates a declaration.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
//   - 2026-12-19 10:31: quantized matrices, Q1_0, SWAR decoders, var blocks
func (tr *Tr) Decl(s *Stmt) {
	init, t := tr.DeclInit(s)

	for _, n := range s.names {
		var (
			g  = GoName(n)
			op = "="
		)

		if tr.Declare(g, t) {
			op = ":="
		}

		tr.Emitf("%s %s %s", g, op, init)

		if !tr.reads[g] {
			tr.Emitf("_ = %s", g)
		}
	}
}

// DeclInit gives the Go of the first value of a declaration, and its Go type: a constant
// integer that a Go int holds is a Go int.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func (tr *Tr) DeclInit(s *Stmt) (string, int) {
	t, w := tr.DeclType(s.typ)

	switch {
	case s.rhs != nil && s.typ.constant && t == GoBig:
		x := tr.Expr(s.rhs, "")
		if x.t == GoInt {
			t = GoInt
		}

		return tr.Want(x, t, ""), t
	case s.rhs != nil:
		return tr.Want(tr.Expr(s.rhs, w), t, w), t
	case t == GoBits:
		return "Zeros(" + w + ")", t
	case t == GoBig:
		return GoZero, t
	case t == GoBool:
		return GoFalse, t
	}

	return "", t
}

// HintOf gives the width of bits that an assignment to the target wants.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func (tr *Tr) HintOf(lhs *Node) string {
	switch lhs.kind {
	case Name:
		if t, ok := tr.Lookup(GoName(lhs.text)); ok && t == GoBits {
			return GoName(lhs.text) + ".Width()"
		}
	case Index:
		switch lhs.text {
		case Elem:
			if len(lhs.args) == ElemArgs {
				return tr.Want(tr.Expr(lhs.args[2], ""), GoInt, "")
			}
		case "V", Vpart:
			return RegBits
		case "X", "SP":
			return XBits
		}
	case Slice:
		return tr.SliceWidth(lhs)
	}

	return ""
}

// SliceWidth gives the width of the slice x<hi:lo>.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
//   - 2026-12-19 10:31: quantized matrices, Q1_0, SWAR decoders, var blocks
func (tr *Tr) SliceWidth(n *Node) string {
	if n.args[2] == nil {
		return "1"
	}

	var (
		hi = tr.Want(tr.Expr(n.args[1], ""), GoInt, "")
		lo = tr.Want(tr.Expr(n.args[2], ""), GoInt, "")
	)

	return "(" + hi + ")-(" + lo + ")+1"
}

// Assign translates lhs = rhs.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func (tr *Tr) Assign(lhs, rhs *Node) {
	if lhs.kind == Tuple {
		tr.AssignTuple(lhs, rhs)

		return
	}

	tr.Store(lhs, tr.Expr(rhs, tr.HintOf(lhs)))
}

// AssignTuple translates (a, b) = f(...) and <a, b> = x.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
//   - 2026-12-19 10:31: quantized matrices, Q1_0, SWAR decoders, var blocks
func (tr *Tr) AssignTuple(lhs, rhs *Node) {
	x := tr.Expr(rhs, "")

	if lhs.text == ":" {
		t := tr.Temp()
		tr.Emitf("%s := %s", t, tr.Want(x, GoBits, ""))

		at := t + ".Width()"

		for _, part := range lhs.args {
			var (
				w     = tr.HintOf(part)
				slice = fmt.Sprintf("Slice(%s, %s-1, %s-(%s))", t, at, at, w)
			)
			tr.Store(part, GoXOf(slice, GoBits))

			at = at + "-(" + w + ")"
		}

		return
	}

	if x.t != GoPair || len(lhs.args) != 2 {
		tr.Failf("tuple assignment")

		return
	}

	a, b := tr.Temp(), tr.Temp()
	tr.Emitf("%s, %s := %s", a, b, x.code)
	tr.Store(lhs.args[0], GoXOf(a, GoBits))
	tr.Store(lhs.args[1], GoXOf(b, GoBool))
}

// Store translates the store of a value into a target.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
//   - 2026-12-19 10:31: quantized matrices, Q1_0, SWAR decoders, var blocks
func (tr *Tr) Store(lhs *Node, x GoX) {
	switch lhs.kind {
	case Name:
		tr.StoreName(lhs.text, x)
	case Index:
		tr.StoreIndex(lhs, x)
	case Slice:
		base := lhs.args[0]
		if base.kind != Name {
			tr.Failf("slice store of %v", base.kind)

			return
		}

		var (
			hi = tr.Want(tr.Expr(lhs.args[1], ""), GoInt, "")
			lo = hi
		)

		if lhs.args[2] != nil {
			lo = tr.Want(tr.Expr(lhs.args[2], ""), GoInt, "")
		}

		g := GoName(base.text)
		tr.Read(g)
		tr.Emitf("%s = SetSlice(%s, %s, %s, %s)", g, g, hi, lo, tr.Want(x, GoBits, ""))
	case Field:
		if lhs.text == "QC" {
			tr.Emitf("s.SetQC()")

			return
		}

		tr.Failf("field store %s", lhs.text)
	default:
		tr.Failf("store to %d", lhs.kind)
	}
}

// StoreName translates the store of a value into a variable.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func (tr *Tr) StoreName(name string, x GoX) {
	g := GoName(name)

	t, ok := tr.Lookup(g)
	if !ok {
		t = tr.FreeType(name)
	}

	switch t {
	case GoBits:
		tr.Emitf("%s = %s", g, tr.Want(x, GoBits, g+".Width()"))
	default:
		tr.Emitf("%s = %s", g, tr.Want(x, t, ""))
	}
}

// StoreIndex translates the store of a value into an element, a register or memory.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func (tr *Tr) StoreIndex(lhs *Node, x GoX) {
	var (
		args = tr.IndexArgs(lhs)
		val  = tr.Want(x, GoBits, "")
	)

	switch lhs.text {
	case Elem:
		base := lhs.args[0]
		if base.kind != Name {
			tr.Failf("element store of %d", base.kind)

			return
		}

		g := GoName(base.text)
		tr.Read(g)
		tr.Emitf("%s = SetElem(%s, %s, %s, %s)", g, g, args[1], args[2], val)
	case "V":
		tr.Emitf("s.SetV(%s, %s)", args[0], val)
	case Vpart:
		tr.Emitf("s.SetVPart(%s, %s, %s)", args[0], args[1], val)
	case "X":
		tr.Emitf("s.SetX(%s, %s)", args[0], val)
	case "SP":
		tr.Emitf("s.SetSP(%s)", val)
	case Mem:
		tr.Emitf("s.SetMem(%s, %s, %s)", args[0], args[1], val)
	default:
		tr.Failf("store to %s[]", lhs.text)
	}
}

// IndexArgs gives the Go of the indices of a store target: integers, but the address of
// memory is bits, and the element store leaves out its vector and a memory store its
// access type, which does not change the bits.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func (tr *Tr) IndexArgs(lhs *Node) []string {
	args := make([]string, len(lhs.args))

	for i, a := range lhs.args {
		switch {
		case lhs.text == Elem && i == 0, lhs.text == Mem && i == MemAccType:
		case lhs.text == Mem && i == 0:
			args[i] = tr.Want(tr.Expr(a, ""), GoBits, "")
		default:
			args[i] = tr.Want(tr.Expr(a, ""), GoInt, "")
		}
	}

	return args
}

// Do translates a call statement.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func (tr *Tr) Do(n *Node) {
	if n.kind == Call && Skips()[n.text] {
		return
	}

	tr.Failf("statement %s", n.text)
}

// If translates an if statement.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func (tr *Tr) If(s *Stmt) {
	for i, c := range s.conds {
		cond := tr.Want(tr.Expr(c[0], ""), GoBool, "")
		if i == 0 {
			tr.Emitf("if %s {", cond)
		} else {
			tr.Emitf("} else if %s {", cond)
		}

		tr.Nested(s.bodies[i])
	}

	if len(s.bodies) > len(s.conds) {
		tr.Emitf("} else {")
		tr.Nested(s.bodies[len(s.conds)])
	}

	tr.Emitf("}")
}

// For translates a loop.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func (tr *Tr) For(s *Stmt) {
	var (
		v    = GoName(s.names[0])
		from = tr.Want(tr.Expr(s.from, ""), GoInt, "")
		to   = tr.Want(tr.Expr(s.to, ""), GoInt, "")
	)

	if s.down {
		tr.Emitf("for %s := %s; %s >= %s; %s-- {", v, from, v, to, v)
	} else {
		tr.Emitf("for %s := %s; %s <= %s; %s++ {", v, from, v, to, v)
	}

	tr.depth++
	tr.scopes = append(tr.scopes, map[string]int{v: GoInt})
	tr.Block(s.bodies[0])
	tr.scopes = tr.scopes[:len(tr.scopes)-1]
	tr.depth--
	tr.Emitf("}")
}

// Case translates a case statement as a switch on conditions.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func (tr *Tr) Case(s *Stmt) {
	tr.Emitf("switch {")

	for i, labels := range s.conds {
		if labels == nil {
			tr.Emitf("default:")
		} else {
			conds := make([]string, len(labels))
			for k, l := range labels {
				eq := &Node{
					kind: Binary, text: "==", args: []*Node{s.rhs, l},
				}

				conds[k] = tr.Want(tr.Expr(eq, ""), GoBool, "")
			}

			tr.Emitf("case %s:", strings.Join(conds, " || "))
		}

		tr.Nested(s.bodies[i])
	}

	tr.Emitf("}")
}

// Read records that a variable is read.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func (tr *Tr) Read(g string) {
	tr.readNow[g] = true
}

// FreeType gives the type of a field of the decode, an int until its use says otherwise.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func (tr *Tr) FreeType(name string) int {
	f, ok := tr.free[name]
	if !ok {
		f = Free{t: GoInt, w: ""}
		tr.free[name] = f
		tr.changed = true
	}

	return f.t
}

// Want gives the code of x converted to type t (of width w for bits, when w is known).
// A field of the decode used as another type takes that type in the next pass.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func (tr *Tr) Want(x GoX, t int, w string) string {
	if x.free != "" && x.t != t && (t == GoBool || t == GoBits) {
		f := Free{t: t, w: w}
		if f.w == "" {
			f.w = FreeBits
		}

		tr.free[x.free] = f
		tr.changed = true

		return x.code
	}

	return Convert(x, t, w)
}

// Convert gives the code of x converted to type t.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func Convert(x GoX, t int, w string) string {
	c := x.code

	switch {
	case x.t == t && t == GoBits && w != "" && x.w != w:
		return "Fit(" + c + ", " + w + ")"
	case x.t == t:
		return c
	case t == GoBig:
		return ConvertBig(x)
	case t == GoBits:
		return ConvertBits(x, w)
	case t == GoInt:
		return ConvertInt(x)
	case t == GoBool:
		return ConvertBool(x)
	}

	return c
}

// ConvertBig gives the code of x, not an integer of any size, as one.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func ConvertBig(x GoX) string {
	switch x.t {
	case GoInt:
		return "N(" + x.code + ")"
	case GoBool:
		return "Bool(" + x.code + ")"
	}

	return x.code
}

// ConvertBits gives the code of x, not bits, as bits of w bits when w is known.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func ConvertBits(x GoX, w string) string {
	switch {
	case x.t == GoInt && w != "":
		return "Fit(N(" + x.code + "), " + w + ")"
	case x.t == GoInt:
		return "N(" + x.code + ")"
	case x.t == GoBool:
		return FitTo("Bool("+x.code+")", w)
	}

	return FitTo(x.code, w)
}

// ConvertInt gives the code of x, not a Go int, as one.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func ConvertInt(x GoX) string {
	if x.t == GoBool {
		return "IfInt(" + x.code + ", 1, 0)"
	}

	return "(" + x.code + ").Int()"
}

// ConvertBool gives the code of x, not a truth value, as one: not zero.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func ConvertBool(x GoX) string {
	if x.t == GoInt {
		return "(" + x.code + " != 0)"
	}

	return "(" + x.code + ").B()"
}

// FitTo gives the code of a value kept in w bits, or as it is when w is not known.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func FitTo(c, w string) string {
	if w == "" {
		return c
	}

	return "Fit(" + c + ", " + w + ")"
}

// Expr translates an expression; w is the width of bits that the context wants, for the
// functions that take it from there.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func (tr *Tr) Expr(n *Node, w string) GoX {
	switch n.kind {
	case Num, Bits:
		return LiteralX(n)
	case Name:
		return tr.NameX(n.text)
	case Call:
		return tr.CallX(n, w)
	case Index:
		return tr.IndexX(n, w)
	case Slice:
		return tr.SliceX(n)
	case Binary:
		return tr.BinaryX(n, w)
	case Unary:
		return tr.UnaryX(n)
	case Cond:
		return tr.CondX(n, w)
	case Field:
		tr.Failf("field %s", n.text)
	}

	tr.Failf("expression of kind %d", n.kind)

	return GoXOf(GoZero, GoBig)
}

// LiteralX translates a number or a bit string.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func LiteralX(n *Node) GoX {
	if n.kind == Bits {
		return GoXW(`Bin("`+n.text+`")`, GoBits, strconv.Itoa(len(n.text)))
	}

	return NumX(n.text)
}

// NumX translates a number: a Go int when it fits.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func NumX(text string) GoX {
	if _, err := strconv.ParseInt(text, 0, 64); err == nil {
		return GoXOf(text, GoInt)
	}

	if n, ok := new(big.Int).SetString(text, 0); ok {
		return GoXOf(`Hex("`+n.String()+`")`, GoBig)
	}

	return GoXOf(text, GoInt)
}

// NameX translates a name: a truth value, an enumeration, a variable or a field of the
// decode.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func (tr *Tr) NameX(name string) GoX {
	switch name {
	case "TRUE":
		return GoXOf("true", GoBool)
	case "FALSE":
		return GoXOf(GoFalse, GoBool)
	}

	for _, p := range EnumPrefixes() {
		if strings.HasPrefix(name, p) {
			return GoXOf(name, GoInt)
		}
	}

	g := GoName(name)
	if t, ok := tr.Lookup(g); ok {
		tr.Read(g)

		return GoXOf(g, t)
	}

	tr.Read(g)

	t := tr.FreeType(name)

	return GoX{code: g, t: t, w: tr.free[name].w, free: name}
}

// CallX translates a call.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func (tr *Tr) CallX(n *Node, w string) GoX {
	if x, ok := tr.SpecialCallX(n, w); ok {
		return x
	}

	fn, ok := Fns()[n.text]
	if !ok || len(fn.params) != len(n.args) {
		tr.Failf("call %s/%d", n.text, len(n.args))

		return GoXOf(GoZero, GoBig)
	}

	return tr.FnX(fn, n, w)
}

// SpecialCallX translates the calls whose Go is not a call of AslFns, and tells whether
// the call is one of them.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func (tr *Tr) SpecialCallX(n *Node, w string) (GoX, bool) {
	switch n.text {
	case "Zeros", "Ones":
		return tr.SizedX(n.text, n.args, w), true
	case "ZeroExtend", "SignExtend":
		return tr.ExtendX(n, w), true
	case "Replicate":
		return tr.ReplicateX(n, w), true
	case "HaveMTE2Ext":
		return GoXOf(GoFalse, GoBool), true
	case "Reduce":
		return tr.ReduceX(n), true
	case FPConvert:
		if len(n.args) == ConvertModeArgs {
			return tr.ConvertModeX(n, w), true
		}
	}

	return GoXOf(GoZero, GoBig), false
}

// FnX translates a call of a function of AslFns, with FPCR or the width of the context
// after the arguments when it takes them.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func (tr *Tr) FnX(fn Fn, n *Node, w string) GoX {
	args := make([]string, 0, len(n.args)+ExtraArgs)
	for i, a := range n.args {
		args = append(args, tr.Want(tr.Expr(a, ""), fn.params[i], ""))
	}

	if fn.fpcr {
		args = append(args, "s.FPCR()")
	}

	if fn.ctx {
		if w == "" {
			tr.Failf("width of %s", n.text)
		}

		args = append(args, w)
	}

	return GoXOf(fn.name+"("+strings.Join(args, ", ")+")", fn.ret)
}

// ConvertModeX translates FPConvert(x, fpcr, rounding) of a rounding mode.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func (tr *Tr) ConvertModeX(n *Node, w string) GoX {
	if w == "" {
		tr.Failf("width of FPConvert")
	}

	var (
		x    = tr.Want(tr.Expr(n.args[0], ""), GoBits, "")
		fpcr = tr.Want(tr.Expr(n.args[1], ""), GoBits, "")
		mode = tr.Want(tr.Expr(n.args[2], ""), GoInt, "")
	)

	return GoXOf(fmt.Sprintf("FPConvertMode(%s, %s, %s, %s)", x, fpcr, mode, w), GoBits)
}

// ReduceX translates Reduce(op, x, esize) with or without altfp.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func (tr *Tr) ReduceX(n *Node) GoX {
	if len(n.args) < ReduceArgs {
		tr.Failf("Reduce/%d", len(n.args))
	}

	var (
		op    = tr.Want(tr.Expr(n.args[0], ""), GoInt, "")
		x     = tr.Want(tr.Expr(n.args[1], ""), GoBits, "")
		esize = tr.Want(tr.Expr(n.args[2], ""), GoInt, "")
	)

	return GoXOf(fmt.Sprintf("Reduce(%s, %s, %s)", op, x, esize), GoBits)
}

// SizedX translates Zeros() and Ones(), of the width of the argument or the context.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func (tr *Tr) SizedX(name string, args []*Node, w string) GoX {
	if len(args) == 1 {
		w = tr.Want(tr.Expr(args[0], ""), GoInt, "")
	}

	if w == "" {
		tr.Failf("width of %s", name)
	}

	return GoXW(name+"("+w+")", GoBits, w)
}

// ExtendX translates ZeroExtend and SignExtend, of the width of the argument or the
// context.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func (tr *Tr) ExtendX(n *Node, w string) GoX {
	if len(n.args) == SizedArgs {
		w = tr.Want(tr.Expr(n.args[1], ""), GoInt, "")
	}

	if w == "" {
		tr.Failf("width of %s", n.text)
	}

	x := tr.Want(tr.Expr(n.args[0], ""), GoBits, "")

	return GoXOf(fmt.Sprintf("Arm%s(%s, %s)", n.text, x, w), GoBits)
}

// ReplicateX translates Replicate(x, n), or Replicate(x) that fills the context.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func (tr *Tr) ReplicateX(n *Node, w string) GoX {
	x := tr.Want(tr.Expr(n.args[0], ""), GoBits, "")
	if len(n.args) == SizedArgs {
		count := tr.Want(tr.Expr(n.args[1], ""), GoInt, "")

		return GoXOf(fmt.Sprintf("Replicate(%s, %s)", x, count), GoBits)
	}

	if w == "" {
		tr.Failf("width of Replicate")
	}

	return GoXOf(fmt.Sprintf("Replicate(%s, (%s)/(%s).Width())", x, w, x), GoBits)
}

// IndexX translates a read of an element, a register, memory or FPCR.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
//   - 2026-12-19 10:31: quantized matrices, Q1_0, SWAR decoders, var blocks
func (tr *Tr) IndexX(n *Node, w string) GoX {
	ints := func(from int) []string {
		out := make([]string, 0, len(n.args))
		for _, a := range n.args[from:] {
			out = append(out, tr.Want(tr.Expr(a, ""), GoInt, ""))
		}

		return out
	}

	switch n.text {
	case Elem:
		var (
			x = tr.Want(tr.Expr(n.args[0], ""), GoBits, "")
			a = ints(1)
		)

		return GoXW(fmt.Sprintf("Elem(%s, %s, %s)", x, a[0], a[1]), GoBits, a[1])
	case "V", "X":
		a := ints(0)
		if w == "" {
			return GoXOf(fmt.Sprintf("s.%s(%s)", n.text, a[0]), GoBits)
		}

		return GoXW(fmt.Sprintf("Fit(s.%s(%s), %s)", n.text, a[0], w), GoBits, w)
	case Vpart:
		a := ints(0)

		return GoXW(FitTo(fmt.Sprintf("s.VPart(%s, %s)", a[0], a[1]), w), GoBits, w)
	case "SP":
		return GoXOf("s.SP()", GoBits)
	case "FPCR":
		return GoXOf("s.FPCR()", GoBits)
	case Mem:
		addr := tr.Want(tr.Expr(n.args[0], ""), GoBits, "")

		size := tr.Want(tr.Expr(n.args[1], ""), GoInt, "")

		return GoXOf(fmt.Sprintf("s.Mem(%s, %s)", addr, size), GoBits)
	}

	tr.Failf("index %s[]", n.text)

	return GoXOf(GoZero, GoBig)
}

// SliceX translates x<hi:lo> and x<i>.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
//   - 2026-12-19 10:31: quantized matrices, Q1_0, SWAR decoders, var blocks
func (tr *Tr) SliceX(n *Node) GoX {
	var (
		x  = tr.Expr(n.args[0], "")
		hi = tr.Want(tr.Expr(n.args[1], ""), GoInt, "")
		lo = hi
	)

	if n.args[2] != nil {
		lo = tr.Want(tr.Expr(n.args[2], ""), GoInt, "")
	}

	base := x.code
	if x.t == GoInt {
		base = "N(" + base + ")"
	}

	return GoXOf(fmt.Sprintf("Slice(%s, %s, %s)", base, hi, lo), GoBits)
}

// UnaryX translates -x and !x.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func (tr *Tr) UnaryX(n *Node) GoX {
	x := tr.Expr(n.args[0], "")
	if n.text == "!" {
		return GoXOf("!"+tr.Want(x, GoBool, ""), GoBool)
	}

	if x.t == GoInt {
		return GoXOf("-("+x.code+")", GoInt)
	}

	return GoXOf("ArmNeg("+tr.Want(x, GoBig, "")+")", GoBig)
}

// CondX translates if c then a else b.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func (tr *Tr) CondX(n *Node, w string) GoX {
	c := tr.Want(tr.Expr(n.args[0], ""), GoBool, "")
	a, b := tr.Expr(n.args[1], w), tr.Expr(n.args[2], w)

	switch {
	case a.t == GoInt && b.t == GoInt:
		return GoXOf(fmt.Sprintf("IfInt(%s, %s, %s)", c, a.code, b.code), GoInt)
	case a.t == GoBool && b.t == GoBool:
		return GoXOf(fmt.Sprintf("IfBool(%s, %s, %s)", c, a.code, b.code), GoBool)
	}

	t := GoBig
	if a.t == GoBits || b.t == GoBits {
		t = GoBits
	}

	return GoXOf(fmt.Sprintf("If(%s, %s, %s)", c, tr.Want(a, t, w), tr.Want(b, t, w)), t)
}

// BinaryX translates a binary operator.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func (tr *Tr) BinaryX(n *Node, w string) GoX {
	op := n.text

	hint := ""
	if op == OpAnd || op == OpOr || op == EOR {
		hint = w
	}

	a, b := tr.Expr(n.args[0], hint), tr.Expr(n.args[1], hint)

	switch op {
	case "&&", "||":
		x, y := tr.Want(a, GoBool, ""), tr.Want(b, GoBool, "")

		return GoXOf("("+x+" "+op+" "+y+")", GoBool)
	case "==", "!=", "<", "<=", ">", ">=":
		return tr.CompareX(op, a, b)
	case ":":
		x, y := tr.Want(a, GoBits, ""), tr.Want(b, GoBits, "")

		return GoXOf("Concat("+x+", "+y+")", GoBits)
	case OpAnd, OpOr, EOR:
		return tr.LogicX(op, a, b)
	case "<<", ">>":
		return tr.ShiftX(op, a, b)
	}

	return tr.ArithX(op, a, b)
}

// CompareX translates a comparison.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func (tr *Tr) CompareX(op string, a, b GoX) GoX {
	switch {
	case a.t == GoInt && b.t == GoInt, a.t == GoBool && b.t == GoBool:
		return GoXOf("("+a.code+" "+op+" "+b.code+")", GoBool)
	case a.t == GoBits || b.t == GoBits:
		wa, wb := a.w, b.w
		if wa == "" {
			wa = wb
		}

		if wb == "" {
			wb = wa
		}

		return GoXOf("(ArmCmp("+tr.Want(a, GoBits, wb)+", "+tr.Want(b, GoBits, wa)+") "+
			op+" 0)", GoBool)
	}

	return GoXOf("(ArmCmp("+tr.Want(a, GoBig, "")+", "+tr.Want(b, GoBig, "")+") "+op+
		" 0)", GoBool)
}

// LogicX translates AND, OR and EOR: of bits, of ints, or of truth values.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func (tr *Tr) LogicX(op string, a, b GoX) GoX {
	if a.t == GoInt && b.t == GoInt {
		gop := map[string]string{OpAnd: "&", OpOr: "|", EOR: "^"}[op]

		return GoXOf("("+a.code+" "+gop+" "+b.code+")", GoInt)
	}

	if a.t == GoBool && b.t == GoBool {
		gop := map[string]string{OpAnd: "&&", OpOr: "||", EOR: "!="}[op]

		return GoXOf("("+a.code+" "+gop+" "+b.code+")", GoBool)
	}

	fn := map[string]string{OpAnd: "ArmAnd", OpOr: "ArmOr", EOR: "ArmEor"}[op]

	return GoXOf(fn+"("+tr.Want(a, GoBits, b.w)+", "+tr.Want(b, GoBits, a.w)+")", GoBits)
}

// ShiftX translates << and >> of integers, always as integers of any size: 1 << 127 does
// not fit an int. A negative count shifts the other way.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func (tr *Tr) ShiftX(op string, a, b GoX) GoX {
	n := tr.Want(b, GoInt, "")
	if op == ">>" {
		n = "-(" + n + ")"
	}

	return GoXOf("ArmShl("+tr.Want(a, GoBig, "")+", "+n+")", GoBig)
}

// ArithX translates + - * DIV MOD ^ of ints, integers and bits.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func (tr *Tr) ArithX(op string, a, b GoX) GoX {
	if a.t == GoInt && b.t == GoInt {
		if x, ok := IntArithX(op, a, b); ok {
			return x
		}
	}

	fn := map[string]string{
		"+": "ArmAdd", "-": "ArmSub", "*": "ArmMul", DIV: "ArmDiv", MOD: "ArmMod",
		"^": "ArmPow",
	}[op]
	if fn == "" {
		tr.Failf("operator %s", op)

		return GoXOf(GoZero, GoBig)
	}

	t := ArithType(op, a, b)

	conv := func(x GoX) string {
		if x.t == GoBits {
			return x.code
		}

		return tr.Want(x, GoBig, "")
	}

	return GoXOf(fn+"("+conv(a)+", "+conv(b)+")", t)
}

// IntArithX translates + - * DIV MOD of two Go ints, and tells whether op is one of them.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func IntArithX(op string, a, b GoX) (GoX, bool) {
	switch op {
	case "+", "-", "*":
		return GoXOf("("+a.code+" "+op+" "+b.code+")", GoInt), true
	case DIV:
		return GoXOf("DivFloor("+a.code+", "+b.code+")", GoInt), true
	case MOD:
		return GoXOf("ModFloor("+a.code+", "+b.code+")", GoInt), true
	}

	return GoXOf(GoZero, GoBig), false
}

// ArithType gives the type of an arithmetic of integers or bits: bits when an operand is
// bits, but ^, DIV and MOD give integers.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func ArithType(op string, a, b GoX) int {
	if (a.t == GoBits || b.t == GoBits) && op != "^" && op != DIV && op != MOD {
		return GoBits
	}

	return GoBig
}

// ArmGoSource gives the Go source of the operations: package, imports, the Decode type
// with every field the operations read, and one function per operation.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
//   - 2026-12-17 21:47: Use one module: github.com/thebagchi/jexp
func ArmGoSource(ops map[string]string) (string, []error) {
	var (
		ids    = make([]string, 0, len(ops))
		funcs  strings.Builder
		fields = map[string]bool{}
		errs   []error
	)

	for id := range ops {
		ids = append(ids, id)
	}

	sort.Strings(ids)

	for _, id := range ids {
		name := ArmOpGoName(id)

		src, free, err := TranslateAsl(name, ops[id])
		if err != nil {
			errs = append(errs, err)

			continue
		}

		for f := range free {
			fields[f] = true
		}

		const doc = "\n// %s is the operation %s of the Arm data.\n%s"

		fmt.Fprintf(&funcs, doc, name, id, src)
	}

	names := make([]string, 0, len(fields))
	for f := range fields {
		names = append(names, f)
	}

	sort.Strings(names)

	var b strings.Builder

	b.WriteString(ArmGeneratedHead + "package internal\n\n")
	b.WriteString("import . " + ArchImport + "\n\n")
	b.WriteString("// Decode holds the fields that the decode of an instruction gives its")
	b.WriteString(" operation; a\n// truth value is 0 or 1.\ntype Decode struct {\n")

	for _, f := range names {
		fmt.Fprintf(&b, "\t%s int\n", f)
	}

	b.WriteString("}\n")
	b.WriteString(funcs.String())

	out, err := format.Source([]byte(b.String()))
	if err != nil {
		return b.String(), append(errs, err)
	}

	return string(out), errs
}
