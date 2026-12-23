package x86

import (
	"fmt"
	"go/ast"
	"go/parser"
	"go/token"
	"path/filepath"
	"regexp"
	"strconv"
	"strings"

	"github.com/thebagchi/jexp/nn/nanogpt_go/simd/gen/internal/core"
)

// RtFunc is a function of the runtime that the pseudocode can call: its number of
// value parameters (-1 when it takes any number), and whether it gives a value.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
type RtFunc struct {
	params int
	result bool
}

// Runtime is what the translation knows of the runtime package: its functions of
// values by name, the names of its functions of no parameters (which the pseudocode
// reads as names, such as MXCSR), its constants, and every name that it declares.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
type Runtime struct {
	funcs  map[string]RtFunc
	values map[string]bool
	consts map[string]bool
	names  map[string]bool
}

// ConstName gives the Go name of a constant of the pseudocode (_CMP_EQ_OQ is CMP_EQ_OQ),
// empty when the runtime has none.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func (rt *Runtime) ConstName(name string) string {
	if goName := strings.TrimLeft(name, "_"); rt.consts[goName] {
		return goName
	}

	return ""
}

// LoadRuntime reads the runtime from the Go files of dir that are not generated.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func LoadRuntime(dir string) (*Runtime, error) {
	files, err := core.Glob(filepath.Join(dir, "*.go"))
	if err != nil {
		return nil, err
	}

	var (
		rt = &Runtime{
			funcs:  map[string]RtFunc{},
			values: map[string]bool{},
			consts: map[string]bool{},
			names:  map[string]bool{},
		}
		fset = token.NewFileSet()
	)

	for _, path := range files {
		if strings.HasSuffix(path, "_test.go") {
			continue
		}

		f, err := parser.ParseFile(fset, path, nil, parser.ParseComments)
		if err != nil {
			return nil, fmt.Errorf("runtime: %w", err)
		}

		if !ast.IsGenerated(f) {
			rt.Add(f)
		}
	}

	return rt, nil
}

// Add adds the declarations of a file of the runtime.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func (rt *Runtime) Add(f *ast.File) {
	for _, d := range f.Decls {
		switch d := d.(type) {
		case *ast.FuncDecl:
			rt.AddFunc(d)
		case *ast.GenDecl:
			rt.AddGen(d)
		}
	}
}

// AddFunc adds a function of the runtime; a method is not one.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func (rt *Runtime) AddFunc(d *ast.FuncDecl) {
	if d.Recv != nil {
		return
	}

	rt.names[d.Name.Name] = true

	if params, result, ok := ValueSignature(d.Type); ok {
		rt.funcs[d.Name.Name] = RtFunc{params: params, result: result}

		if params == 0 && result {
			rt.values[d.Name.Name] = true
		}
	}
}

// AddGen adds the types, constants and variables of a declaration of the runtime.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func (rt *Runtime) AddGen(d *ast.GenDecl) {
	for _, s := range d.Specs {
		switch s := s.(type) {
		case *ast.TypeSpec:
			rt.names[s.Name.Name] = true
		case *ast.ValueSpec:
			for _, n := range s.Names {
				rt.names[n.Name] = true
				rt.consts[n.Name] = rt.consts[n.Name] || d.Tok == token.CONST
			}
		}
	}
}

// ValueSignature tells whether a function takes only values (or ...V) and gives no
// result or one value; it gives the number of parameters (-1 for ...V).
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func ValueSignature(ft *ast.FuncType) (int, bool, bool) {
	params, ok := ValueParams(ft.Params)
	if !ok {
		return 0, false, false
	}

	if ft.Results == nil || len(ft.Results.List) == 0 {
		return params, false, true
	}

	if len(ft.Results.List) == 1 && len(ft.Results.List[0].Names) <= 1 &&
		IsValueType(ft.Results.List[0].Type) {
		return params, true, true
	}

	return 0, false, false
}

// ValueParams gives the number of parameters of a function (-1 for ...V), and whether
// all of them are values.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func ValueParams(list *ast.FieldList) (int, bool) {
	params := 0

	for _, f := range list.List {
		count := max(len(f.Names), 1)

		if el, ok := f.Type.(*ast.Ellipsis); ok && IsValueType(el.Elt) {
			params = -1

			continue
		}

		if !IsValueType(f.Type) {
			return 0, false
		}

		params += count
	}

	return params, true
}

// IsValueType tells whether a type is V, the value of the runtime.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func IsValueType(e ast.Expr) bool {
	id, ok := e.(*ast.Ident)

	return ok && id.Name == TypV
}

// GoType is the Go type of a parameter or of the result of an intrinsic: its name, its
// bits, the kind of its value, and whether it is a vector or a pointer.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
type GoType struct {
	name string
	bits int
	kind string
	vec  bool
	ptr  bool
}

// CScalars gives the Go type and bits of each scalar C type of the Intel data.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func CScalars() map[string]GoType {
	scalar := func(name string, bits int) GoType {
		return GoType{name: name, bits: bits, kind: "", vec: false, ptr: false}
	}

	return map[string]GoType{
		"float":            scalar(GoFloat32, DwordBits),
		"double":           scalar(GoFloat64, QwordBits),
		"_Float16":         scalar(GoF16, WordBits),
		"__bf16":           scalar(GoBF16, WordBits),
		"__bfloat16":       scalar(GoBF16, WordBits),
		CInt:               scalar("int32", DwordBits),
		"__int32":          scalar("int32", DwordBits),
		"unsigned int":     scalar("uint32", DwordBits),
		"unsigned":         scalar("uint32", DwordBits),
		"unsigned __int32": scalar("uint32", DwordBits),
		"__int64":          scalar("int64", QwordBits),
		"long long":        scalar("int64", QwordBits), //nolint:dupword // a C type
		"unsigned __int64": scalar("uint64", QwordBits),
		"size_t":           scalar("uint64", QwordBits),
		"unsigned long":    scalar("uint64", QwordBits),
		"short":            scalar("int16", WordBits),
		"__int16":          scalar("int16", WordBits),
		"unsigned short":   scalar("uint16", WordBits),
		"char":             scalar("int8", ByteBits),
		"__int8":           scalar("int8", ByteBits),
		"unsigned char":    scalar("uint8", ByteBits),
		"__mmask8":         scalar("uint8", ByteBits),
		"__mmask16":        scalar("uint16", WordBits),
		"__mmask32":        scalar("uint32", DwordBits),
		"__mmask64":        scalar("uint64", QwordBits),
	}
}

// GoTypeOf gives the Go type of a C type of the Intel data, with the kind of its
// element type.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func GoTypeOf(ctype, etype string) (GoType, error) {
	c := strings.Join(strings.Fields(strings.ReplaceAll(ctype, "const", " ")), " ")
	c = strings.TrimPrefix(c, "expr ")

	switch {
	case strings.HasSuffix(c, "*"):
		return GoType{name: "[]byte", bits: 0, kind: "", vec: false, ptr: true}, nil
	case strings.HasPrefix(c, "_MM_") || strings.HasPrefix(c, "_CMP_"):
		// The enums of the immediates.
		c = CInt
	}

	for _, bits := range []int{64, 128, 256, 512} {
		if c == fmt.Sprintf("__m%d", bits) ||
			strings.HasPrefix(c, fmt.Sprintf("__m%d", bits)) &&
				len(c) <= len(fmt.Sprintf("__m%dbh", bits)) {
			return GoType{
				name: fmt.Sprintf("M%d", bits),
				bits: bits,
				kind: EtypeKind(etype),
				vec:  true,
				ptr:  false,
			}, nil
		}
	}

	t, ok := CScalars()[c]
	if !ok {
		return GoType{}, fmt.Errorf("%w: type %s", core.ErrPseudo, ctype)
	}

	t.kind = ScalarKind(t, etype)

	return t, nil
}

// The kinds of the runtime (the Kind constants) as Go code, the Go types of the floats,
// and the C type int.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
const (
	RtKU      = "KU"
	RtKF16    = "KF16"
	RtKBF16   = "KBF16"
	RtKF32    = "KF32"
	RtKF64    = "KF64"
	GoFloat32 = "float32"
	GoFloat64 = "float64"
	GoF16     = "F16"
	GoBF16    = "BF16"
	CInt      = "int"
)

// EtypeKind gives the kind of the runtime of an element type of the Intel data.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func EtypeKind(etype string) string {
	switch etype {
	case "FP16":
		return RtKF16
	case GoBF16:
		return RtKBF16
	case "FP32":
		return RtKF32
	case "FP64":
		return RtKF64
	case "SI8", "SI16", "SI32", "SI64":
		return "KS" + strings.TrimPrefix(etype, "SI")
	}

	return RtKU
}

// ScalarKind gives the kind of a scalar: the kind of its element type when that has the
// bits of the scalar, else the kind of its Go type.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func ScalarKind(t GoType, etype string) string {
	k := EtypeKind(etype)
	if bits, err := strconv.Atoi(strings.TrimLeft(k, "KSFBU")); err == nil && bits == t.bits {
		return k
	}

	switch t.name {
	case GoFloat32:
		return RtKF32
	case GoFloat64:
		return RtKF64
	case GoF16:
		return RtKF16
	case GoBF16:
		return RtKBF16
	case "int8", "int16", "int32", "int64":
		return "KS" + strings.TrimPrefix(t.name, "int")
	}

	return RtKU
}

// In gives the statement that makes the value of a parameter from its Go value.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func (t GoType) In(name string) string {
	switch {
	case t.vec:
		return fmt.Sprintf("%s := FromBytes(%s[:], %s)", name, name, t.kind)
	case t.ptr:
		return fmt.Sprintf("%s := Ptr(%s)", name, name)
	case t.name == GoFloat32:
		return fmt.Sprintf("%s := FromUint(uint64(math.Float32bits(%s)), %d, %s)",
			name, name, t.bits, t.kind)
	case t.name == GoFloat64:
		return fmt.Sprintf("%s := FromUint(math.Float64bits(%s), %d, %s)",
			name, name, t.bits, t.kind)
	}

	return fmt.Sprintf("%s := FromUint(uint64(%s), %d, %s)", name, name, t.bits, t.kind)
}

// Out gives the expression that makes the Go result from the value RESULT.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func (t GoType) Out() string {
	switch {
	case t.vec:
		return fmt.Sprintf("To%s(RESULT, %s)", t.name, t.kind)
	case t.name == GoFloat32:
		return fmt.Sprintf("math.Float32frombits(uint32(ToUint(RESULT, %d, %s)))",
			t.bits, t.kind)
	case t.name == GoFloat64:
		return fmt.Sprintf("math.Float64frombits(ToUint(RESULT, %d, %s))", t.bits, t.kind)
	}

	return fmt.Sprintf("%s(ToUint(RESULT, %d, %s))", t.name, t.bits, t.kind)
}

// GoFunc is the Go equivalent of one intrinsic: the intrinsic, its name, doc comment,
// parameters, result type, and the code of its function.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
type GoFunc struct {
	in     *Intrinsic
	name   string
	doc    []string
	params []string
	args   []string
	result string
	code   string
}

// GoFuncName gives the name of the Go equivalent of an intrinsic, which is the name of
// its macro: the feature, then the intrinsic, in capital snake case.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func GoFuncName(in *Intrinsic) string {
	feature := strings.TrimSuffix(FileOf(FeatureOf(in)), ".h")

	return strings.ToUpper(feature + "_" + strings.TrimLeft(in.name, "_"))
}

// PseudoFixes are corrections of the pseudocode of the Intel data, by intrinsic: the text
// to replace and its replacement. Each one makes the Go equivalent agree with the
// instruction (the hardware test of the generator found them).
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func PseudoFixes() map[string][][2]string {
	// The conversions of unsigned integers call the conversions of signed ones.
	unsigned := func(bits string) [][2]string {
		return [][2]string{
			{"Convert_Int" + bits + "_To_FP32", "Convert_UInt" + bits + "_To_FP32"},
		}
	}

	// VCVTPS2PH rounds in the mode of its immediate, which the pseudocode does not use.
	rounding := func(arg, imm string) [][2]string {
		return [][2]string{{
			"Convert_FP32_To_FP16(" + arg + ")",
			"Convert_FP32_To_FP16_Rounding(" + arg + ", " + imm + ")",
		}}
	}

	return map[string][][2]string{
		// The polynomial of the quadword takes all its 64 bits.
		"_mm_crc32_u64": {
			{"tmp3[95:0] := tmp1[31:0] << 32", "tmp3[95:0] := tmp1[63:0] << 32"},
		},
		"_mm_cvtpu8_ps":   unsigned("8"),
		"_mm_cvtpu16_ps":  unsigned("16"),
		"_mm_cvtps_ph":    rounding("a[l+31:l]", "imm8"),
		"_mm256_cvtps_ph": rounding("a[l+31:l]", "imm8"),
		"_cvtss_sh":       rounding("a[31:0]", "rounding"),
	}
}

// EtypeFixes are corrections of the element types of the parameters of the Intel data,
// by intrinsic and parameter: the shifts right of MMX are arithmetic.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func EtypeFixes() map[string]string {
	return map[string]string{
		"_mm_srai_pi16.a": "SI16",
		"_mm_srai_pi32.a": "SI32",
	}
}

// EtypeOf gives the element type of a parameter of an intrinsic with its correction.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func EtypeOf(in *Intrinsic, p Param) string {
	if e, ok := EtypeFixes()[in.name+"."+p.name]; ok {
		return e
	}

	return p.etype
}

// StrCompare matches the string compares of SSE4.2 (_mm_cmpistri, _mm_cmpestrm), whose
// pseudocode in the data compares the wrong elements: the runtime has PCMPxSTRx.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
var (
	StrCompare = regexp.MustCompile(`^_mm_cmp([ei])str([acimosz])$`)
)

// The approximations of SSE and AVX (RCPPS, RSQRTPS), which read a denormal input as a
// zero and write a denormal result as a zero: the pseudocode gives the exact values.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
var (
	Approx       = regexp.MustCompile(`^_mm(256)?_(rcp|rsqrt)_(ps|ss)$`)
	ApproxInput  = regexp.MustCompile(`(1\.0 / (?:SQRT\()?)(a\[[^\]]+\])`)
	ApproxResult = regexp.MustCompile(`(?m)^(\s*dst\[[^\]]+\] := )(.*1\.0 / .*)$`)
)

// PseudoOf gives the pseudocode of an intrinsic with its corrections.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func PseudoOf(in *Intrinsic) string {
	if Approx.MatchString(in.name) {
		text := ApproxInput.ReplaceAllString(in.op, "${1}DAZ(${2})")

		return ApproxResult.ReplaceAllString(text, "${1}FTZ(${2})")
	}

	if m := StrCompare.FindStringSubmatch(in.name); m != nil {
		var args []string
		for _, p := range in.params {
			args = append(args, p.name)
		}

		return fmt.Sprintf("%s := PCMP%sSTR%s(%s)", in.ret.name, strings.ToUpper(m[1]),
			strings.ToUpper(m[2]), strings.Join(args, ", "))
	}

	text := in.op
	for _, fix := range PseudoFixes()[in.name] {
		text = strings.ReplaceAll(text, fix[0], fix[1])
	}

	return text
}

// IsFused tells whether an intrinsic is a fused multiply-add, whose operations do not
// round.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func IsFused(in *Intrinsic) bool {
	names := make([]string, 0, 1+len(in.instrs))
	names = append(names, strings.ToLower(in.name))

	for _, ins := range in.instrs {
		names = append(names, strings.ToLower(ins.name))
	}

	for _, name := range names {
		for _, word := range []string{"fmadd", "fmsub", "fnmadd", "fnmsub", "fcmadd"} {
			if strings.Contains(name, word) {
				return true
			}
		}
	}

	return false
}

// GoFuncOf translates the pseudocode of an intrinsic to its Go equivalent.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
//   - 2026-12-19 10:31: quantized matrices, Q1_0, SWAR decoders, var blocks
func GoFuncOf(rt *Runtime, in *Intrinsic) (GoFunc, error) {
	stmts, err := ParsePseudo(PseudoOf(in))
	if err != nil {
		return GoFunc{}, err
	}

	if len(stmts) == 0 {
		return GoFunc{}, fmt.Errorf("%w: no operation", core.ErrPseudo)
	}

	var (
		t     = NewTranslator(rt)
		scope = NewScope(nil)
		f     = GoFunc{
			in:     in,
			name:   GoFuncName(in),
			doc:    GoDoc(in),
			params: nil,
			args:   nil,
			result: "",
			code:   "",
		}
	)

	ins, err := t.Signature(&f, scope)
	if err != nil {
		return GoFunc{}, err
	}

	t.depth, t.fused = 2, IsFused(in)
	for _, line := range ins {
		t.Linef("%s", line)
	}

	if err := t.Body(stmts, scope); err != nil {
		return GoFunc{}, err
	}

	if t.ret != "" && !Terminates(stmts) {
		t.Linef("return %s", strings.ReplaceAll(t.ret, "RESULT", t.GoName(in.ret.name)))
	}

	var (
		head = fmt.Sprintf(
			"func %s(%s) %s {",
			f.name,
			strings.Join(f.params, ", "),
			f.result,
		)
		lines = append(append(append([]string{head, "\t{"}, t.lines...), "\t}"), "}")
	)

	f.code = strings.Join(append(f.doc, lines...), "\n")

	return f, nil
}

// Signature sets the parameters, arguments and result type of the Go equivalent f and
// the conversion of its result, adds the parameters and the result to the scope, and
// gives the statements that make their values.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func (t *Translator) Signature(f *GoFunc, scope *Scope) ([]string, error) {
	var (
		in  = f.in
		ins []string
	)

	for _, p := range in.params {
		if p.IsVoid() && p.name == "" {
			continue
		}

		typ, err := GoTypeOf(p.ctype, EtypeOf(in, p))
		if err != nil {
			return nil, err
		}

		if p.IsImm() && !typ.ptr {
			// An immediate is bits, which the pseudocode reads in parts (imm8[7:0]).
			typ.kind = RtKU
		}

		name := t.GoName(p.name)
		f.params = append(f.params, name+" "+typ.name)
		f.args = append(f.args, name)
		ins = append(ins, typ.In(name))
		scope.AddDeclared(p.name, TypV)
	}

	if in.ret.IsVoid() {
		return ins, nil
	}

	typ, err := GoTypeOf(in.ret.ctype, in.ret.etype)
	if err != nil {
		return nil, err
	}

	f.result, t.ret = typ.name, typ.Out()

	if _, isParam := scope.vars[in.ret.name]; !isParam {
		ret, bits := t.GoName(in.ret.name), max(typ.bits, 1)
		ins = append(ins, fmt.Sprintf("%s := Vec(%d, %s)", ret, bits, typ.kind))
		scope.AddDeclared(in.ret.name, TypV)
	}

	return ins, nil
}

// GoDoc gives the doc comment of the Go equivalent of an intrinsic.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
//   - 2026-12-18 00:17: Fix the SIMD generator and remove the Intel and Arm descriptions
//   - 2026-12-19 10:31: quantized matrices, Q1_0, SWAR decoders, var blocks
func GoDoc(in *Intrinsic) []string {
	text := GoFuncName(in) + " does the same as the intrinsic " + in.name + " (" +
		InstrList(in) + ")."

	var (
		lines = core.Wrap(text, GoDocWidth)
		out   = make([]string, 0, len(lines))
	)

	for _, line := range lines {
		out = append(out, "// "+line)
	}

	return out
}

// GoDocWidth is the width of the text of a doc comment.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
const (
	GoDocWidth = 88
)

// Call gives the facade call of the function.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func (f GoFunc) Call() string {
	call := "internal." + f.name + "(" + strings.Join(f.args, ", ") + ")"
	if f.result == "" {
		return call
	}

	return "return " + call
}

// Name gives the name of the function.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func (f GoFunc) Name() string {
	return f.name
}

// Doc gives the doc comment of the function.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func (f GoFunc) Doc() string {
	return strings.Join(f.doc, "\n")
}

// Params gives the parameter list of the function.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func (f GoFunc) Params() string {
	return strings.Join(f.params, ", ")
}

// Result gives the result type of the function, empty for none.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func (f GoFunc) Result() string {
	return f.result
}

// Code gives the code of the function.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func (f GoFunc) Code() string {
	return f.code
}
