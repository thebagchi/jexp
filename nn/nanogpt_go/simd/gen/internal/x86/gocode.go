package x86

import (
	"fmt"
	"slices"
	"sort"
	"strings"

	"github.com/thebagchi/jexp/nn/nanogpt_go/simd/gen/internal/core"
)

// The Go types of a translated expression: a Go int (an index, a count, a constant), a
// Go bool (a condition), or a value V of the runtime; and the type of a DEFINE.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
const (
	TypInt  = "int"
	TypBool = "bool"
	TypV    = "V"
	TypFunc = "func"
)

// Scope is the variables of the body of an intrinsic or of a DEFINE: their Go types in
// the order of their first assignment, and the ones that are declared already (the
// parameters and the result).
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
type Scope struct {
	vars     map[string]string
	order    []string
	declared map[string]bool
	parent   *Scope
}

// NewScope gives an empty scope inside the parent.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func NewScope(parent *Scope) *Scope {
	return &Scope{
		vars: map[string]string{}, order: nil, declared: map[string]bool{}, parent: parent,
	}
}

// Lookup gives the Go type of a variable of the scope or of its parents.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func (s *Scope) Lookup(name string) (string, bool) {
	for sc := s; sc != nil; sc = sc.parent {
		if t, ok := sc.vars[name]; ok {
			return t, true
		}
	}

	return "", false
}

// Add adds a variable of a type to the scope.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func (s *Scope) Add(name, typ string) {
	if _, ok := s.vars[name]; !ok {
		s.order = append(s.order, name)
	}

	s.vars[name] = typ
}

// AddDeclared adds a variable that is declared already.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func (s *Scope) AddDeclared(name, typ string) {
	s.Add(name, typ)
	s.declared[name] = true
}

// Translator writes the Go body of the pseudocode of one intrinsic: rt is the runtime
// (its functions of values, and every name that it declares), consts the enum constants
// of the body, ret the conversion of the result (RESULT is the value); the operations of
// a fused intrinsic (fused) do not round.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
type Translator struct {
	rt     *Runtime
	fused  bool
	consts map[string]string
	scope  *Scope
	lines  []string
	depth  int
	cases  int
	ret    string
}

// NewTranslator gives a translator that uses the runtime.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func NewTranslator(rt *Runtime) *Translator {
	return &Translator{
		rt: rt, fused: false, consts: map[string]string{}, scope: nil, lines: nil,
		depth: 0, cases: 0, ret: "",
	}
}

// Linef writes one line at the current depth.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func (t *Translator) Linef(format string, args ...any) {
	t.lines = append(t.lines, strings.Repeat("\t", t.depth)+fmt.Sprintf(format, args...))
}

// GoName gives the Go name of a variable of the pseudocode: a name that Go, the
// runtime or the translation already uses gets an underscore at the end.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func (t *Translator) GoName(name string) string {
	if t.rt.names[name] || IsGoKeyword(name) || IsGoPredeclared(name) ||
		name == "math" || name == "args" || strings.HasPrefix(name, "sel") {
		return name + "_"
	}

	return name
}

// IsGoKeyword tells whether the name is a keyword of Go.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func IsGoKeyword(name string) bool {
	return slices.Contains(strings.Fields("break case chan const continue default defer "+
		"else fallthrough for func go goto if import interface map package range return "+
		"select struct switch type var"), name)
}

// IsGoPredeclared tells whether the name is a predeclared identifier of Go.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func IsGoPredeclared(name string) bool {
	return slices.Contains(strings.Fields("len cap int bool string byte max min copy clear "+
		"true false nil new make append print println panic real imag complex error any "+
		"iota close delete recover rune uint uintptr int8 int16 int32 int64 uint8 uint16 "+
		"uint32 uint64 float32 float64"), name)
}

// Body translates the statements of the body of an intrinsic in its scope, which holds
// the parameters and the result.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func (t *Translator) Body(stmts []*Stmt, scope *Scope) error {
	t.scope = scope
	t.Collect(stmts, scope)
	t.InferInts(stmts, scope)
	t.Declare(scope)
	t.DeclareConsts()

	return t.Stmts(stmts)
}

// Collect adds to the scope the variables that the statements assign (not inside the
// DEFINEs), the loop variables and the DEFINEs, and keeps the enum constants.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func (t *Translator) Collect(stmts []*Stmt, scope *Scope) {
	for _, s := range stmts {
		switch s.kind {
		case KindAssign:
			t.AddRoot(s.exprs[0], scope)
		case KindFor:
			if _, ok := scope.vars[s.name]; !ok {
				scope.Add(s.name, TypInt)
			}
		case KindDefine:
			scope.Add(s.name, TypFunc)

			continue
		case KindEnum:
			for _, e := range s.labels {
				t.consts[e[0].text] = e[1].text
			}
		}

		for _, b := range s.blocks {
			t.Collect(b, scope)
		}
	}
}

// AddRoot adds to the scope the variable at the root of an lvalue, as an int, unless it
// is there already, is the memory, or is a constant.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func (t *Translator) AddRoot(lhs *PNode, scope *Scope) {
	root := RootName(lhs)
	if _, ok := scope.vars[root]; !ok && root != "" && root != MemName && !t.IsConst(root) {
		scope.Add(root, TypInt)
	}
}

// IsConst tells whether the name is an enum constant of the body or a constant of the
// runtime.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func (t *Translator) IsConst(name string) bool {
	_, local := t.consts[name]

	return local || t.rt.ConstName(name) != ""
}

// RootName gives the variable at the root of an lvalue (x of x[3:0], x.word[1]).
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func RootName(n *PNode) string {
	for n != nil {
		switch n.kind {
		case KindName:
			return n.text
		case KindSlice, KindIndex, KindField:
			n = n.kids[0]
		default:
			return ""
		}
	}

	return ""
}

// InferInts makes V each int variable of the scope that is read or written in part, or
// assigned a value that is not an int; what is left is Go ints: indexes and counts.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func (t *Translator) InferInts(stmts []*Stmt, scope *Scope) {
	Walk(stmts, func(n *PNode) {
		if IsPart(n) {
			if root := RootName(n); scope.vars[root] == TypInt {
				scope.vars[root] = TypV
			}
		}
	})

	for changed := true; changed; {
		changed = false

		WalkStmts(stmts, func(s *Stmt) {
			if s.kind != KindAssign || s.exprs[0].kind != KindName ||
				scope.vars[s.exprs[0].text] != TypInt {
				return
			}

			if _, typ, err := t.Expr(AssignedValue(s)); err != nil || typ != TypInt {
				scope.vars[s.exprs[0].text] = TypV
				changed = true
			}
		})
	}
}

// IsPart tells whether an expression is a part of a value: a bit slice, an index or a
// field.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func IsPart(n *PNode) bool {
	return n.kind == KindSlice || n.kind == KindIndex || n.kind == KindField
}

// AssignedValue gives the value that an assignment stores: the right side, or for an
// operator assignment (x += y) the operation.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func AssignedValue(s *Stmt) *PNode {
	if s.op == ":=" {
		return s.exprs[1]
	}

	return &PNode{kind: KindBinary, text: strings.TrimSuffix(s.op, "="), kids: s.exprs[:2]}
}

// WalkStmts calls f for each statement, not inside DEFINEs.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func WalkStmts(stmts []*Stmt, f func(*Stmt)) {
	for _, s := range stmts {
		if s.kind == KindDefine {
			continue
		}

		f(s)

		for _, b := range s.blocks {
			WalkStmts(b, f)
		}
	}
}

// Walk calls f for each expression node of the statements, not inside DEFINEs.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func Walk(stmts []*Stmt, f func(*PNode)) {
	var visit func(n *PNode)

	visit = func(n *PNode) {
		if n == nil {
			return
		}

		f(n)

		for _, k := range n.kids {
			visit(k)
		}
	}

	WalkStmts(stmts, func(s *Stmt) {
		for _, e := range s.exprs {
			visit(e)
		}

		for _, l := range s.labels {
			for _, e := range l {
				visit(e)
			}
		}
	})
}

// Declare writes the declarations of the variables of the scope, and uses all of them,
// so that Go accepts a variable that the pseudocode only writes.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func (t *Translator) Declare(scope *Scope) {
	var names []string

	for _, name := range scope.order {
		goName := t.GoName(name)
		names = append(names, goName)

		if scope.declared[name] {
			continue
		}

		switch scope.vars[name] {
		case TypFunc:
			t.Linef("var %s func(...V) V", goName)
		case TypInt:
			t.Linef("var %s int", goName)
		default:
			t.Linef("%s := Var()", goName)
		}
	}

	if len(names) > 0 {
		t.Linef("%s_ = %s", strings.Repeat("_, ", len(names)-1), strings.Join(names, ", "))
	}
}

// DeclareConsts writes the enum constants of the body.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func (t *Translator) DeclareConsts() {
	names := make([]string, 0, len(t.consts))
	for name := range t.consts {
		names = append(names, name)
	}

	sort.Strings(names)

	for _, name := range names {
		t.Linef("const %s = %s", t.GoName(name), t.consts[name])
	}
}

// Stmts writes statements, up to a RETURN or a BREAK: the data has a few statements
// after them, which never run.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func (t *Translator) Stmts(stmts []*Stmt) error {
	for _, s := range stmts {
		if err := t.Stmt(s); err != nil {
			return err
		}

		if s.kind == KindReturn || s.kind == KindBreak {
			break
		}
	}

	return nil
}

// Stmt writes one statement.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func (t *Translator) Stmt(s *Stmt) error {
	switch s.kind {
	case KindAssign:
		return t.Assign(s)
	case KindCall:
		return t.CallStmt(s.exprs[0])
	case KindIf:
		return t.If(s)
	case KindFor:
		return t.For(s)
	case KindWhile:
		return t.While(s)
	case KindCase:
		return t.Case(s)
	case KindDefine:
		return t.Define(s)
	case KindReturn:
		return t.Return(s)
	case KindBreak:
		t.Linef("break")
	}

	return nil
}

// Assign writes an assignment: to a whole variable, to a part of one, or to memory.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func (t *Translator) Assign(s *Stmt) error {
	code, typ, err := t.Expr(AssignedValue(s))
	if err != nil {
		return err
	}

	if lhs := s.exprs[0]; lhs.kind == KindName {
		return t.AssignVar(lhs.text, code, typ)
	}

	p, err := t.Place(s.exprs[0])
	if err != nil {
		return err
	}

	return t.AssignPlace(p, AsV(code, typ))
}

// AssignVar writes an assignment of the code of a type to a whole variable.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func (t *Translator) AssignVar(name, code, typ string) error {
	vt, ok := t.scope.Lookup(name)

	switch {
	case !ok || vt == TypFunc:
		return fmt.Errorf("%w: assignment to %s", core.ErrPseudo, name)
	case vt == TypInt:
		t.Linef("%s = %s", t.GoName(name), AsInt(code, typ))
	default:
		t.Linef("%s = %s", t.GoName(name), AsV(code, typ))
	}

	return nil
}

// AssignPlace writes an assignment of a value to a part of a variable, or to memory.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func (t *Translator) AssignPlace(p Place, value string) error {
	switch {
	case p.mem:
		hi, lo := p.Addrs()
		t.Linef("StoreK(%s, %s, %s, %s)", hi, lo, value, p.Kind())
	case !p.isVar:
		return fmt.Errorf("%w: assignment to an expression", core.ErrPseudo)
	case p.rev:
		value = fmt.Sprintf("ReverseBits(%s, %s-%s+1)", value, p.hi, p.Lo())

		t.Linef("%s = %s.Set(%s, %s, %s)", p.base, p.base, p.hi, p.Lo(), value)
	case p.hi == "":
		t.Linef("%s = %s", p.base, value)
	case p.kind != "":
		t.Linef("%s = %s.SetK(%s, %s, %s, %s)", p.base, p.base, p.hi, p.Lo(), value,
			p.kind)
	default:
		t.Linef("%s = %s.Set(%s, %s, %s)", p.base, p.base, p.hi, p.Lo(), value)
	}

	return nil
}

// If writes an IF statement.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func (t *Translator) If(s *Stmt) error {
	for k, cond := range s.exprs {
		c, err := t.Cond(cond)
		if err != nil {
			return err
		}

		if k == 0 {
			t.Linef("if %s {", c)
		} else {
			t.Linef("} else if %s {", c)
		}

		if err := t.Indented(s.blocks[k]); err != nil {
			return err
		}
	}

	if len(s.blocks) > len(s.exprs) {
		t.Linef("} else {")

		if err := t.Indented(s.blocks[len(s.exprs)]); err != nil {
			return err
		}
	}

	t.Linef("}")

	return nil
}

// Indented writes the statements one level deeper.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func (t *Translator) Indented(stmts []*Stmt) error {
	t.depth++
	defer func() {
		t.depth--
	}()

	return t.Stmts(stmts)
}

// Closed writes the statements of a block one level deeper and closes the block.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func (t *Translator) Closed(stmts []*Stmt) error {
	if err := t.Indented(stmts); err != nil {
		return err
	}

	t.Linef("}")

	return nil
}

// For writes a FOR loop: over a Go int, or over a value when the body uses the bits of
// the loop variable.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func (t *Translator) For(s *Stmt) error {
	if typ, _ := t.scope.Lookup(s.name); typ != TypInt {
		return t.ForV(s)
	}

	from, err := t.IntExpr(s.exprs[0])
	if err != nil {
		return err
	}

	to, err := t.IntExpr(s.exprs[1])
	if err != nil {
		return err
	}

	cmp, step := "<=", "++"
	if s.op == StepDownto {
		cmp, step = ">=", "--"
	}

	name := t.GoName(s.name)
	t.Linef("for %s = %s; %s %s %s; %s%s {", name, from, name, cmp, to, name, step)

	return t.Closed(s.blocks[0])
}

// ForV writes a FOR loop over a value.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func (t *Translator) ForV(s *Stmt) error {
	from, err := t.VExpr(s.exprs[0])
	if err != nil {
		return err
	}

	to, err := t.VExpr(s.exprs[1])
	if err != nil {
		return err
	}

	cmp, step := "Le", "Add"
	if s.op == StepDownto {
		cmp, step = "Ge", "Sub"
	}

	name := t.GoName(s.name)
	t.Linef("for %s = %s; %s(%s, %s).B(); %s = %s(%s, N(1)) {",
		name, from, cmp, name, to, name, step, name)

	return t.Closed(s.blocks[0])
}

// While writes a DO WHILE loop.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func (t *Translator) While(s *Stmt) error {
	c, err := t.Cond(s.exprs[0])
	if err != nil {
		return err
	}

	t.Linef("for %s {", c)

	return t.Closed(s.blocks[0])
}

// Case writes a CASE statement as a switch on conditions, so that labels with the same
// value do not clash.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func (t *Translator) Case(s *Stmt) error {
	if slices.ContainsFunc(s.labels, IsClassLabel) {
		return fmt.Errorf("%w: CASE on the class of a float", core.ErrPseudo)
	}

	subject, err := t.IntExpr(s.exprs[0])
	if err != nil {
		return err
	}

	t.cases++
	sel := fmt.Sprintf("sel%d", t.cases)

	t.Linef("switch %s := %s; {", sel, subject)

	hasDefault := false

	for k, labels := range s.labels {
		isDefault, err := t.CaseLabel(sel, labels[0])
		if err != nil {
			return err
		}

		hasDefault = hasDefault || isDefault

		if err := t.Indented(s.blocks[k]); err != nil {
			return err
		}
	}

	if !hasDefault {
		t.Linef("default:")
		t.Linef("\t_ = %s", sel)
	}

	t.Linef("}")

	return nil
}

// IsClassLabel tells whether the labels of a CASE arm are a class of a float (QNAN_TOKEN).
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func IsClassLabel(labels []*PNode) bool {
	return labels[0].kind == KindName && strings.HasSuffix(labels[0].text, "_TOKEN")
}

// CaseLabel writes the label of a CASE arm on the subject sel, and tells whether it is the
// DEFAULT arm.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func (t *Translator) CaseLabel(sel string, label *PNode) (bool, error) {
	if label.kind == KindName && label.text == "DEFAULT" {
		t.Linef("default:")

		return true, nil
	}

	code, typ, err := t.Expr(label)
	if err != nil {
		return false, err
	}

	if typ == TypInt {
		t.Linef("case %s == %s:", sel, code)
	} else {
		t.Linef("case Eq(N(%s), %s).B():", sel, AsV(code, typ))
	}

	return false, nil
}

// Define writes a DEFINE as a closure of values with a value result. The variables
// that it assigns are its own, even when the body of the intrinsic has the same names.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
//   - 2026-12-19 10:31: quantized matrices, Q1_0, SWAR decoders, var blocks
func (t *Translator) Define(s *Stmt) error {
	var (
		outer = t.scope
		inner = NewScope(outer)
	)

	t.Linef("%s = func(args ...V) V {", t.GoName(s.name))
	t.depth++

	for i, p := range s.params {
		inner.AddDeclared(p, TypV)
		t.Linef("%s := args[%d]", t.GoName(p), i)
	}

	t.scope = inner
	t.Collect(s.blocks[0], inner)
	t.InferInts(s.blocks[0], inner)
	t.Declare(inner)

	err := t.Stmts(s.blocks[0])
	if err == nil && !Terminates(s.blocks[0]) {
		t.Linef("return Var()")
	}

	t.scope = outer
	t.depth--
	t.Linef("}")

	return err
}

// Terminates tells whether a block ends in a statement that Go knows does not fall
// through: a return, or an IF with an ELSE whose blocks all terminate.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func Terminates(stmts []*Stmt) bool {
	if len(stmts) == 0 {
		return false
	}

	// Stmts writes nothing after a RETURN, so a RETURN anywhere in the block ends it.
	last := stmts[len(stmts)-1]

	for _, s := range stmts {
		if s.kind == KindReturn {
			return true
		}
	}

	if last.kind != KindIf || len(last.blocks) == len(last.exprs) {
		return false
	}

	for _, b := range last.blocks {
		if !Terminates(b) {
			return false
		}
	}

	return true
}

// Return writes a RETURN: the result of a DEFINE, or of the intrinsic.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func (t *Translator) Return(s *Stmt) error {
	code, typ, err := t.Expr(s.exprs[0])
	if err != nil {
		return err
	}

	if t.scope.parent != nil {
		t.Linef("return %s", AsV(code, typ))

		return nil
	}

	if t.ret == "" {
		return fmt.Errorf("%w: RETURN in a void intrinsic", core.ErrPseudo)
	}

	t.Linef("return %s", strings.ReplaceAll(t.ret, "RESULT", AsV(code, typ)))

	return nil
}

// CallStmt writes a call whose result the pseudocode drops.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func (t *Translator) CallStmt(n *PNode) error {
	code, typ, err := t.Expr(n)
	if err != nil {
		return err
	}

	if typ == "" {
		t.Linef("%s", code)
	} else {
		t.Linef("_ = %s", code)
	}

	return nil
}
