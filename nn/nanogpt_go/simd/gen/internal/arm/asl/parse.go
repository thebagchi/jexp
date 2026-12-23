package asl

import (
	"fmt"
	"strings"

	"github.com/thebagchi/jexp/nn/nanogpt_go/simd/gen/internal/core"
)

// The line of the end of the text (after every line), and the quotes of a bit string.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
const (
	EndLine = 1 << 30
	Quotes  = 2
)

// DeclEndAt is the place of the token after the name of a declaration of a type name.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
const (
	DeclEndAt = 2
)

// The kinds of a token of ASL, the pseudocode of the Arm architecture.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
const (
	EOF = iota
	Ident
	Number
	BitString
	Punct
)

// The operators, types and functions of ASL that the parser and the translator name.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
const (
	EOR   = "EOR"
	DIV   = "DIV"
	MOD   = "MOD"
	TBits = "bits"
	TBit  = "bit"
	Elem  = "Elem"
	Mem   = "Mem"
	Vpart = "Vpart"
)

// Token is one token of ASL: its kind, its text, its line and column, and whether
// white space comes before it.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
type Token struct {
	kind  int
	text  string
	line  int
	col   int
	space bool
}

// Puncts gives the operators and marks of ASL, the longest first.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func Puncts() []string {
	return []string{
		"==", "!=", "<=", ">=", "&&", "||", "<<", ">>", "++",
		"(", ")", "[", "]", "{", "}", ",", ";", "=", "<", ">", "+", "-", "*", "/", "^",
		"!", ":", ".",
	}
}

// LexAsl splits ASL into tokens. A comment runs from // to the end of the line.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func LexAsl(text string) ([]Token, error) {
	var out []Token

	for ln, line := range strings.Split(text, "\n") {
		if i := strings.Index(line, "//"); i >= 0 {
			line = line[:i]
		}

		toks, err := LexAslLine(line, ln+1)
		if err != nil {
			return nil, err
		}

		out = append(out, toks...)
	}

	end := Token{kind: EOF, text: "", line: EndLine, col: 0, space: true}

	return append(out, end), nil
}

// LexAslLine splits one line of ASL into tokens.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
//   - 2026-12-19 10:31: quantized matrices, Q1_0, SWAR decoders, var blocks
func LexAslLine(line string, ln int) ([]Token, error) {
	var (
		out   []Token
		space = true
	)

	for i := 0; i < len(line); {
		c := line[i]
		if c == ' ' || c == '\t' || c == '\r' {
			space = true
			i++

			continue
		}

		var (
			tok = Token{kind: Punct, text: "", line: ln, col: i, space: space}
			n   = TokenLen(line[i:], &tok)
		)

		if n == 0 {
			return nil, fmt.Errorf("%w: line %d: %q", core.ErrAsl, ln, line[i:])
		}

		tok.text = line[i : i+n]
		out = append(out, tok)
		i += n
		space = false
	}

	return out, nil
}

// TokenLen gives the length of the token at the start of s and sets its kind, or 0.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func TokenLen(s string, tok *Token) int {
	switch c := s[0]; {
	case c == '\'':
		if end := strings.IndexByte(s[1:], '\''); end >= 0 {
			tok.kind = BitString

			return end + Quotes
		}

		return 0
	case IsAslIdentStart(c):
		tok.kind = Ident

		return SpanOf(s, IsAslIdentChar)
	case c >= '0' && c <= '9':
		tok.kind = Number

		return SpanOf(s, IsAslIdentChar)
	}

	for _, p := range Puncts() {
		if strings.HasPrefix(s, p) {
			return len(p)
		}
	}

	return 0
}

// SpanOf gives the length of the prefix of s whose bytes are all ok.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func SpanOf(s string, ok func(c byte) bool) int {
	n := 0
	for n < len(s) && ok(s[n]) {
		n++
	}

	return n
}

// IsAslIdentStart tells whether c starts a name.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func IsAslIdentStart(c byte) bool {
	return c == '_' || c >= 'a' && c <= 'z' || c >= 'A' && c <= 'Z'
}

// IsAslIdentChar tells whether c is in a name or a number.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func IsAslIdentChar(c byte) bool {
	return IsAslIdentStart(c) || c >= '0' && c <= '9'
}

// The kinds of a node of an ASL expression.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
const (
	Num    = iota // a number: text
	Bits          // a bit string: text, without the quotes
	Name          // a name: text
	Call          // a call: text is the function, args the arguments
	Index         // an indexed name, X[n]: text is the name, args the indices
	Slice         // a bit slice, x<hi:lo>: args are x, hi, lo (lo nil for one bit)
	Field         // a field, FPSR.QC: args[0] is the value, text the field
	Binary        // a binary operator: text, args the operands
	Unary         // a unary operator: text, args[0]
	Cond          // if c then a else b: args c, a, b
	Tuple         // (a, b): args; text ":" for the target <a, b> of a concatenation
)

// Node is one node of an ASL expression.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
type Node struct {
	kind int
	text string
	args []*Node
}

// The kinds of an ASL statement.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
const (
	Decl   = iota // a declaration: typ, names, rhs (may be nil)
	Assign        // an assignment: lhs, rhs
	Do            // a call: rhs
	IfStmt        // an if: conds and bodies, with the else body last when there is one
	For           // a loop: name, from, to, down, bodies[0]
	Case          // a case: rhs the subject, conds the labels of each arm (nil: otherwise)
)

// Type is the type of a declaration: bits(width), integer, boolean, bit or real, and
// whether it is a constant.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
type Type struct {
	name     string
	width    *Node
	constant bool
}

// Stmt is one ASL statement.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
type Stmt struct {
	kind   int
	typ    Type
	names  []string
	lhs    *Node
	rhs    *Node
	conds  [][]*Node
	bodies [][]*Stmt
	from   *Node
	to     *Node
	down   bool
	line   int
}

// Parser parses ASL tokens.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
type Parser struct {
	toks    []Token
	at      int
	noColon bool
}

// ParseAsl parses an ASL program into its statements.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func ParseAsl(text string) ([]*Stmt, error) {
	toks, err := LexAsl(text)
	if err != nil {
		return nil, err
	}

	p := &Parser{toks: toks, at: 0, noColon: false}

	stmts, err := p.Block(-1)
	if err != nil {
		return nil, err
	}

	if p.Peek().kind != EOF {
		return nil, p.Errorf("unexpected %q", p.Peek().text)
	}

	return stmts, nil
}

// Peek gives the next token.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func (p *Parser) Peek() Token {
	return p.toks[p.at]
}

// PeekAt gives the token k places ahead.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func (p *Parser) PeekAt(k int) Token {
	if p.at+k >= len(p.toks) {
		return p.toks[len(p.toks)-1]
	}

	return p.toks[p.at+k]
}

// Next takes the next token.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func (p *Parser) Next() Token {
	t := p.toks[p.at]
	if t.kind != EOF {
		p.at++
	}

	return t
}

// Is tells whether the next token has the text.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func (p *Parser) Is(text string) bool {
	t := p.Peek()

	return t.kind != EOF && t.kind != BitString && t.text == text
}

// Accept takes the next token when it has the text, and tells whether it did.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func (p *Parser) Accept(text string) bool {
	if p.Is(text) {
		p.Next()

		return true
	}

	return false
}

// Expect takes the next token, which must have the text.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func (p *Parser) Expect(text string) error {
	if !p.Accept(text) {
		return p.Errorf("want %q, have %q", text, p.Peek().text)
	}

	return nil
}

// Errorf gives an error at the next token.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func (p *Parser) Errorf(format string, args ...any) error {
	return fmt.Errorf(
		"%w: line %d: %s",
		core.ErrAsl,
		p.Peek().line,
		fmt.Sprintf(format, args...),
	)
}

// Block parses the statements that start in a column after col, on lines of their own.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func (p *Parser) Block(col int) ([]*Stmt, error) {
	var out []*Stmt

	first := -1

	for {
		t := p.Peek()
		if t.kind == EOF || t.col <= col || first >= 0 && t.col != first ||
			ArmWords()[t.text] && t.kind == Ident {
			return out, nil
		}

		first = t.col

		s, err := p.Stmt()
		if err != nil {
			return nil, err
		}

		if s != nil {
			out = append(out, s)
		}
	}
}

// ArmWords gives the words that end a block: the next arm of an if or a case.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func ArmWords() map[string]bool {
	return map[string]bool{"else": true, "elsif": true, "when": true, "otherwise": true}
}

// TypeWords gives the words that start a declaration.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func TypeWords() map[string]bool {
	return map[string]bool{
		TBits: true, "integer": true, "boolean": true, TBit: true, "real": true,
		"constant": true,
	}
}

// Stmt parses one statement.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func (p *Parser) Stmt() (*Stmt, error) {
	t := p.Peek()
	if t.kind == Ident {
		switch {
		case t.text == "if":
			return p.If()
		case t.text == "for":
			return p.For()
		case t.text == "case":
			return p.Case()
		case p.AtDecl():
			return p.Decl()
		}
	}

	return p.Simple()
}

// AtDecl tells whether a declaration starts at the next token: a type word, or a type
// name and the name of the declaration.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func (p *Parser) AtDecl() bool {
	if TypeWords()[p.Peek().text] {
		return true
	}

	return p.PeekAt(1).kind == Ident && IsDeclEnd(p.PeekAt(DeclEndAt).text)
}

// IsDeclEnd tells whether the text follows the name of a declaration: =, ; or ,.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func IsDeclEnd(text string) bool {
	return text == "=" || text == ";" || text == ","
}

// NewAslStmt gives a statement of the kind at the line.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func NewAslStmt(kind, line int) *Stmt {
	return &Stmt{
		kind: kind, typ: Type{name: "", width: nil, constant: false}, names: nil,
		lhs: nil, rhs: nil, conds: nil, bodies: nil, from: nil, to: nil, down: false,
		line: line,
	}
}

// Simple parses an assignment or a call, up to its semicolon.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func (p *Parser) Simple() (*Stmt, error) {
	line := p.Peek().line

	lhs, err := p.Expr()
	if err != nil {
		return nil, err
	}

	s := NewAslStmt(Do, line)
	s.rhs = lhs

	if p.Accept("=") {
		s.kind, s.lhs = Assign, lhs
		if s.rhs, err = p.Expr(); err != nil {
			return nil, err
		}
	}

	return s, p.Expect(";")
}

// Decl parses a declaration, such as bits(N) x = e; or integer a, b; with its semicolon.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func (p *Parser) Decl() (*Stmt, error) {
	s := NewAslStmt(Decl, p.Peek().line)
	if p.Accept("constant") {
		s.typ.constant = true
	}

	s.typ.name = p.Next().text
	if s.typ.name == TBits {
		if err := p.Expect("("); err != nil {
			return nil, err
		}

		w, err := p.Expr()
		if err != nil {
			return nil, err
		}

		s.typ.width = w

		if err := p.Expect(")"); err != nil {
			return nil, err
		}
	}

	for {
		s.names = append(s.names, p.Next().text)
		if !p.Accept(",") {
			break
		}
	}

	if p.Accept("=") {
		e, err := p.Expr()
		if err != nil {
			return nil, err
		}

		s.rhs = e
	}

	return s, p.Expect(";")
}

// Body parses the body of an if, an arm or a loop: one statement on the same line, or
// a block on the next lines after col.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func (p *Parser) Body(line, col int) ([]*Stmt, error) {
	if p.Peek().line == line && !ArmWords()[p.Peek().text] {
		s, err := p.Stmt()
		if err != nil {
			return nil, err
		}

		return []*Stmt{s}, nil
	}

	return p.Block(col)
}

// If parses an if statement with its elsif and else arms.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
//   - 2026-12-19 10:31: quantized matrices, Q1_0, SWAR decoders, var blocks
func (p *Parser) If() (*Stmt, error) {
	var (
		head = p.Next()
		s    = NewAslStmt(IfStmt, head.line)
	)

	for {
		cond, err := p.Expr()
		if err != nil {
			return nil, err
		}

		then := p.Peek()
		if err := p.Expect("then"); err != nil {
			return nil, err
		}

		body, err := p.Body(then.line, head.col)
		if err != nil {
			return nil, err
		}

		s.conds = append(s.conds, []*Node{cond})
		s.bodies = append(s.bodies, body)

		if !p.ArmHere("elsif", head) {
			break
		}

		p.Next()
	}

	if !p.ArmHere("else", head) {
		return s, nil
	}

	body, err := p.Else(head)
	if err != nil {
		return nil, err
	}

	s.bodies = append(s.bodies, body)

	return s, nil
}

// Else parses the else arm of the if of head: its body, or an if on the line of the else.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func (p *Parser) Else(head Token) ([]*Stmt, error) {
	at := p.Next()
	if !p.Is("if") || p.Peek().line != at.line {
		return p.Body(at.line, head.col)
	}

	inner, err := p.If()
	if err != nil {
		return nil, err
	}

	return []*Stmt{inner}, nil
}

// ArmHere tells whether the next token is the word of an arm of the if of head: in the
// column of head, or on the line of the statement before it.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func (p *Parser) ArmHere(word string, head Token) bool {
	t := p.Peek()

	return p.Is(word) && (t.col == head.col || t.line == p.toks[p.at-1].line)
}

// For parses a loop: for v = a to b, or downto.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
//   - 2026-12-19 10:31: quantized matrices, Q1_0, SWAR decoders, var blocks
func (p *Parser) For() (*Stmt, error) {
	var (
		head = p.Next()
		s    = NewAslStmt(For, head.line)
	)

	s.names = []string{p.Next().text}

	if err := p.Expect("="); err != nil {
		return nil, err
	}

	var err error

	if s.from, err = p.Expr(); err != nil {
		return nil, err
	}

	switch {
	case p.Accept("to"):
	case p.Accept("downto"):
		s.down = true
	default:
		return nil, p.Errorf("want to or downto")
	}

	if s.to, err = p.Expr(); err != nil {
		return nil, err
	}

	body, err := p.Body(p.toks[p.at-1].line, head.col)
	if err != nil {
		return nil, err
	}

	s.bodies = [][]*Stmt{body}

	return s, nil
}

// Case parses a case statement: case e of, then its when and otherwise arms.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
//   - 2026-12-19 10:31: quantized matrices, Q1_0, SWAR decoders, var blocks
func (p *Parser) Case() (*Stmt, error) {
	var (
		head = p.Next()
		s    = NewAslStmt(Case, head.line)
	)

	var err error

	if s.rhs, err = p.Expr(); err != nil {
		return nil, err
	}

	if err := p.Expect("of"); err != nil {
		return nil, err
	}

	for p.Peek().col > head.col && (p.Is("when") || p.Is("otherwise")) {
		arm := p.Next()

		var labels []*Node

		for arm.text == "when" {
			l, err := p.Expr()
			if err != nil {
				return nil, err
			}

			labels = append(labels, l)

			if !p.Accept(",") {
				break
			}
		}

		body, err := p.Body(arm.line, arm.col)
		if err != nil {
			return nil, err
		}

		s.conds = append(s.conds, labels)
		s.bodies = append(s.bodies, body)
	}

	return s, nil
}

// Levels gives the binary operators by level, the loosest first.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func Levels() [][]string {
	return [][]string{
		{"||"},
		{"&&"},
		{"==", "!=", "<", "<=", ">", ">="},
		{"+", "-", OpOr, EOR, ":"},
		{"*", "/", DIV, MOD, OpAnd, "<<", ">>"},
		{"^"},
	}
}

// AddLevel is the level of + and -, the loosest level of the bounds of a slice.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
const (
	AddLevel = 3
)

// Expr parses an expression.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func (p *Parser) Expr() (*Node, error) {
	if p.Is("if") {
		return p.CondExpr()
	}

	return p.Binary(0)
}

// CondExpr parses if c then a else b.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func (p *Parser) CondExpr() (*Node, error) {
	p.Next()

	c, err := p.Expr()
	if err != nil {
		return nil, err
	}

	if err := p.Expect("then"); err != nil {
		return nil, err
	}

	a, err := p.Expr()
	if err != nil {
		return nil, err
	}

	if err := p.Expect("else"); err != nil {
		return nil, err
	}

	b, err := p.Expr()
	if err != nil {
		return nil, err
	}

	return &Node{kind: Cond, text: "", args: []*Node{c, a, b}}, nil
}

// Binary parses the binary operators of a level and the levels below.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func (p *Parser) Binary(level int) (*Node, error) {
	if level == len(Levels()) {
		return p.Unary()
	}

	left, err := p.Binary(level + 1)
	if err != nil {
		return nil, err
	}

	for {
		op, ok := p.BinaryOp(level)
		if !ok {
			return left, nil
		}

		p.Next()

		right, err := p.Binary(level + 1)
		if err != nil {
			return nil, err
		}

		left = &Node{kind: Binary, text: op, args: []*Node{left, right}}
	}
}

// BinaryOp gives the next token when it is an operator of the level.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func (p *Parser) BinaryOp(level int) (string, bool) {
	t := p.Peek()
	if t.kind != Punct && t.kind != Ident {
		return "", false
	}

	for _, op := range Levels()[level] {
		if t.text == op && (op != ":" || !p.noColon) {
			return op, true
		}
	}

	return "", false
}

// Unary parses -x, !x and the postfix forms below them.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func (p *Parser) Unary() (*Node, error) {
	if p.Is("-") || p.Is("!") {
		op := p.Next().text

		x, err := p.Unary()
		if err != nil {
			return nil, err
		}

		return &Node{kind: Unary, text: op, args: []*Node{x}}, nil
	}

	return p.Postfix()
}

// Postfix parses a primary with its calls, indices, slices and fields.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func (p *Parser) Postfix() (*Node, error) {
	x, err := p.Primary()
	if err != nil {
		return nil, err
	}

	for {
		t := p.Peek()
		if t.kind != Punct {
			return x, nil
		}

		switch {
		case t.text == "<" && !t.space:
			x, err = p.Slice(x)
		case t.text == ".":
			x, err = p.Field(x)
		default:
			return x, nil
		}

		if err != nil {
			return nil, err
		}
	}
}

// Field parses the field of x after the next token, a dot. A qualified call,
// AArch64.CheckFPAdvSIMDEnabled(), is the call of its last name.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func (p *Parser) Field(x *Node) (*Node, error) {
	p.Next()

	f := &Node{kind: Field, text: p.Next().text, args: []*Node{x}}
	if !p.Is("(") || p.Peek().space {
		return f, nil
	}

	return p.Named(Token{kind: Ident, text: f.text, line: 0, col: 0, space: false})
}

// Slice parses x<hi:lo> or x<i>.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func (p *Parser) Slice(x *Node) (*Node, error) {
	p.Next()

	// In a slice, : separates the bounds and > ends it.
	outer := p.noColon
	p.noColon = true

	defer func() {
		p.noColon = outer
	}()

	hi, err := p.Binary(AddLevel)
	if err != nil {
		return nil, err
	}

	var lo *Node

	if p.Accept(":") {
		if lo, err = p.Binary(AddLevel); err != nil {
			return nil, err
		}
	}

	if err := p.Expect(">"); err != nil {
		return nil, err
	}

	return &Node{kind: Slice, text: "", args: []*Node{x, hi, lo}}, nil
}

// Primary parses a number, a bit string, a name, a call, an indexed name, or a
// parenthesized expression or tuple.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func (p *Parser) Primary() (*Node, error) {
	t := p.Next()

	switch t.kind {
	case Number:
		return &Node{kind: Num, text: t.text, args: nil}, nil
	case BitString:
		return &Node{kind: Bits, text: strings.Trim(t.text, "'"), args: nil}, nil
	case Ident:
		return p.Named(t)
	}

	if t.text == "<" {
		return p.ConcatTarget()
	}

	if t.text != "(" {
		return nil, fmt.Errorf("%w: line %d: unexpected %q", core.ErrAsl, t.line, t.text)
	}

	args, err := p.List(")")
	if err != nil {
		return nil, err
	}

	if len(args) == 1 {
		return args[0], nil
	}

	return &Node{kind: Tuple, text: "", args: args}, nil
}

// ConcatTarget parses the target <a, b> of an assignment, the concatenation a:b, after
// its <.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func (p *Parser) ConcatTarget() (*Node, error) {
	var parts []*Node

	for {
		e, err := p.Binary(AddLevel)
		if err != nil {
			return nil, err
		}

		parts = append(parts, e)

		if p.Accept(">") {
			return &Node{kind: Tuple, text: ":", args: parts}, nil
		}

		if err := p.Expect(","); err != nil {
			return nil, err
		}
	}
}

// Named parses a name, a call f(args) or an indexed name X[args].
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func (p *Parser) Named(t Token) (*Node, error) {
	switch {
	case p.Is("(") && !p.Peek().space:
		p.Next()

		args, err := p.List(")")
		if err != nil {
			return nil, err
		}

		return &Node{kind: Call, text: t.text, args: args}, nil
	case p.Is("[") && !p.Peek().space:
		p.Next()

		args, err := p.List("]")
		if err != nil {
			return nil, err
		}

		return &Node{kind: Index, text: t.text, args: args}, nil
	}

	return &Node{kind: Name, text: t.text, args: nil}, nil
}

// List parses expressions separated by commas up to the closing mark.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func (p *Parser) List(closing string) ([]*Node, error) {
	var out []*Node

	if p.Accept(closing) {
		return out, nil
	}

	for {
		e, err := p.Expr()
		if err != nil {
			return nil, err
		}

		out = append(out, e)

		if p.Accept(closing) {
			return out, nil
		}

		if err := p.Expect(","); err != nil {
			return nil, err
		}
	}
}
