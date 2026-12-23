package x86

import (
	"fmt"
	"strings"
	"unicode"

	"github.com/thebagchi/jexp/nn/nanogpt_go/simd/gen/internal/core"
)

// The kinds of a token of the pseudocode: none (a comment or a space), a name, a number,
// an operator, the end of a statement (a new line or a semicolon), and the end of the
// text.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
const (
	TokSkip = iota
	TokName
	TokNum
	TokOp
	TokEnd
	TokEOF
)

// Token is one token of the pseudocode.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
type Token struct {
	kind int
	text string
}

// PseudoOps are the operators of the pseudocode, the longest first.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func PseudoOps() []string {
	return []string{
		":=", "+=", "-=", "*=", "|=", "&=", "^=", "<<=", ">>=", "<<", ">>", "<=", ">=",
		"==", "!=", "&&", "||", "+", "-", "*", "/", "%", "&", "|", "^", "~", "!", "<", ">",
		"?", ":", "(", ")", "[", "]", "{", "}", ",", ".", "#", "=",
	}
}

// Lex splits the pseudocode into tokens. It removes // comments, joins the lines that
// end with a backslash, and gives one end token for each run of new lines and semicolons.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func Lex(text string) ([]Token, error) {
	var (
		out []Token
		src = strings.ReplaceAll(text, "\\\n", " ")
	)

	for i := 0; i < len(src); {
		tok, n, err := LexToken(src[i:])
		if err != nil {
			return nil, err
		}

		switch tok.kind {
		case TokEnd:
			out = EndStmt(out)
		case TokSkip:
		default:
			out = append(out, tok)
		}

		i += n
	}

	return append(EndStmt(out), Token{kind: TokEOF, text: ""}), nil
}

// EndStmt appends an end token to the tokens, unless there are none or the last one is an
// end token.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func EndStmt(out []Token) []Token {
	if len(out) > 0 && out[len(out)-1].kind != TokEnd {
		return append(out, Token{kind: TokEnd, text: ";"})
	}

	return out
}

// LexToken gives the token at the start of s and its length: a token of kind TokSkip for
// a comment (up to the new line) or a space.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func LexToken(s string) (Token, int, error) {
	c := rune(s[0])

	switch {
	case strings.HasPrefix(s, "//"):
		return Token{kind: TokSkip, text: ""}, LineLen(s), nil
	case c == '\n' || c == ';':
		return Token{kind: TokEnd, text: ";"}, 1, nil
	case unicode.IsSpace(c):
		return Token{kind: TokSkip, text: ""}, 1, nil
	case unicode.IsDigit(c):
		n := NumberLen(s)

		return Token{kind: TokNum, text: s[:n]}, n, nil
	case unicode.IsLetter(c) || c == '_':
		n := NameLen(s)

		return Token{kind: TokName, text: s[:n]}, n, nil
	}

	for _, o := range PseudoOps() {
		if strings.HasPrefix(s, o) {
			return Token{kind: TokOp, text: o}, len(o), nil
		}
	}

	return Token{kind: TokSkip, text: ""}, 0, fmt.Errorf("%w: character %q", core.ErrPseudo, c)
}

// LineLen gives the length of s up to its first new line.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func LineLen(s string) int {
	if n := strings.IndexByte(s, '\n'); n >= 0 {
		return n
	}

	return len(s)
}

// NameLen gives the length of the name at the start of s.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func NameLen(s string) int {
	n := 1
	for n < len(s) && IsNameRune(rune(s[n])) {
		n++
	}

	return n
}

// IsNameRune tells whether the rune continues a name.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func IsNameRune(c rune) bool {
	return unicode.IsLetter(c) || unicode.IsDigit(c) || c == '_'
}

// PrefixLen is the length of the prefix of a hexadecimal (0x) or binary (0b) number.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
const (
	PrefixLen = len("0x")
)

// NumberLen gives the length of the number at the start of s: decimal, hexadecimal
// (0x), binary (0b), or decimal with a fraction.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func NumberLen(s string) int {
	if len(s) > 1 && s[0] == '0' && strings.ContainsRune("xXbB", rune(s[1])) {
		n := PrefixLen
		for n < len(s) && strings.ContainsRune("0123456789abcdefABCDEF", rune(s[n])) {
			n++
		}

		return n
	}

	n := 1
	for n < len(s) && (IsDigitAt(s, n) || s[n] == '.' && IsDigitAt(s, n+1)) {
		n++
	}

	return n
}

// IsDigitAt tells whether s has a decimal digit at i.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func IsDigitAt(s string, i int) bool {
	return i < len(s) && unicode.IsDigit(rune(s[i]))
}

// PNode is an expression of the pseudocode: a number, a name, a unary or binary operator,
// a ternary choice, a bit slice x[hi:lo], an index x[i], a field x.f, or a call f(args).
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
type PNode struct {
	kind string
	text string
	kids []*PNode
}

// Stmt is a statement of the pseudocode. Its kind is assign (lhs op rhs, op being := or
// an operator assignment), call, if (a condition for each block, and an else block when
// there is one more block than conditions), for (variable, from, to, body), while, case
// (the subject in exprs[0], the labels of each arm, the arms), define, return, break or
// nop.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
type Stmt struct {
	kind   string
	op     string
	name   string
	params []string
	exprs  []*PNode
	labels [][]*PNode
	blocks [][]*Stmt
}

// NewStmt gives a new statement of a kind, with no other parts.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func NewStmt(kind string) *Stmt {
	return &Stmt{
		kind: kind, op: "", name: "", params: nil, exprs: nil, labels: nil, blocks: nil,
	}
}

// The kinds of the statements of the pseudocode (KindCall is also a call expression), and
// of its expressions.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
const (
	KindAssign = "assign"
	KindCall   = "call"
	KindIf     = "if"
	KindFor    = "for"
	KindWhile  = "while"
	KindCase   = "case"
	KindDefine = "define"
	KindEnum   = "enum"
	KindReturn = "return"
	KindBreak  = "break"
	KindNop    = "nop"
	KindNum    = "num"
	KindName   = "name"
	KindUnary  = "un"
	KindBinary = "bin"
	KindChoice = "?"
	KindSlice  = "slice"
	KindIndex  = "index"
	KindField  = "field"
)

// The steps of a FOR loop, the word operators of the pseudocode, and the name of the
// memory.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
const (
	MemName    = "MEM"
	StepTo     = "to"
	StepDownto = "downto"
	OpAnd      = "AND"
	OpOr       = "OR"
	OpXor      = "XOR"
	OpNot      = "NOT"
)

// Parser parses the tokens of the pseudocode.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
type Parser struct {
	toks []Token
	at   int
}

// ParsePseudo parses the operation of an intrinsic.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func ParsePseudo(text string) ([]*Stmt, error) {
	toks, err := Lex(text)
	if err != nil {
		return nil, err
	}

	p := &Parser{toks: toks, at: 0}

	body, err := p.Block("")
	if err != nil {
		return nil, err
	}

	if p.Peek().kind != TokEOF {
		return nil, p.Errorf("unexpected %q", p.Peek().text)
	}

	return body, nil
}

// Peek gives the next token.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func (p *Parser) Peek() Token {
	return p.toks[p.at]
}

// PeekAt gives the token k places after the next one.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func (p *Parser) PeekAt(k int) Token {
	if p.at+k < len(p.toks) {
		return p.toks[p.at+k]
	}

	return Token{kind: TokEOF, text: ""}
}

// Next takes the next token.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func (p *Parser) Next() Token {
	t := p.toks[p.at]
	if t.kind != TokEOF {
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

	return (t.kind == TokName || t.kind == TokOp) && t.text == text
}

// IsWord tells whether the next token is the keyword, in any case.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func (p *Parser) IsWord(word string) bool {
	t := p.Peek()

	return t.kind == TokName && strings.EqualFold(t.text, word)
}

// Accept takes the next token when it has the text.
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
	return fmt.Errorf("%w: token %d: %s", core.ErrPseudo, p.at, fmt.Sprintf(format, args...))
}

// SkipEnds skips the ends of statements.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func (p *Parser) SkipEnds() {
	for p.Peek().kind == TokEnd {
		p.Next()
	}
}

// Ends tells whether the next token ends a block: one of the closing keywords (FI,
// ELSE, ENDFOR, OD, ESAC, "}"), a case label in a case block, or the end of the text.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func (p *Parser) Ends(inCase bool) bool {
	t := p.Peek()
	if t.kind == TokEOF || p.Is("}") {
		return true
	}

	for _, w := range []string{"FI", "ELSE", "ENDFOR", "OD", "ESAC"} {
		if t.kind == TokName && t.text == w {
			return true
		}
	}

	return inCase && p.IsLabel()
}

// IsLabel tells whether a case label starts here: a number, a name or DEFAULT, then a
// colon (not :=).
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func (p *Parser) IsLabel() bool {
	k := 0
	if p.PeekAt(0).kind == TokOp && (p.PeekAt(0).text == "-" || p.PeekAt(0).text == "+") {
		k = 1
	}

	t := p.PeekAt(k)

	return (t.kind == TokNum || t.kind == TokName) && p.PeekAt(k+1).kind == TokOp &&
		p.PeekAt(k+1).text == ":"
}

// Block parses statements up to the end of the block; within is "case" in the arms of
// a case.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func (p *Parser) Block(within string) ([]*Stmt, error) {
	var out []*Stmt

	for {
		p.SkipEnds()

		if p.Ends(within == KindCase) {
			return out, nil
		}

		s, err := p.Statement()
		if err != nil {
			return nil, err
		}

		if s.kind != KindNop {
			out = append(out, s)
		}
	}
}

// Statement parses one statement.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func (p *Parser) Statement() (*Stmt, error) {
	if t := p.Peek(); t.kind == TokName {
		if parse, ok := p.Keywords()[t.text]; ok {
			return parse()
		}
	}

	if p.Is("#") {
		// An exception (#IE, #ZE) has no effect on the result.
		for p.Peek().kind != TokEnd && p.Peek().kind != TokEOF && !p.Ends(false) {
			p.Next()
		}

		return NewStmt(KindNop), nil
	}

	return p.Simple()
}

// Keywords gives the parsers of the statements that start with a keyword.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func (p *Parser) Keywords() map[string]func() (*Stmt, error) {
	return map[string]func() (*Stmt, error){
		"IF":     p.If,
		"FOR":    p.For,
		"DO":     p.While,
		"CASE":   p.Case,
		"DEFINE": p.Define,
		"enum":   p.Enum,
		"RETURN": p.Return,
		"BREAK":  p.Break,
	}
}

// Return parses RETURN expr.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func (p *Parser) Return() (*Stmt, error) {
	p.Next()

	e, err := p.Expr()
	s := NewStmt(KindReturn)
	s.exprs = []*PNode{e}

	return s, err
}

// Break parses BREAK.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func (p *Parser) Break() (*Stmt, error) {
	p.Next()

	return NewStmt(KindBreak), nil
}

// Simple parses an assignment or a call.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func (p *Parser) Simple() (*Stmt, error) {
	lhs, err := p.Expr()
	if err != nil {
		return nil, err
	}

	t := p.Peek()
	if t.kind == TokOp && t.text == "=" {
		// "x = f(...)" notes how a constant is made; it is not part of the operation.
		for p.Peek().kind != TokEnd && p.Peek().kind != TokEOF {
			p.Next()
		}

		return NewStmt(KindNop), nil
	}

	if IsAssignOp(t) {
		p.Next()

		rhs, err := p.Expr()
		if err != nil {
			return nil, err
		}

		s := NewStmt(KindAssign)
		s.op, s.exprs = t.text, []*PNode{lhs, rhs}

		return s, nil
	}

	if lhs.kind != KindCall {
		return nil, p.Errorf("not a statement: %q", t.text)
	}

	s := NewStmt(KindCall)
	s.exprs = []*PNode{lhs}

	return s, nil
}

// IsAssignOp tells whether a token is := or an operator assignment (+=, <<=).
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func IsAssignOp(t Token) bool {
	if t.kind != TokOp {
		return false
	}

	switch t.text {
	case "==", "!=", "<=", ">=":
		return false
	}

	return t.text == ":=" || len(t.text) > 1 && strings.HasSuffix(t.text, "=")
}

// If parses IF cond body {ELSE IF cond body} [ELSE body] FI.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func (p *Parser) If() (*Stmt, error) {
	s := NewStmt(KindIf)

	for p.Accept("IF") {
		cond, err := p.Expr()
		if err != nil {
			return nil, err
		}

		p.Accept("THEN")

		body, err := p.Block("")
		if err != nil {
			return nil, err
		}

		s.exprs, s.blocks = append(s.exprs, cond), append(s.blocks, body)

		if !p.Accept("ELSE") {
			break
		}

		if p.Is("IF") {
			continue
		}

		body, err = p.Block("")
		if err != nil {
			return nil, err
		}

		s.blocks = append(s.blocks, body)

		break
	}

	return s, p.Expect("FI")
}

// For parses FOR var := from TO to body ENDFOR.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func (p *Parser) For() (*Stmt, error) {
	p.Next()

	name := p.Next()
	if name.kind != TokName {
		return nil, p.Errorf("FOR without a variable")
	}

	if err := p.Expect(":="); err != nil {
		return nil, err
	}

	from, err := p.Expr()
	if err != nil {
		return nil, err
	}

	step := StepTo

	switch {
	case p.IsWord(StepTo):
	case p.IsWord(StepDownto):
		step = StepDownto
	default:
		return nil, p.Errorf("FOR without TO")
	}

	p.Next()

	to, err := p.Expr()
	if err != nil {
		return nil, err
	}

	body, err := p.Block("")
	if err != nil {
		return nil, err
	}

	s := NewStmt(KindFor)
	s.op, s.name, s.exprs, s.blocks = step, name.text, []*PNode{from, to}, [][]*Stmt{body}

	return s, p.Expect("ENDFOR")
}

// While parses DO WHILE cond body OD.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func (p *Parser) While() (*Stmt, error) {
	p.Next()

	if err := p.Expect("WHILE"); err != nil {
		return nil, err
	}

	cond, err := p.Expr()
	if err != nil {
		return nil, err
	}

	body, err := p.Block("")
	if err != nil {
		return nil, err
	}

	s := NewStmt(KindWhile)
	s.exprs, s.blocks = []*PNode{cond}, [][]*Stmt{body}

	return s, p.Expect("OD")
}

// Case parses CASE subject OF {labels: body} ESAC.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func (p *Parser) Case() (*Stmt, error) {
	p.Next()

	subject, err := p.Expr()
	if err != nil {
		return nil, err
	}

	if err := p.Expect("OF"); err != nil {
		return nil, err
	}

	s := NewStmt(KindCase)
	s.exprs = []*PNode{subject}

	for {
		p.SkipEnds()

		if p.Accept("ESAC") {
			return s, nil
		}

		if !p.IsLabel() {
			return nil, p.Errorf("want a case label, have %q", p.Peek().text)
		}

		label, err := p.Unary()
		if err != nil {
			return nil, err
		}

		p.Next()

		body, err := p.Block(KindCase)
		if err != nil {
			return nil, err
		}

		s.labels = append(s.labels, []*PNode{label})
		s.blocks = append(s.blocks, body)
	}
}

// Define parses DEFINE name(params) { body }; a parameter may give its bits (src[63:0]).
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func (p *Parser) Define() (*Stmt, error) {
	p.Next()

	s := NewStmt(KindDefine)
	s.name = p.Next().text

	if err := p.Expect("("); err != nil {
		return nil, err
	}

	for !p.Accept(")") {
		param := p.Next()
		if param.kind != TokName {
			return nil, p.Errorf("bad parameter %q", param.text)
		}

		s.params = append(s.params, param.text)

		for p.Accept(".") {
			p.Next()
		}

		if p.Accept("[") {
			for !p.Accept("]") {
				p.Next()
			}
		}

		p.Accept(",")
	}

	p.SkipEnds()

	if err := p.Expect("{"); err != nil {
		return nil, err
	}

	body, err := p.Block("")
	if err != nil {
		return nil, err
	}

	s.blocks = [][]*Stmt{body}

	return s, p.Expect("}")
}

// Enum parses enum NAME { A := 0, B := 1, ... } as assignments of the constants.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func (p *Parser) Enum() (*Stmt, error) {
	p.Next()
	p.Next()
	p.SkipEnds()

	if err := p.Expect("{"); err != nil {
		return nil, err
	}

	s := NewStmt(KindEnum)

	for {
		p.SkipEnds()

		if p.Accept("}") {
			return s, nil
		}

		name := p.Next()

		if err := p.Expect(":="); err != nil {
			return nil, err
		}

		v, err := p.Expr()
		if err != nil {
			return nil, err
		}

		key := &PNode{kind: KindName, text: name.text, kids: nil}
		s.labels = append(s.labels, []*PNode{key, v})

		p.Accept(",")
	}
}

// BinaryLevels gives the binary operators by precedence, the lowest first; the words are
// bitwise but bind as loosely as the logical operators, as the pseudocode uses them in
// conditions.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func BinaryLevels() [][]string {
	return [][]string{
		{OpOr, "||"},
		{OpXor},
		{OpAnd, "&&"},
		{"|"},
		{"^"},
		{"&"},
		{"==", "!="},
		{"<", ">", "<=", ">=", "OP"},
		{"<<", ">>"},
		{"+", "-"},
		{"*", "/", "%"},
	}
}

// IsWordOp tells whether a binary operator is a word (AND, OR, XOR), which the data also
// writes in lower case.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func IsWordOp(op string) bool {
	return op == OpAnd || op == OpOr || op == OpXor
}

// Expr parses an expression.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func (p *Parser) Expr() (*PNode, error) {
	cond, err := p.Binary(0)
	if err != nil || !p.Accept("?") {
		return cond, err
	}

	yes, err := p.Expr()
	if err != nil {
		return nil, err
	}

	if err := p.Expect(":"); err != nil {
		return nil, err
	}

	no, err := p.Expr()

	return &PNode{kind: KindChoice, text: "", kids: []*PNode{cond, yes, no}}, err
}

// Binary parses the binary operators of a level and the levels above it.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func (p *Parser) Binary(level int) (*PNode, error) {
	if level == len(BinaryLevels()) {
		return p.Unary()
	}

	left, err := p.Binary(level + 1)
	if err != nil {
		return nil, err
	}

	for {
		op := ""

		for _, o := range BinaryLevels()[level] {
			if p.Is(o) || IsWordOp(o) && p.IsWord(o) {
				op = o
			}
		}

		if op == "" {
			return left, nil
		}

		p.Next()

		right, err := p.Binary(level + 1)
		if err != nil {
			return nil, err
		}

		left = &PNode{kind: KindBinary, text: op, kids: []*PNode{left, right}}
	}
}

// Unary parses the unary operators and a postfix expression.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func (p *Parser) Unary() (*PNode, error) {
	for _, op := range []string{"-", "+", "!", "~", OpNot} {
		if p.Accept(op) {
			x, err := p.Unary()

			return &PNode{kind: KindUnary, text: op, kids: []*PNode{x}}, err
		}
	}

	return p.Postfix()
}

// Postfix parses a primary expression and its slices, indexes, fields and calls.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func (p *Parser) Postfix() (*PNode, error) {
	x, err := p.Primary()

	for err == nil {
		switch {
		case p.Accept("["):
			x, err = p.Bracket(x)
		case p.Accept("."):
			x = &PNode{kind: KindField, text: p.Next().text, kids: []*PNode{x}}
		case p.Is("(") && x.kind == KindName:
			p.Next()

			var args []*PNode

			args, err = p.Args()
			x = &PNode{kind: KindCall, text: x.text, kids: args}
		default:
			return x, nil
		}
	}

	return nil, err
}

// Bracket parses a bit slice [hi:lo] or an index [i] of x after the opening bracket.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func (p *Parser) Bracket(x *PNode) (*PNode, error) {
	hi, err := p.Expr()
	if err != nil {
		return nil, err
	}

	out := &PNode{kind: KindIndex, text: "", kids: []*PNode{x, hi}}

	if p.Accept(":") {
		lo, err := p.Expr()
		if err != nil {
			return nil, err
		}

		out = &PNode{kind: KindSlice, text: "", kids: []*PNode{x, hi, lo}}
	}

	return out, p.Expect("]")
}

// Args parses the arguments of a call up to the closing parenthesis.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func (p *Parser) Args() ([]*PNode, error) {
	var args []*PNode

	for !p.Accept(")") {
		a, err := p.Expr()
		if err != nil {
			return nil, err
		}

		args = append(args, a)

		if !p.Accept(",") && !p.Is(")") {
			return nil, p.Errorf("bad argument list at %q", p.Peek().text)
		}
	}

	return args, nil
}

// Primary parses a number, a name or a parenthesized expression.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func (p *Parser) Primary() (*PNode, error) {
	t := p.Next()

	switch {
	case t.kind == TokNum:
		return &PNode{kind: KindNum, text: t.text, kids: nil}, nil
	case t.kind == TokName:
		return &PNode{kind: KindName, text: t.text, kids: nil}, nil
	case t.kind == TokOp && t.text == "(":
		x, err := p.Expr()
		if err != nil {
			return nil, err
		}

		return x, p.Expect(")")
	}

	return nil, p.Errorf("unexpected %q", t.text)
}
