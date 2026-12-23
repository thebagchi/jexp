package internal

import (
	"regexp"
	"strconv"
	"strings"
)

// The kinds of an instruction. Each instruction has one of the kinds KindInt to
// KindUnknown; a load or a store has one more bit (a vector load: KindVector|KindLoad).
//
// Revisions:
//   - 2026-12-23 00:19: initial creation
const (
	KindInt Kind = 1 << iota
	KindFloat
	KindVector
	KindBranch
	KindCall
	KindUnknown
	KindLoad
	KindStore
)

// The parts of the text of an instruction. The disassembler shows an instruction it cannot
// decode as "?". On arm64 each instruction has 4 bytes, and a branch target is N(PC): the
// address plus 4*N bytes. On amd64 a branch target is an address (0x4a1b2c).
//
// Revisions:
//   - 2026-12-23 00:19: initial creation
const (
	UnknownText = "?"
	InstBytes   = 4
	PanicCall   = "CALL runtime.panic"
	PanicReach  = 4
	PCPattern   = `^(-?)(\d+)\(PC\)$`
	AddrPattern = `^0x([0-9a-f]+)$`
	MemPattern  = `\(([A-Z][A-Z0-9]*)\)`
	VecPattern  = `\b([VXYZ][0-9]+)\b`
	FltPattern  = `\bF[0-9]+\b`
	CallOp      = "CALL"
	JumpOp      = "JMP"
	BranchOp    = "B"
	ReturnOp    = "RET"
	LeaOp       = "LEA"
	PCName      = "PC"
	ConstMark   = "$"
	HexPrefix   = "0x"
)

// Kind is a set of the kinds of an instruction.
//
// Revisions:
//   - 2026-12-23 00:19: initial creation
type Kind uint

// Has tells if k has each bit of b.
//
//	KindVector.Has(KindVector) // true
//
// Revisions:
//   - 2026-12-23 00:19: initial creation
func (k Kind) Has(b Kind) bool {
	return k&b == b
}

// Patterns is the compiled form of the patterns of the text of an instruction.
//
// Revisions:
//   - 2026-12-23 00:19: initial creation
type Patterns struct {
	PC   *regexp.Regexp
	Addr *regexp.Regexp
	Mem  *regexp.Regexp
	Vec  *regexp.Regexp
	Flt  *regexp.Regexp
}

// NewPatterns compiles the patterns.
//
//	p := NewPatterns()
//
// Revisions:
//   - 2026-12-23 00:19: initial creation
func NewPatterns() Patterns {
	return Patterns{
		PC:   regexp.MustCompile(PCPattern),
		Addr: regexp.MustCompile(AddrPattern),
		Mem:  regexp.MustCompile(MemPattern),
		Vec:  regexp.MustCompile(VecPattern),
		Flt:  regexp.MustCompile(FltPattern),
	}
}

// SplitInst gives the operation and the operands of an instruction in the syntax of the Go
// assembler. A comma inside () or [] does not split.
//
//	op, args := SplitInst("VLD1.P 32(R5), [V0.B16, V1.B16]")
//	// "VLD1.P", ["32(R5)", "[V0.B16, V1.B16]"]
//
// Revisions:
//   - 2026-12-23 00:19: initial creation
func SplitInst(text string) (string, []string) {
	op, rest, _ := strings.Cut(text, " ")
	if rest == "" {
		return op, nil
	}

	var (
		args  []string
		depth int
		start int
	)

	for i, c := range rest {
		switch c {
		case '(', '[':
			depth++
		case ')', ']':
			depth--
		case ',':
			if depth == 0 {
				args = append(args, strings.TrimSpace(rest[start:i]))
				start = i + 1
			}
		}
	}

	return op, append(args, strings.TrimSpace(rest[start:]))
}

// Target gives the address that a branch at addr goes to, and false when the instruction
// is no branch (a call is no branch).
//
//	t, ok := p.Target(0x144e8c, "BNE -51(PC)") // 0x144dc0, true
//
// Revisions:
//   - 2026-12-23 00:19: initial creation
func (p Patterns) Target(addr uint64, text string) (uint64, bool) {
	op, args := SplitInst(text)
	if op == CallOp || len(args) == 0 {
		return 0, false
	}

	last := args[len(args)-1]

	if m := p.PC.FindStringSubmatch(last); m != nil {
		n, err := strconv.ParseUint(m[2], 10, AddrBits)
		if err != nil {
			return 0, false
		}

		if m[1] == "-" {
			return addr - n*InstBytes, true
		}

		return addr + n*InstBytes, true
	}

	if m := p.Addr.FindStringSubmatch(last); m != nil {
		t, err := strconv.ParseUint(m[1], HexBase, AddrBits)

		return t, err == nil
	}

	return 0, false
}

// IsMem tells if an operand is in memory: N(R1), (R1)(R2*4), x(SB). A list of registers
// in () (R29, R30) is not, and an address constant $x(SB) is not.
//
//	p.IsMem("16(R1)") // true
//
// Revisions:
//   - 2026-12-23 00:19: initial creation
func (p Patterns) IsMem(arg string) bool {
	if strings.HasPrefix(arg, ConstMark) {
		return false
	}

	for _, m := range p.Mem.FindAllStringSubmatch(arg, -1) {
		if m[1] != PCName {
			return true
		}
	}

	return false
}

// KindOf gives the kind of an instruction. The last operand is the destination: a memory
// operand there is a store, before it a load. LEA (amd64) reads no memory. A jump that is
// no branch goes to a function (a tail call): KindCall.
//
//	p.KindOf("VLD1.P 16(R1), [V4.B16]") // KindVector|KindLoad
//
// Revisions:
//   - 2026-12-23 00:19: initial creation
func (p Patterns) KindOf(text string) Kind {
	op, args := SplitInst(text)

	switch {
	case op == UnknownText:
		return KindUnknown
	case op != CallOp && len(args) > 0 && p.IsBranch(text):
		return KindBranch
	case op == CallOp, op == JumpOp, op == BranchOp:
		return KindCall
	}

	if strings.HasPrefix(op, LeaOp) {
		return KindInt
	}

	return p.DataKind(text) | p.MemKind(args)
}

// IsBranch tells if an instruction is a branch.
//
//	p.IsBranch("CBNZ R3, -7(PC)") // true
//
// Revisions:
//   - 2026-12-23 00:19: initial creation
func (p Patterns) IsBranch(text string) bool {
	_, ok := p.Target(0, text)

	return ok
}

// DataKind gives KindVector when an operand is a vector register, KindFloat when one is a
// scalar float register (arm64), and KindInt else.
//
//	p.DataKind("FMULS F0, F1, F1") // KindFloat
//
// Revisions:
//   - 2026-12-23 00:19: initial creation
func (p Patterns) DataKind(text string) Kind {
	switch {
	case p.Vec.MatchString(text):
		return KindVector
	case p.Flt.MatchString(text):
		return KindFloat
	}

	return KindInt
}

// MemKind gives KindStore when the last operand is in memory, KindLoad when an other one
// is, and 0 else.
//
//	p.MemKind([]string{"R1", "8(R0)"}) // KindStore
//
// Revisions:
//   - 2026-12-23 00:19: initial creation
func (p Patterns) MemKind(args []string) Kind {
	var k Kind

	for i, a := range args {
		if !p.IsMem(a) {
			continue
		}

		if i == len(args)-1 {
			k |= KindStore
		} else {
			k |= KindLoad
		}
	}

	return k
}
