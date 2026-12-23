package arm

import (
	"encoding/binary"
	"errors"
	"fmt"
	"maps"
	"math"
	"math/bits"
	"strconv"
	"strings"
)

// Field is how one parameter goes into the machine word. A field of contiguous bits
// holds (add + sign*x) & mask from bit pos; a scattered field puts bit k of x at bit
// at[k] of the word.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
type Field struct {
	param string
	pos   int
	mask  uint32
	add   uint32
	sign  int
	at    []int
	limit int
}

// Word is the machine word of a form: the fixed bits and the fields of the parameters.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
type Word struct {
	base   uint32
	fields []Field
}

// The numbers of the bits of a register number and of a machine word, and the most values
// of a constant that the inference tries.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
const (
	RegNumBits = 5
	WordBits   = 32
	MaxValues  = 256
)

// Probe is a set of instances of a form whose machine code tells the fields of the
// word: the instance with every register 0 and every constant lowest, then one instance
// for each bit of each register and for each value of each constant.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
type Probe struct {
	form  *Form
	insts []Inst
	what  []string
}

// ProbeOf gives the instances that tell the fields of the form.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func ProbeOf(f *Form) Probe {
	zero := Inst{num: make([]int, len(f.slots)), imm: map[string]int{}}

	for _, p := range f.params {
		if p.imm {
			zero.imm[p.name] = p.lo
		}
	}

	pr := Probe{form: f, insts: []Inst{zero}, what: []string{""}}

	for _, p := range f.params {
		switch {
		case p.imm:
			for v := p.lo; v <= p.hi && v-p.lo < MaxValues; v++ {
				inst := CopyInst(zero)
				inst.imm[p.name] = v
				pr.Add(inst, p.name+"="+strconv.Itoa(v))
			}
		case p.member == 0:
			for k := range RegNumBits {
				inst := CopyInst(zero)
				inst.num[p.slot] = 1 << k
				pr.Add(inst, p.name+"="+strconv.Itoa(1<<k))
			}
		}
	}

	return pr
}

// Add adds an instance and what it changes.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func (pr *Probe) Add(inst Inst, what string) {
	pr.insts = append(pr.insts, inst)
	pr.what = append(pr.what, what)
}

// CopyInst gives a copy of the instance.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func CopyInst(inst Inst) Inst {
	out := Inst{num: append([]int(nil), inst.num...), imm: map[string]int{}}
	maps.Copy(out.imm, inst.imm)

	return out
}

// Lines gives the instructions of the instances in the syntax of the reference assembler.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func (pr *Probe) Lines() []string {
	out := make([]string, len(pr.insts))
	for i, inst := range pr.insts {
		out[i] = pr.form.GNU(inst)
	}

	return out
}

// ErrArmWord reports a machine word whose fields the inference cannot find.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
var (
	ErrArmWord = errors.New("no word")
)

// Samples is the machine code of the instances of one parameter: the word of the base
// instance, the code of each instance (nil when the assembler rejects it), and the
// instances.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
type Samples struct {
	zero  uint32
	code  [][]byte
	insts []Inst
}

// Span is a run of contiguous bits of a word: its lowest bit, and the mask of its
// value.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
type Span struct {
	pos  int
	full uint32
}

// WordOf infers the word of the form from the machine code of the instances of the
// probe, or tells why it cannot.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func WordOf(pr Probe, code [][]byte) (Word, error) {
	if code[0] == nil {
		err := fmt.Errorf("%w: the base instance", ErrArmWord)

		return Word{base: 0, fields: nil}, err
	}

	var (
		zero  = binary.LittleEndian.Uint32(code[0])
		w     = Word{base: zero, fields: nil}
		used  uint32
		start = 1
	)

	for _, p := range pr.form.params {
		n := 0
		for start+n < len(pr.what) && strings.HasPrefix(pr.what[start+n], p.name+"=") {
			n++
		}

		samples := Samples{
			zero: zero, code: code[start : start+n], insts: pr.insts[start : start+n],
		}

		fields, mask, err := FieldOf(p, samples)
		if err != nil {
			return w, err
		}

		start += n

		if used&mask != 0 {
			return w, fmt.Errorf("%w: %s overlaps another field", ErrArmWord, p.name)
		}

		used |= mask

		w.fields = append(w.fields, fields...)
	}

	w.base &^= used

	return w, nil
}

// NewArmField gives a field of the parameter with no bits.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func NewArmField(param string) Field {
	return Field{param: param, pos: 0, mask: 0, add: 0, sign: 1, at: nil, limit: 0}
}

// FieldOf infers the fields of one parameter from the machine code of its instances, and
// gives the bits that they take. A register may have more than one field: MOV Vd, Vn is
// ORR Vd, Vn, Vn.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func FieldOf(p Param, s Samples) ([]Field, uint32, error) {
	if len(s.code) == 0 {
		return nil, 0, nil
	}

	if !p.imm {
		return RegFields(p, s)
	}

	g, mask, err := ImmField(p, s)
	if err != nil || mask == 0 {
		return nil, 0, err
	}

	return []Field{g}, mask, nil
}

// RegFields infers the fields of a register parameter: each place of its number in the
// word, as wide as the numbers that the assembler takes.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func RegFields(p Param, s Samples) ([]Field, uint32, error) {
	if s.code[0] == nil {
		return nil, 0, fmt.Errorf("%w: %s=1 rejected", ErrArmWord, p.name)
	}

	places := BitPlaces(binary.LittleEndian.Uint32(s.code[0]) ^ s.zero)

	width, err := RegWidth(p, s, places)
	if err != nil {
		return nil, 0, err
	}

	if len(places) == 0 {
		return nil, 0, fmt.Errorf("%w: %s not in the word", ErrArmWord, p.name)
	}

	var (
		out  = make([]Field, 0, len(places))
		mask uint32
		full = uint32(1<<width - 1)
	)

	for _, at := range places {
		g := NewArmField(p.name)
		g.pos, g.mask, g.limit = at, full, int(full)
		out = append(out, g)
		mask |= full << at
	}

	return out, mask, nil
}

// BitPlaces gives the places of the bits that are 1 in x, the lowest first.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func BitPlaces(x uint32) []int {
	var out []int

	for b := x; b != 0; b &= b - 1 {
		out = append(out, bits.TrailingZeros32(b))
	}

	return out
}

// RegWidth checks that bit k of the register number flips the bits k above each place,
// and gives the number of bits that the assembler takes (4 when it takes V0 to V15).
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func RegWidth(p Param, s Samples, places []int) (int, error) {
	width := 0

	for k, c := range s.code {
		if c == nil {
			break
		}

		var want uint32
		for _, at := range places {
			want |= 1 << (at + k)
		}

		if binary.LittleEndian.Uint32(c)^s.zero != want {
			return 0, fmt.Errorf("%w: bit %d of %s", ErrArmWord, k, p.name)
		}

		width = k + 1
	}

	return width, nil
}

// ImmField infers the field of a constant: a linear field (the constant plus or minus a
// number, in contiguous bits), or its bits scattered in the word.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
//   - 2026-12-19 10:31: quantized matrices, Q1_0, SWAR decoders, var blocks
func ImmField(p Param, s Samples) (Field, uint32, error) {
	var (
		f     = NewArmField(p.name)
		words = make([]uint32, len(s.code))
		mask  uint32
	)

	for i, c := range s.code {
		if c == nil {
			return f, 0, fmt.Errorf(
				"%w: %s=%d rejected", ErrArmWord, p.name, s.insts[i].imm[p.name],
			)
		}

		words[i] = binary.LittleEndian.Uint32(c)
		mask |= words[i] ^ s.zero
	}

	if mask == 0 {
		return f, 0, nil
	}

	var (
		pos  = bits.TrailingZeros32(mask)
		span = Span{
			pos:  pos,
			full: uint32(1<<(WordBits-bits.LeadingZeros32(mask)-pos) - 1),
		}
	)

	if mask>>pos == span.full {
		for _, sign := range []int{1, -1} {
			if g, ok := Linear(p, words, span, sign); ok {
				return g, span.full << pos, nil
			}
		}
	}

	if g, ok := Scattered(p, s.zero, words); ok {
		return g, mask, nil
	}

	return f, 0, fmt.Errorf("%w: constant %s", ErrArmWord, p.name)
}

// Wrap32 gives the low 32 bits of x.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func Wrap32(x int64) uint32 {
	return uint32(x & math.MaxUint32)
}

// Linear tells whether the span holds (add + sign*v) & full for each value v of the
// constant, and gives the field.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func Linear(p Param, words []uint32, span Span, sign int) (Field, bool) {
	var (
		f     = NewArmField(p.name)
		first = words[0] >> span.pos & span.full
		add   = Wrap32(int64(first)-int64(sign*p.lo)) & span.full
	)

	for i, w := range words {
		v := p.lo + i
		if w>>span.pos&span.full != Wrap32(int64(add)+int64(sign*v))&span.full {
			return f, false
		}
	}

	f.pos, f.mask, f.add, f.sign = span.pos, span.full, add, sign

	return f, true
}

// Scattered tells whether each bit of the constant has a bit of its own in the word, and
// gives the field. The lowest value must be 0.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func Scattered(p Param, zero uint32, words []uint32) (Field, bool) {
	f := NewArmField(p.name)

	if p.lo != 0 {
		return f, false
	}

	for k := 0; 1<<k <= p.hi; k++ {
		d := words[1<<k] ^ zero
		if bits.OnesCount32(d) != 1 {
			return f, false
		}

		f.at = append(f.at, bits.TrailingZeros32(d))
	}

	for v, w := range words {
		if w^zero != f.Spread(Wrap32(int64(v))) {
			return f, false
		}
	}

	return f, true
}

// Spread gives the bits of a value of a scattered field in their places in the word.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func (f Field) Spread(v uint32) uint32 {
	var out uint32

	for k, at := range f.at {
		out |= (v >> k & 1) << at
	}

	return out
}

// Value gives the bits of the field for x, in their places in the word.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func (f Field) Value(x int) uint32 {
	if f.at != nil {
		return f.Spread(Wrap32(int64(x)))
	}

	return Wrap32(int64(f.add)+int64(f.sign*x)) & f.mask << f.pos
}

// Encode gives the word of an instance.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func (w Word) Encode(form *Form, inst Inst) uint32 {
	out := w.base

	for _, f := range w.fields {
		p := form.Param(f.param)
		if p.imm {
			out |= f.Value(inst.imm[p.name])
		} else {
			out |= f.Value(inst.num[p.slot])
		}
	}

	return out
}

// Param gives the parameter of the name, or a parameter with no name.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func (f *Form) Param(name string) Param {
	for _, p := range f.params {
		if p.name == name {
			return p
		}
	}

	return Param{name: "", slot: 0, member: 0, imm: false, lo: 0, hi: 0, note: ""}
}

// Expr gives the expression of the field in the Go assembler, with the parameter x.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func (f Field) Expr() string {
	x := "(" + f.param + ")"
	if f.at != nil {
		terms := make([]string, len(f.at))
		for k, at := range f.at {
			terms[k] = "(((" + x + ">>" + strconv.Itoa(k) + ")&1)<<" +
				strconv.Itoa(at) + ")"
		}

		return strings.Join(terms, "|")
	}

	val := x

	if f.add != 0 || f.sign < 0 {
		op := "+"
		if f.sign < 0 {
			op = "-"
		}

		val = "(" + strconv.FormatUint(uint64(f.add), 10) + op + x + ")"
	}

	text := "(" + val + "&" + strconv.FormatUint(uint64(f.mask), 10) + ")"
	if f.pos == 0 {
		return text
	}

	return "(" + text + "<<" + strconv.Itoa(f.pos) + ")"
}

// Body gives the body of the macro of the word: WORD $(0x... | fields).
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func (w Word) Body() string {
	terms := make([]string, 0, 1+len(w.fields))
	terms = append(terms, fmt.Sprintf("0x%08x", w.base))

	for _, f := range w.fields {
		terms = append(terms, f.Expr())
	}

	return "WORD $(" + strings.Join(terms, "|") + ")"
}
