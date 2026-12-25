package x86

import (
	"fmt"
	"os"
	"strconv"
	"strings"
)

// Param is a parameter or the result of an intrinsic: its name, its C type, its element
// type (FP32, UI8, MASK, IMM, ...), and for an immediate its kind and its width in bits.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
type Param struct {
	name     string
	ctype    string
	etype    string
	immType  string
	immWidth int
	memWidth int
	hint     bool
}

// Instr is an instruction that the Intel data names for an intrinsic: the mnemonic, the
// operand form ("zmm {k}, zmm, zmm") and the XED name.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
type Instr struct {
	name string
	form string
	xed  string
}

// Intrinsic is one entry of the Intel Intrinsics Guide.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
type Intrinsic struct {
	name     string
	tech     string
	cpuids   []string
	ret      Param
	params   []Param
	desc     string
	op       string
	instrs   []Instr
	category string
	sequence bool
	vexEq    bool
}

// LoadIntel reads the data file of the Intel Intrinsics Guide.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func LoadIntel(path string) ([]*Intrinsic, error) {
	f, err := os.Open(path)
	if err != nil {
		return nil, fmt.Errorf("intel data: %w", err)
	}

	defer func() {
		_ = f.Close()
	}()

	root, err := ParseXML(f)
	if err != nil {
		return nil, err
	}

	var (
		nodes = root.Kids("intrinsic")
		out   = make([]*Intrinsic, 0, len(nodes))
	)

	for _, n := range nodes {
		out = append(out, IntrinsicOf(n))
	}

	return out, nil
}

// The values of the Intel data that the generator tests: a true attribute, the void
// type, and the immediate types of an index scale, of a rounding control, and of the two
// parts of the immediate of getmant.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
//   - 2026-12-25 15:30: the immediate types of getmant
const (
	DataTrue    = "TRUE"
	TypeVoid    = "void"
	ImmScale    = "_MM_INDEX_SCALE"
	ImmRound    = "_MM_FROUND"
	ImmMantNorm = "_MM_MANTISSA_NORM"
	ImmMantSign = "_MM_MANTISSA_SIGN"
)

// IntrinsicOf converts an <intrinsic> element.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func IntrinsicOf(n *Node) *Intrinsic {
	in := &Intrinsic{
		name:     n.Attr("name"),
		tech:     n.Attr("tech"),
		cpuids:   nil,
		ret:      ParamOf(nil),
		params:   nil,
		desc:     strings.TrimSpace(n.Kid("description")),
		op:       strings.Trim(n.Kid("operation"), "\n\t "),
		instrs:   nil,
		category: n.Kid("category"),
		sequence: n.Attr("sequence") == DataTrue,
		vexEq:    n.Attr("vexEq") == DataTrue,
	}

	for _, c := range n.Kids("CPUID") {
		in.cpuids = append(in.cpuids, strings.TrimSpace(c.text.String()))
	}

	if r := n.Kids("return"); len(r) > 0 {
		in.ret = ParamOf(r[0])
	}

	for _, p := range n.Kids("parameter") {
		if p.Attr("type") == TypeVoid {
			continue
		}

		in.params = append(in.params, ParamOf(p))
	}

	for _, i := range n.Kids("instruction") {
		in.instrs = append(
			in.instrs,
			Instr{name: i.Attr("name"), form: i.Attr("form"), xed: i.Attr("xed")},
		)
	}

	return in
}

// ParamOf converts a <parameter> or <return> element; nil gives a void result.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func ParamOf(n *Node) Param {
	if n == nil {
		return Param{
			name:     "",
			ctype:    TypeVoid,
			etype:    "",
			immType:  "",
			immWidth: 0,
			memWidth: 0,
			hint:     false,
		}
	}

	width, _ := strconv.Atoi(n.Attr("immwidth"))
	mem, _ := strconv.Atoi(n.Attr("memwidth"))

	return Param{
		name:     n.Attr("varname"),
		ctype:    n.Attr("type"),
		etype:    n.Attr("etype"),
		immType:  n.Attr("immtype"),
		immWidth: width,
		memWidth: mem,
		hint:     n.Attr("hint") == DataTrue,
	}
}

// Name gives the name of the intrinsic.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func (in *Intrinsic) Name() string {
	return in.name
}

// IsImm tells whether the parameter is an immediate (a constant of the instruction).
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func (p Param) IsImm() bool {
	return p.etype == "IMM" || strings.HasPrefix(p.ctype, "const int") ||
		strings.HasPrefix(p.ctype, "constexpr")
}

// IsVoid tells whether the result is void.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func (p Param) IsVoid() bool {
	return p.ctype == TypeVoid
}
