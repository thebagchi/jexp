package arm

import (
	"encoding/json"
	"fmt"
	"slices"
	"strconv"
	"strings"

	"github.com/thebagchi/jexp/nn/nanogpt_go/simd/gen/internal/core"
)

// In is one NEON intrinsic of the Arm data: its name, the C type of its result, its
// parameters, the group, the registers of the result, the instructions
// and the id of its operation.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
//   - 2026-12-18 00:17: Fix the SIMD generator and remove the Intel and Arm descriptions
type In struct {
	name    string
	ret     string
	args    []Arg
	group   string
	results []Result
	instrs  []Instr
	op      string
}

// Arg is one parameter of an intrinsic: its C type, its name, the register that the
// data gives it ("Vn.4S", "Xn"; empty when none), and the range of a constant.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
type Arg struct {
	ctype string
	name  string
	reg   string
	lo    int
	hi    int
	imm   bool
}

// Result is one register of the result: the register ("Vd.4S") and what it holds
// ("result", "result.val[1]").
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
type Result struct {
	reg  string
	what string
}

// Instr is one instruction of an intrinsic: the mnemonic and the operands in the
// syntax of the Arm data ("Vd.4S,Vn.4S,Vm.4S").
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
type Instr struct {
	mnem string
	ops  string
}

// Name gives the name of the intrinsic.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func (in *In) Name() string {
	return in.name
}

// LoadArm reads the Arm data file and gives the NEON intrinsics of A64, in the order of
// the file. The intrinsics that move data between NEON and SVE registers are left out.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func LoadArm(path string) ([]*In, error) {
	data, err := core.ReadFile(path)
	if err != nil {
		return nil, err
	}

	var items []map[string]any
	if err := json.Unmarshal(data, &items); err != nil {
		return nil, fmt.Errorf("%s: %w", path, err)
	}

	var out []*In

	for _, m := range items {
		if !slices.Contains(Strs(m["SIMD_ISA"]), "Neon") ||
			!slices.Contains(Strs(m["Architectures"]), "A64") ||
			strings.HasPrefix(Str(m["name"]), "sv") {
			continue
		}

		out = append(out, InOf(m))
	}

	return out, nil
}

// InOf gives the intrinsic of one item of the Arm data.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
//   - 2026-12-18 00:17: Fix the SIMD generator and remove the Intel and Arm descriptions
func InOf(m map[string]any) *In {
	ret, _ := m["return_type"].(map[string]any)
	in := &In{
		name:    Str(m["name"]),
		ret:     Str(ret["value"]),
		args:    nil,
		group:   Str(m["instruction_group"]),
		results: nil,
		instrs:  nil,
		op:      Str(m["Operation"]),
	}

	prep, _ := m["Arguments_Preparation"].(map[string]any)
	for _, a := range Strs(m["arguments"]) {
		in.args = append(in.args, ArgOf(a, prep))
	}

	for _, r := range List(m["results"]) {
		obj, _ := r.(map[string]any)
		for reg, what := range obj {
			in.results = append(in.results, Result{reg: reg, what: Str(what)})
		}
	}

	// The data lists the registers of a result from the last to the first.
	slices.SortFunc(in.results, func(a, b Result) int {
		return strings.Compare(a.what, b.what)
	})

	for _, block := range List(m["instructions"]) {
		obj, _ := block.(map[string]any)
		for _, ins := range List(obj["list"]) {
			o, _ := ins.(map[string]any)
			in.instrs = append(in.instrs, Instr{
				mnem: Str(o["base_instruction"]),
				ops:  Str(o["operands"]),
			})
		}
	}

	return Fix(in)
}

// ArgOf gives the parameter of the declaration decl ("const int lane"), with its
// register or range from prep.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func ArgOf(decl string, prep map[string]any) Arg {
	var (
		cut   = strings.LastIndexAny(decl, " *")
		name  = decl[cut+1:]
		p, _  = prep[name].(map[string]any)
		lo, l = p["minimum"]
		hi, h = p["maximum"]
	)

	a := Arg{
		ctype: strings.TrimSpace(decl[:cut+1]),
		name:  name,
		reg:   Str(p["register"]),
		lo:    0,
		hi:    0,
		imm:   false,
	}

	if l && h {
		a.imm = true
		a.lo, _ = strconv.Atoi(Str(lo))
		a.hi, _ = strconv.Atoi(Str(hi))
	}

	return a
}

// Str gives v as a string, or "" when it is none.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func Str(v any) string {
	s, _ := v.(string)

	return s
}

// List gives v as a list, or nil when it is none.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func List(v any) []any {
	l, _ := v.([]any)

	return l
}

// Strs gives the strings of the list v.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
//   - 2026-12-19 10:31: quantized matrices, Q1_0, SWAR decoders, var blocks
func Strs(v any) []string {
	var (
		list = List(v)
		out  = make([]string, 0, len(list))
	)

	for _, x := range list {
		out = append(out, Str(x))
	}

	return out
}
