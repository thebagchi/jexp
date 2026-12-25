package x86

import (
	"maps"
	"slices"
	"strconv"
	"strings"

	"github.com/thebagchi/jexp/nn/nanogpt_go/simd/gen/internal/core"
)

// The pad parameter of a unit: its C type and name. Any vector type takes one vector
// register.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
const (
	PadType = "__m128"
	PadName = "pad"
)

// The variants of a unit: the instruction as the Intel data names it, and the VEX form of
// an SSE intrinsic (compiled with AVX on).
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
const (
	VariantBase = ""
	VariantVEX  = "VEX"
)

// The immediates of the oracle: the rounding and SAE arguments, the scale of a gather,
// and the values tried, in order, for the other immediates (each immediate of an
// intrinsic gets a different value, so that the operand can be found by its value).
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
const (
	RoundArg  = "(_MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC)"
	SaeArg    = "_MM_FROUND_NO_EXC"
	ScaleArg  = 4
	ImmValues = "5,6,7,3,2,1"
)

// Unit is one C function of the oracle: an intrinsic, its variant, the compiler and its
// options, the value given to each immediate, and the place of the parameters in the C
// function. With pad, a first parameter that the intrinsic does not use takes the first
// vector register, so that the result has a register of its own; order is the order of
// the parameters of the intrinsic (by index) in the C function, nil for their own order.
// needs has the CPU features that the code needs and the Intel data does not name. split
// names the immediate of a unit for one value of it (see SplitDropped), "" for the others.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
//   - 2026-12-18 00:17: Fix the SIMD generator and remove the Intel and Arm descriptions
//   - 2026-12-25 16:00: split, a unit for one value of an immediate
type Unit struct {
	in       *Intrinsic
	variant  string
	compiler string
	flags    []string
	imms     map[string]int
	fn       string
	pad      bool
	order    []int
	needs    string
	split    string
}

// NewUnit gives the unit of the intrinsic and the variant, with the function name fn.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
//   - 2026-12-18 00:17: Fix the SIMD generator and remove the Intel and Arm descriptions
//   - 2026-12-25 16:00: split
func NewUnit(in *Intrinsic, variant, fn string) *Unit {
	u := &Unit{
		in:       in,
		variant:  variant,
		compiler: core.CompilerGCC,
		flags:    nil,
		imms:     map[string]int{},
		fn:       fn,
		pad:      false,
		order:    nil,
		needs:    "",
		split:    "",
	}

	if UsesMMX(in) {
		u.compiler = core.CompilerClang
	}

	u.flags = FlagsOf(in, variant, "")
	AssignImms(u)

	return u
}

// UsesMMX tells whether the intrinsic has an __m64 parameter or result.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func UsesMMX(in *Intrinsic) bool {
	if strings.HasPrefix(in.ret.ctype, "__m64") {
		return true
	}

	for _, p := range in.params {
		if strings.HasPrefix(p.ctype, "__m64") {
			return true
		}
	}

	return false
}

// AssignImms gives each immediate parameter of the unit a value that no other immediate
// of the intrinsic has, within its width.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
//   - 2026-12-25 15:30: the values come from AssignImmsFrom
func AssignImms(u *Unit) {
	AssignImmsFrom(u, ImmValues)
}

// AssignImmsFrom gives each immediate parameter of the unit the first value of the list
// (comma separated) that fits its width and that no other immediate of the intrinsic has.
//
// Revisions:
//   - 2026-12-25 15:30: initial creation
func AssignImmsFrom(u *Unit, values string) {
	var used []int

	for _, p := range u.in.params {
		if !p.IsImm() || IsRoundParam(p) || p.immType == ImmScale {
			continue
		}

		limit := ImmLimit(p)

		for f := range strings.SplitSeq(values, ",") {
			v, _ := strconv.Atoi(f)
			if v <= limit && !slices.Contains(used, v) {
				u.imms[p.name] = v
				used = append(used, v)

				break
			}
		}
	}
}

// ImmLimit gives the largest value of an immediate parameter.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
//   - 2026-12-25 15:30: ImmMantNorm and ImmMantSign
func ImmLimit(p Param) int {
	limits := map[string]int{
		ImmMantNorm:  MantNormMax,
		ImmMantSign:  MantSignMax,
		"_MM_CMPINT": CmpIntMax,
		"_CMP_":      CmpMax,
		ImmRound:     RoundImmMax,
	}

	if v, ok := limits[p.immType]; ok {
		return v
	}

	if p.immWidth > 0 && p.immWidth < ByteBits {
		return 1<<p.immWidth - 1
	}

	return ByteMax
}

// The largest values of the immediates of a kind: the two parts of the immediate of
// getmant, the predicate of an integer and of a float compare, and the rounding control.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
const (
	MantNormMax = 3
	MantSignMax = 2
	CmpIntMax   = 7
	CmpMax      = 31
	RoundImmMax = 15
)

// ByteBits is the number of bits of a byte; ByteMax is its largest value.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
const (
	ByteBits = 8
	ByteMax  = 255
)

// IsRoundParam tells whether the parameter is the rounding or SAE argument of an
// instruction with embedded rounding ({er} or {sae}).
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func IsRoundParam(p Param) bool {
	return p.hint && (p.immType == ImmRound || p.immType == "_MM_FROUND_SAE")
}

// CArg gives the C argument of the parameter: its name, or the constant of an immediate.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func (u *Unit) CArg(i int, p Param) string {
	switch {
	case IsRoundParam(p) && p.immType == ImmRound:
		return RoundArg
	case IsRoundParam(p):
		return SaeArg
	case p.immType == ImmScale:
		return strconv.Itoa(ScaleArg)
	case p.IsImm():
		return strconv.Itoa(u.imms[p.name])
	}

	return "p" + strconv.Itoa(i)
}

// Fn gives the name of the C function of the unit.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func (u *Unit) Fn() string {
	return u.fn
}

// Intrinsic gives the name of the intrinsic of the unit.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func (u *Unit) Intrinsic() string {
	return u.in.name
}

// Void tells whether the intrinsic has no result.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func (u *Unit) Void() bool {
	return u.in.ret.IsVoid()
}

// Return gives "return " for an intrinsic with a result, and "" for a void one.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func (u *Unit) Return() string {
	if u.in.ret.IsVoid() {
		return ""
	}

	return "return "
}

// CRet gives the C result type of the function.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func (u *Unit) CRet() string {
	return CType(u.in.ret.ctype)
}

// CParams gives the C parameters of the function: one for each parameter of the
// intrinsic that is not an immediate, in the order of the unit, after the pad parameter.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func (u *Unit) CParams() []string {
	var params []string

	if u.pad {
		params = append(params, PadType+" "+PadName)
	}

	for _, i := range u.ParamOrder() {
		if p := u.in.params[i]; !p.IsImm() {
			params = append(params, CType(p.ctype)+" p"+strconv.Itoa(i))
		}
	}

	if len(params) == 0 {
		return []string{TypeVoid}
	}

	return params
}

// ParamOrder gives the indexes of the parameters of the intrinsic in the order of the C
// function.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func (u *Unit) ParamOrder() []int {
	if u.order != nil {
		return u.order
	}

	order := make([]int, len(u.in.params))
	for i := range order {
		order[i] = i
	}

	return order
}

// CArgs gives the C arguments of the call of the intrinsic.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func (u *Unit) CArgs() []string {
	args := make([]string, 0, len(u.in.params))

	for i, p := range u.in.params {
		args = append(args, u.CArg(i, p))
	}

	return args
}

// CType gives the C spelling of a type of the Intel data (which uses MSVC names).
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func CType(t string) string {
	//nolint:dupword // "long long" is a C type
	r := strings.NewReplacer(
		"unsigned __int64", "unsigned long long",
		"__int64", "long long",
		"__int32", "int",
		"__int16", "short",
		"__int8", "char",
		"__bfloat16", "__bf16",
		"constexpr ", "",
	)

	return r.Replace(t)
}

// GroupKey gives the key of the compiler run of the unit: units with the same compiler
// and options compile in one file.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func (u *Unit) GroupKey() string {
	return u.compiler + " " + strings.Join(u.flags, " ")
}

// FlagsOf gives the compiler options of the intrinsic: the -m option of each CPU
// feature, -mavx for the VEX variant, and the options of more.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
//   - 2026-12-18 00:17: Fix the SIMD generator and remove the Intel and Arm descriptions
func FlagsOf(in *Intrinsic, variant, more string) []string {
	set := map[string]bool{"-march=x86-64": true}

	for f := range strings.FieldsSeq(more) {
		set[f] = true
	}

	for _, c := range in.cpuids {
		for f := range strings.SplitSeq(FeatureFlag(c), " ") {
			if f != "" {
				set[f] = true
			}
		}
	}

	if variant == VariantVEX {
		set["-mavx"] = true
	}

	return slices.Sorted(maps.Keys(set))
}

// WideFlags gives the gcc options of the family of an intrinsic: the features that its
// family assumes. The generator uses them only for the intrinsics that do not compile to a
// macro with the features of the Intel data, because the compiler can then use instructions
// that the CPU does not have. SSE intrinsics compile without AVX, so that they keep their
// legacy encoding.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
//   - 2026-12-18 00:17: Fix the SIMD generator and remove the Intel and Arm descriptions
func WideFlags(in *Intrinsic, variant string) string {
	switch {
	case in.tech == "AVX-512" || HasTypePrefix(in, "__m512") || HasTypePrefix(in, "__mmask"):
		return "-mavx512f -mavx512vl -mavx512bw -mavx512dq -mavx2 -mfma"
	case in.tech == "AVX_ALL" || variant == VariantVEX:
		return "-mavx2 -mfma -mf16c"
	default:
		return "-msse4.2"
	}
}

// HasTypePrefix tells whether the C type of a parameter or of the result starts with the
// prefix.
//
// Revisions:
//   - 2026-12-18 00:17: initial creation
func HasTypePrefix(in *Intrinsic, prefix string) bool {
	return strings.HasPrefix(in.ret.ctype, prefix) ||
		slices.ContainsFunc(in.params, func(p Param) bool {
			return strings.HasPrefix(p.ctype, prefix)
		})
}

// FeatureFlag gives the gcc options that enable a CPU feature of the Intel data.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func FeatureFlag(cpuid string) string {
	special := map[string]string{
		"AVX512IFMA52":   "-mavx512ifma",
		"AVX_VNNI":       "-mavxvnni",
		"AVX_VNNI_INT8":  "-mavxvnniint8",
		"AVX_NE_CONVERT": "-mavxneconvert",
		"AVX_IFMA":       "-mavxifma",
		"PCLMULQDQ":      "-mpclmul",
		"BMI1":           "-mbmi",
		"RDRAND":         "-mrdrnd",
		"XSS":            "-mxsaves",
		"CET_SS":         "-mshstk",
		"KEYLOCKER":      "-mkl",
		"KEYLOCKER_WIDE": "-mwidekl",
		"MONITOR":        "-msse3",
		"RAO_INT":        "-mraoint",
		"AMX-TILE":       "-mamx-tile",
		"AMX-INT8":       "-mamx-int8",
		"AMX-BF16":       "-mamx-bf16",
		"AMX-FP16":       "-mamx-fp16",
		"AMX-COMPLEX":    "-mamx-complex",
		"AVX_VNNI_INT16": "",
		"SHA512":         "",
		"SM3":            "",
		"SM4":            "",
		"USER_MSR":       "",
		"RDTSCP":         "",
		"MPX":            "",
		"INVPCID":        "",
		"TSC":            "",
		"SSE4.1":         "-msse4.1",
		"SSE4.2":         "-msse4.2",
	}

	if f, ok := special[cpuid]; ok {
		return f
	}

	r := strings.NewReplacer("_", "", "-", "", ".", "")

	return "-m" + strings.ToLower(r.Replace(cpuid))
}
