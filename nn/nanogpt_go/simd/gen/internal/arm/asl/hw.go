package asl

import (
	"fmt"
	"go/format"
	"maps"
	"path/filepath"
	"sort"
	"strconv"
	"strings"

	"github.com/thebagchi/jexp/nn/nanogpt_go/simd/gen/internal/arm"
	"github.com/thebagchi/jexp/nn/nanogpt_go/simd/gen/internal/core"
)

// The sizes of the Arm hardware test: the bytes of the memory of a pointer parameter, the
// random cases of each entry, and the values of a constant that it tries.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
const (
	ArmHwMem   = 64
	ArmHwCases = 200
)

// ArmHwEntry is one intrinsic with its constants fixed.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
type ArmHwEntry struct {
	w    ArmWrap
	imms map[string]int
	id   int
}

// ArmHwKnown gives the intrinsics where gcc compiles another instruction than the one of
// the Arm data, so that some results differ, and why.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
//   - 2026-12-19 10:31: quantized matrices, Q1_0, SWAR decoders, var blocks
func ArmHwKnown() map[string]string {
	var (
		fused  = "gcc does not fuse the multiply and the add"
		nanMax = "gcc gives the number for a quiet NaN, as FMAXNM and FMINNM do"
		order  = "gcc swaps the operands: the NaN of the result, or its sign, can change"
	)

	return map[string]string{
		"vfma_n_f64": fused, "vfms_n_f64": fused, "vmaxh_f16": nanMax, "vminh_f16": nanMax,
		"vfma_laneq_f16": order, "vfmah_laneq_f16": order, "vfms_laneq_f64": order,
	}
}

// ArmCSize gives the bytes of a C type of NEON, or 0.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func ArmCSize(ctype string) int {
	m := arm.CTypeRe.FindStringSubmatch(ctype)
	if m == nil {
		return 0
	}

	lane, _ := strconv.Atoi(m[1])

	return lane * arm.Atoi1(m[2]) * arm.Atoi1(m[3]) / ArmByteBits
}

// ArmHwEntries gives the entries of the wrappers: for each constant its lowest, middle and
// highest value, at most 9 choices.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func ArmHwEntries(e ArmGoEquiv) []ArmHwEntry {
	var out []ArmHwEntry

	for _, feat := range SortedKeys(e.byFeature) {
		for _, w := range e.byFeature[feat] {
			for _, c := range ArmHwChoices(w.form.In().Args()) {
				out = append(out, ArmHwEntry{w: w, imms: c, id: len(out)})
			}
		}
	}

	return out
}

// ArmHwChoices gives the choices of the constants of the parameters: each choice gives
// each constant its lowest, middle or highest value.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func ArmHwChoices(args []arm.Arg) []map[string]int {
	choices := []map[string]int{{}}

	for _, a := range args {
		if !a.Imm() {
			continue
		}

		var (
			vals = Unique([]int{a.Lo(), (a.Lo() + a.Hi()) / 2, a.Hi()})
			next = make([]map[string]int, 0, len(choices)*len(vals))
		)

		for _, c := range choices {
			for _, v := range vals {
				m := map[string]int{a.Name(): v}
				maps.Copy(m, c)

				next = append(next, m)
			}
		}

		choices = next
	}

	return choices
}

// SortedKeys gives the keys of a map in order.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func SortedKeys[T any](m map[string]T) []string {
	out := make([]string, 0, len(m))
	for k := range m {
		out = append(out, k)
	}

	sort.Strings(out)

	return out
}

// Unique gives the values without repeats, in order.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func Unique(vals []int) []int {
	var out []int

	seen := map[int]bool{}

	for _, v := range vals {
		if !seen[v] {
			seen[v] = true
			out = append(out, v)
		}
	}

	return out
}

// CLocal gives the C type of a local for a parameter type: without const.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func CLocal(ctype string) string {
	return strings.Join(strings.Fields(strings.ReplaceAll(" "+ctype+" ", " const ", " ")), " ")
}

// ArmACLE gives the ACLE macro that gcc defines when the CPU has a feature; a feature
// without one is never tested.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func ArmACLE() map[string]string {
	return map[string]string{
		"aes":           "AES",
		"bf16":          GoBF16,
		"crc":           "CRC32",
		"dotprod":       "DOTPROD",
		"fcma":          "COMPLEX",
		"fcma_fullfp16": "COMPLEX",
		"fp16fml":       "FP16_FML",
		"frint3264":     "FRINT",
		"fullfp16":      "FP16_VECTOR_ARITHMETIC",
		"i8mm":          "MATMUL_INT8",
		"rdm":           "QRDMX",
		"sha2":          "SHA2",
		"sha3":          "SHA3",
		"sm4":           "SM4",
	}
}

// Guard gives the #if that keeps the entry when the CPU has its feature and skip.h does
// not drop it.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func (h ArmHwEntry) Guard() string {
	cond := fmt.Sprintf("#if !defined(SKIP_%d)", h.id)

	// gcc has the intrinsics of bfloat16 only with BF16, and of mfloat8 not on this CPU.
	parts := make([]string, 0, 1+len(h.w.form.In().Args()))
	parts = append(parts, h.w.form.In().Ret())

	for _, a := range h.w.form.In().Args() {
		parts = append(parts, a.Ctype())
	}

	types := strings.Join(parts, " ")

	switch {
	case strings.Contains(types, "bfloat16"):
		cond += " && defined(__ARM_FEATURE_BF16)"
	case strings.Contains(types, "mfloat8"), strings.Contains(h.w.form.In().Name(), "_mf8"):
		cond += " && 0"
	}

	switch m, ok := ArmACLE()[h.w.feature]; {
	case h.w.feature == arm.NEON:
	case ok:
		cond += " && defined(__ARM_FEATURE_" + m + ")"
	default:
		cond += " && 0"
	}

	return cond
}

// C gives the C function of the entry.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func (h ArmHwEntry) C() string {
	var (
		b    strings.Builder
		args []string
		off  = 0
		in   = h.w.form.In()
	)

	fmt.Fprintf(&b, "/* entry %d %s */\n%s\n", h.id, in.Name(), h.Guard())
	fmt.Fprintf(&b, "static void hw_%d(const uint8_t *in, uint8_t *mem, uint8_t *out) {\n",
		h.id)

	for _, a := range in.Args() {
		p := "p_" + a.Name()

		switch {
		case a.Imm():
			args = append(args, strconv.Itoa(h.imms[a.Name()]))
		case strings.Contains(a.Ctype(), "*"):
			args = append(args, "("+a.Ctype()+")mem")
		default:
			const local = "\t%s %s; memcpy(&%s, in + %d, %d);\n"

			size := ArmCSize(a.Ctype())

			fmt.Fprintf(&b, local, CLocal(a.Ctype()), p, p, off, size)

			args = append(args, p)
			off += size
		}
	}

	call := in.Name() + "(" + strings.Join(args, ", ") + ")"
	if in.Ret() == TypeVoid {
		fmt.Fprintf(&b, "\t%s;\n", call)
	} else {
		const ret = "\t%s r = %s;\n\tmemcpy(out, &r, sizeof r);\n"

		fmt.Fprintf(&b, ret, CLocal(in.Ret()), call)
	}

	b.WriteString("}\n#endif\n")

	return b.String()
}

// GoTypeName gives the Go type of a parameter in package main: the types of arm with
// their package.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func GoTypeName(name string) string {
	switch {
	case strings.HasPrefix(name, "[]"):
		return "[]" + GoTypeName(name[2:])
	case name != "" && name[0] >= 'A' && name[0] <= 'Z':
		return "arm." + name
	}

	return name
}

// Go gives the Go function of the entry, which calls the Go equivalent.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func (h ArmHwEntry) Go() string {
	var (
		b    strings.Builder
		args []string
		off  = 0
		in   = h.w.form.In()
		mems []string
	)

	b.WriteString("func(in, mem, out []byte) {\n")

	for _, a := range in.Args() {
		t, _ := ArmGoTypeOf(a.Ctype())
		g := "p_" + a.Name()

		switch {
		case a.Imm():
			args = append(args, strconv.Itoa(h.imms[a.Name()]))
		case t.slice:
			const slice = "\t%s := make(%s, %d)\n\tGet(mem, %s)\n"

			var (
				pointee = strings.TrimSuffix(CLocal(a.Ctype()), "*")
				elem    = ArmCSize(strings.TrimSpace(pointee))
			)

			fmt.Fprintf(&b, slice, g, GoTypeName(t.name), ArmHwMem/max(elem, 1), g)

			args = append(args, g)
			mems = append(mems, g)
		default:
			const value = "\tvar %s %s\n\tGet(in[%d:%d], &%s)\n"

			size := ArmCSize(a.Ctype())

			fmt.Fprintf(&b, value, g, GoTypeName(t.name), off, off+size, g)

			args = append(args, g)
			off += size
		}
	}

	call := "arm." + h.w.name + "(" + strings.Join(args, ", ") + ")"
	if in.Ret() == TypeVoid {
		b.WriteString("\t" + call + "\n")
	} else {
		b.WriteString("\tPut(out, " + call + ")\n")
	}

	for _, m := range mems {
		b.WriteString("\tPut(mem, " + m + ")\n")
	}

	b.WriteString("}")

	return b.String()
}

// ID gives the number of the entry.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func (h ArmHwEntry) ID() int {
	return h.id
}

// Known gives why gcc may give another result than the Go equivalent, or "".
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func (h ArmHwEntry) Known() string {
	return ArmHwKnown()[h.w.form.In().Name()]
}

// InSize gives the bytes of the inputs of the entry.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func (h ArmHwEntry) InSize() int {
	n := 0

	for _, a := range h.w.form.In().Args() {
		if !a.Imm() && !strings.Contains(a.Ctype(), "*") {
			n += ArmCSize(a.Ctype())
		}
	}

	return n
}

// Label gives the name of the entry with its constants.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func (h ArmHwEntry) Label() string {
	var parts []string

	for _, a := range h.w.form.In().Args() {
		if a.Imm() {
			parts = append(parts, a.Name()+"="+strconv.Itoa(h.imms[a.Name()]))
		}
	}

	if len(parts) == 0 {
		return h.w.form.In().Name()
	}

	return h.w.form.In().Name() + "(" + strings.Join(parts, ",") + ")"
}

// ArmHwWrite writes the program of the hardware test into dir: hw.c, main.go, entries.go,
// go.mod and go.work (with the module at simd, a path from dir), and skip.py, which drops
// the entries that gcc does not compile.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func ArmHwWrite(dir, simd string, entries []ArmHwEntry) error {
	if err := core.MakeDir(dir); err != nil {
		return err
	}

	files := map[string]string{
		"skip.h":  "",
		"go.mod":  "module armhw\n\ngo 1.27\n",
		"go.work": "go 1.27\n\nuse (\n\t.\n\t" + simd + "\n)\n",
	}

	for name, tmpl := range ArmHwTemplates() {
		text, err := Render(tmpl, entries)
		if err != nil {
			return err
		}

		files[name] = text
	}

	for name, text := range files {
		data := []byte(text)

		if strings.HasSuffix(name, ".go") {
			code, err := format.Source(data)
			if err != nil {
				return fmt.Errorf("%s: %w", name, err)
			}

			data = code
		}

		if err := core.WriteFile(filepath.Join(dir, name), data); err != nil {
			return err
		}
	}

	return nil
}

// ArmHwTemplates gives the template of each file of the hardware test that has one.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func ArmHwTemplates() map[string]string {
	return map[string]string{
		"hw.c":       "armhw.c.tmpl",
		"entries.go": "armhw_entries.go.tmpl",
		"main.go":    "armhw_main.go.tmpl",
		"skip.py":    "armhw_skip.py.tmpl",
	}
}
