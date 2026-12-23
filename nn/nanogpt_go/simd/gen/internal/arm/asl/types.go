package asl

import (
	"sort"
	"strconv"
	"strings"

	"github.com/thebagchi/jexp/nn/nanogpt_go/simd/gen/internal/arm"
)

// The Go types of the scalars of NEON that Go does not have.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
const (
	ArmGoFloat16  = "Float16"
	ArmGoBFloat16 = "BFloat16"
	ArmGoPoly8    = "Poly8"
	ArmGoPoly16   = "Poly16"
	ArmGoPoly64   = "Poly64"
	ArmGoPoly128  = "Poly128"
	ArmGoMFloat8  = "MFloat8"
)

// ArmGoScalars gives the definitions of the scalar types of NEON that Go does not have:
// the 16-bit floats as the types of the runtime, the polynomials and the 8-bit floats
// as their bits.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func ArmGoScalars() [][2]string {
	return [][2]string{
		{ArmGoFloat16, "= internal.F16"},
		{ArmGoBFloat16, "= internal.BF16"},
		{ArmGoPoly8, "uint8"},
		{ArmGoPoly16, "uint16"},
		{ArmGoPoly64, "uint64"},
		{ArmGoPoly128, "[2]uint64"},
		{ArmGoMFloat8, "uint8"},
	}
}

// ArmGoBases are the Go names of the base types of NEON: the prefix of a vector type and
// the Go type of one element, by the base and lane bits of the C type. The element of an
// integer or a float of Go is the base; the element of a scalar of ArmGoScalars is the
// prefix.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func ArmGoBases() map[string][2]string {
	var (
		out    = map[string][2]string{}
		gos    = []string{"int8", "int16", "int32", "int64", GoFloat32, GoFloat64}
		scalar = make([]string, 0, len(ArmGoScalars()))
	)

	for _, t := range ArmGoScalars() {
		scalar = append(scalar, t[0])
	}

	for _, t := range gos {
		out[t] = [2]string{strings.ToUpper(t[:1]) + t[1:], t}
		if strings.HasPrefix(t, "int") {
			out["u"+t] = [2]string{"Uint" + t[len("int"):], "u" + t}
		}
	}

	for _, t := range scalar {
		out[strings.ToLower(t)] = [2]string{t, t}
	}

	return out
}

// ArmGoType is the Go type of a C type of NEON: its name, and for a vector the type of
// an element and the lanes, for an array of vectors the vector and the count; a pointer
// is a slice of its element.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
type ArmGoType struct {
	name   string
	elem   string
	lanes  int
	vector string
	count  int
	slice  bool
}

// ArmGoTypeOf gives the Go type of a C type, and whether there is one.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func ArmGoTypeOf(ctype string) (ArmGoType, bool) {
	var (
		words = strings.Fields(strings.ReplaceAll(" "+ctype+" ", " const ", " "))
		c     = strings.Join(words, " ")
		none  = ArmGoNamed("")
	)

	if c == CInt {
		return ArmGoNamed(TypInt), true
	}

	if pointee, ok := strings.CutSuffix(c, "*"); ok {
		e, ok := ArmGoTypeOf(strings.TrimSpace(pointee))
		if !ok || e.lanes > 0 {
			return none, false
		}

		t := ArmGoNamed("[]" + e.name)
		t.elem, t.slice = e.name, true

		return t, true
	}

	m := arm.CTypeRe.FindStringSubmatch(c)
	if m == nil || m[0] != c {
		return none, false
	}

	names, ok := ArmGoBases()[c[:strings.IndexAny(c, "0123456789")]+m[1]]
	if !ok {
		return none, false
	}

	return ArmGoTypeShape(names, m[2], m[3]), true
}

// ArmGoTypeShape gives the Go type of a base type of NEON with its names (ArmGoBases), of
// the lanes and the registers of the C type: a scalar without lanes, a vector without
// registers, else an array of vectors.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func ArmGoTypeShape(names [2]string, lanesText, regsText string) ArmGoType {
	if lanesText == "" {
		return ArmGoNamed(names[1])
	}

	var (
		vec = names[0] + "x" + lanesText
		t   = ArmGoNamed(vec)
	)

	t.elem = names[1]
	t.lanes, _ = strconv.Atoi(lanesText)

	if regsText != "" {
		t.name, t.vector = vec+"x"+regsText, vec
		t.count, _ = strconv.Atoi(regsText)
	}

	return t
}

// ArmGoNamed gives the Go type of the name: not a vector, an array or a slice.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func ArmGoNamed(name string) ArmGoType {
	return ArmGoType{name: name, elem: "", lanes: 0, vector: "", count: 0, slice: false}
}

// ArmGoTypeDecl is the declaration of a Go type of NEON in the types file.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
type ArmGoTypeDecl struct {
	Name string
	Def  string
	Doc  string
}

// ArmGoTypeDecls gives the declarations of the vector types and arrays of vectors that the
// C types need, in order of name.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func ArmGoTypeDecls(ctypes []string) []ArmGoTypeDecl {
	seen := map[string]ArmGoTypeDecl{}

	for _, c := range ctypes {
		t, ok := ArmGoTypeOf(c)
		if !ok || t.lanes == 0 {
			continue
		}

		var (
			doc   = "is " + strings.TrimSpace(strings.TrimPrefix(c, "const ")) + "."
			n     = strconv.Itoa(t.lanes)
			lanes = "[" + n + "]" + t.elem
		)

		seen[t.name] = ArmGoTypeDecl{Name: t.name, Def: lanes, Doc: doc}

		if t.count > 0 {
			var (
				regs = "[" + strconv.Itoa(t.count) + "]" + t.vector
				vdoc = "is a vector of " + n + " " + t.elem + "."
			)

			seen[t.name] = ArmGoTypeDecl{Name: t.name, Def: regs, Doc: doc}
			seen[t.vector] = ArmGoTypeDecl{Name: t.vector, Def: lanes, Doc: vdoc}
		}
	}

	out := make([]ArmGoTypeDecl, 0, len(seen))
	for _, d := range seen {
		out = append(out, d)
	}

	sort.Slice(out, func(i, j int) bool {
		return out[i].Name < out[j].Name
	})

	return out
}
