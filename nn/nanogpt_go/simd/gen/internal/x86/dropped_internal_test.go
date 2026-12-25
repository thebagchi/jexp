package x86

import (
	"slices"
	"testing"
)

// ParamFor gives a parameter of an intrinsic: its name, its C type and the kind of its
// element (IMM for an immediate, with the width in bits).
//
// Revisions:
//   - 2026-12-25 15:30: initial creation
func ParamFor(name, ctype, etype string, width int) Param {
	return Param{
		name: name, ctype: ctype, etype: etype, immType: "", immWidth: width, memWidth: 0,
		hint: false,
	}
}

// IntrinsicFor gives an intrinsic with the parameters and the instruction that the Intel
// data names.
//
// Revisions:
//   - 2026-12-25 15:30: initial creation
func IntrinsicFor(name, instr string, params ...Param) *Intrinsic {
	return &Intrinsic{
		name: name, tech: "SSE_ALL", cpuids: nil,
		ret: ParamFor("dst", "__m128d", "FP64", 0), params: params, desc: "", op: "",
		instrs:   []Instr{{name: instr, form: "", xed: ""}},
		category: "", sequence: false, vexEq: false,
	}
}

// ShapeFrom gives the shape of the unit with the instructions in the lines (Intel syntax,
// as a compiler writes them), and the registers of the calling convention as holders.
//
// Revisions:
//   - 2026-12-25 15:30: initial creation
func ShapeFrom(t *testing.T, u *Unit, lines ...string) *Shape {
	t.Helper()

	sh := &Shape{
		core: nil, code: nil, holders: map[Reg]int{}, result: NoReg(), void: false,
		literal: false, zig: false, why: "",
	}

	for i, r := range ArgRegs(u) {
		sh.holders[Key(r)] = i
	}

	for _, l := range lines {
		ins, ok := ParseIns(NormalSpace(StripComment(l)))
		if !ok {
			t.Fatalf("parse %q", l)
		}

		sh.core = append(sh.core, ins)
	}

	return sh
}

// TestDroppedImm checks _mm_shuffle_pd: with imm8 3 the code is unpckhpd and drops imm8;
// with imm8 1 the code is shufpd and uses all the parameters. Only shufpd (also in the
// VEX form) is an instruction that the Intel data names.
//
// Revisions:
//   - 2026-12-25 15:30: initial creation
func TestDroppedImm(t *testing.T) {
	t.Parallel()

	in := IntrinsicFor(
		"_mm_shuffle_pd",
		"shufpd",
		ParamFor("a", "__m128d", "FP64", 0),
		ParamFor("b", "__m128d", "FP64", 0),
		ParamFor("imm8", "const int", "IMM", 2),
	)

	u := NewUnit(in, VariantBase, "F0")
	if u.imms["imm8"] != 3 {
		t.Fatalf("imm8 = %d, want 3", u.imms["imm8"])
	}

	if got := Dropped(u, ShapeFrom(t, u, "unpckhpd xmm0, xmm1")); !slices.Equal(
		got,
		[]string{"imm8"},
	) {
		t.Errorf("unpckhpd: dropped %v, want [imm8]", got)
	}

	AssignImmsFrom(u, ImmRetryValues)

	for _, c := range []struct {
		line  string
		named bool
	}{
		{line: "shufpd xmm0, xmm1, 1", named: true},
		{line: "vshufpd xmm2, xmm0, xmm1, 1", named: true},
		{line: "vblendps xmm2, xmm0, xmm1, 1", named: false},
	} {
		sh := ShapeFrom(t, u, c.line)
		if got := Dropped(u, sh); got != nil {
			t.Errorf("%s: dropped %v", c.line, got)
		}

		if got := NamedInstrs(u, sh); got != c.named {
			t.Errorf("%s: named %v, want %v", c.line, got, c.named)
		}
	}
}

// TestDroppedReg checks _mm_mask3_fmadd_sd(a, b, c, k): the code of gcc-13 (c*b + c)
// drops a; the code of clang-14, with the space before {k1}, uses a.
//
// Revisions:
//   - 2026-12-25 15:30: initial creation
func TestDroppedReg(t *testing.T) {
	t.Parallel()

	u := NewUnit(IntrinsicFor(
		"_mm_mask3_fmadd_sd",
		"vfmadd231sd",
		ParamFor("a", "__m128d", "FP64", 0),
		ParamFor("b", "__m128d", "FP64", 0),
		ParamFor("c", "__m128d", "FP64", 0),
		ParamFor("k", "__mmask8", "MASK", 0),
	), VariantBase, "F0")

	for _, c := range []struct {
		line string
		want []string
	}{
		{line: "kmovw k1, edi", want: []string{"a", "b", "c"}},
		{line: "vfmadd231sd xmm2{k1}, xmm2, xmm1", want: []string{"a"}},
		{line: "vfmadd231sd\txmm2 {k1}, xmm0, xmm1 # xmm2 = xmm0*xmm1 + xmm2", want: nil},
	} {
		sh := ShapeFrom(t, u, c.line)
		sh.holders[Reg{class: ClassMask, num: 1, bits: 0}] = 3

		if got := Dropped(u, sh); !slices.Equal(got, c.want) {
			t.Errorf("%s: dropped %v, want %v", c.line, got, c.want)
		}
	}
}

// TestDroppedFixed checks the parameters that the code uses without a named operand: the
// tile numbers of AMX, and the registers of a shape with fixed registers (maskmovdqu
// writes at DI).
//
// Revisions:
//   - 2026-12-25 15:30: initial creation
func TestDroppedFixed(t *testing.T) {
	t.Parallel()

	tile := IntrinsicFor(
		"_tile_dpbusd",
		"tdpbusd",
		ParamFor("dst", "constexpr int", "", 0),
		ParamFor("a", "constexpr int", "", 0),
		ParamFor("b", "constexpr int", "", 0),
	)

	u := NewUnit(tile, VariantBase, "F0")
	if got := Dropped(u, ShapeFrom(t, u, "tdpbusd tmm5, tmm6, tmm7")); got != nil {
		t.Errorf("tdpbusd: dropped %v", got)
	}

	move := IntrinsicFor(
		"_mm_maskmoveu_si128",
		"maskmovdqu",
		ParamFor("a", "__m128i", "UI8", 0),
		ParamFor("mask", "__m128i", "UI8", 0),
		ParamFor("mem_addr", "char*", "UI8", 0),
	)

	u = NewUnit(move, VariantBase, "F1")
	sh := ShapeFrom(t, u, "maskmovdqu xmm0, xmm1")

	if got := Dropped(u, sh); !slices.Equal(got, []string{"mem_addr"}) {
		t.Errorf("maskmovdqu: dropped %v, want [mem_addr]", got)
	}

	sh.literal = true
	if got := Dropped(u, sh); got != nil {
		t.Errorf("maskmovdqu with fixed registers: dropped %v", got)
	}
}

// TestSplit checks _mm_prefetch(p, i): the code of each value of i is one instruction
// without i (prefetcht0 for 3), so SplitParam takes i, SplitUnits gives 4 units, and the
// macro of each has the value in its name.
//
// Revisions:
//   - 2026-12-25 16:00: initial creation
func TestSplit(t *testing.T) {
	t.Parallel()

	in := IntrinsicFor(
		"_mm_prefetch",
		"prefetcht0",
		ParamFor("p", "char const*", "UI8", 0),
		ParamFor("i", "int", "IMM", 2),
	)
	in.cpuids = []string{"SSE"}

	u := NewUnit(in, VariantBase, "F0")

	p, ok := SplitParam(u, ShapeFrom(t, u, "prefetcht0 [rdi]"))
	if !ok || p.name != "i" {
		t.Fatalf("SplitParam: %v %v", p.name, ok)
	}

	units := SplitUnits(u, p)
	if len(units) != 4 {
		t.Fatalf("%d units, want 4", len(units))
	}

	if got := MacroName(units[3]); got != "SSE_MM_PREFETCH_3" {
		t.Errorf("name %s", got)
	}

	sh := ShapeFrom(t, units[3], "prefetcht0 [rdi]")
	if got := Dropped(units[3], sh); !slices.Equal(got, []string{"i"}) {
		t.Errorf("dropped %v, want [i]", got)
	}

	shuffle := NewUnit(IntrinsicFor(
		"_mm_shuffle_pd",
		"shufpd",
		ParamFor("a", "__m128d", "FP64", 0),
		ParamFor("b", "__m128d", "FP64", 0),
		ParamFor("imm8", "const int", "IMM", 8),
	), VariantBase, "F1")

	if _, ok := SplitParam(shuffle, ShapeFrom(t, shuffle, "unpckhpd xmm0, xmm1")); ok {
		t.Error("SplitParam takes an 8-bit immediate")
	}
}
