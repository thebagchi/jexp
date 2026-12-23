package x86

import (
	"slices"
	"strings"
	"testing"
)

// NewMaskIntrinsic gives an intrinsic with one instruction for the tests. A parameter is its
// C type and its name.
//
// Revisions:
//   - 2026-12-18 00:17: initial creation
func NewMaskIntrinsic(ret, instr, form string, params ...string) *Intrinsic {
	in := &Intrinsic{
		name: "_test", tech: "", cpuids: nil, ret: ParamOf(nil), params: nil, desc: "",
		op: "", instrs: []Instr{{name: instr, form: form, xed: ""}}, category: "",
		sequence: false, vexEq: false,
	}
	in.ret.ctype = ret

	for _, text := range params {
		p := ParamOf(nil)
		p.ctype, p.name, _ = strings.Cut(text, " ")
		in.params = append(in.params, p)
	}

	return in
}

// TestKMovShape checks the instruction of the intrinsics that only move a mask, and where the
// parameters and the result are.
//
// Revisions:
//   - 2026-12-18 00:17: initial creation
func TestKMovShape(t *testing.T) {
	t.Parallel()

	for _, c := range []struct {
		ret, form string
		args      []string
		want      string
		params    []string
	}{
		{"__mmask64", "k, r64", []string{"int a"}, "kmovq k1,rdi", []string{"DI"}},
		{"int", "r32, k", []string{"__mmask8 a"}, "kmovq eax,k2", []string{"K2"}},
		{"__mmask16", "k, k", []string{"__mmask16 a"}, "kmovq k1,k2", []string{"K2"}},
		{
			"void", "m32, k",
			[]string{"__mmask32* mem", "__mmask32 a"},
			"kmovq DWORD PTR [rdi],k2",
			[]string{"DI", "K2"},
		},
	} {
		sh, ok := KMovShape(NewMaskIntrinsic(c.ret, "KMOVQ", c.form, c.args...))
		if !ok || len(sh.core) != 1 || sh.core[0].text != c.want {
			t.Fatalf("%s: got %+v (%v)", c.want, sh.core, ok)
		}

		got := make([]string, len(c.params))
		for reg, p := range sh.holders {
			got[p] = GoReg(Reg{class: reg.class, num: reg.num, bits: QwordBits})
		}

		if !slices.Equal(got, c.params) {
			t.Errorf("%s: the parameters are in %q, want %q", c.want, got, c.params)
		}
	}

	if _, ok := KMovShape(NewMaskIntrinsic("__m512i", "VPABSB", "zmm, m512")); ok {
		t.Error("VPABSB is not a move of a mask")
	}
}

// TestRepairMasks checks the repair of the masks that gcc writes as {3}.
//
// Revisions:
//   - 2026-12-18 00:17: initial creation
func TestRepairMasks(t *testing.T) {
	t.Parallel()

	got := RepairMasks([]string{"kmovw k1,edi", "vmovss xmm0{3}{z},DWORD PTR [rsi]", "ret"})
	if want := "vmovss xmm0{k1}{z},DWORD PTR [rsi]"; got[1] != want {
		t.Errorf("got %q, want %q", got[1], want)
	}
}
