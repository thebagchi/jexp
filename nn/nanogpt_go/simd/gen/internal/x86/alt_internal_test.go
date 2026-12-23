package x86

import (
	"slices"
	"strings"
	"testing"
)

// FMAOf gives an intrinsic like _mm256_fmadd_ps: three __m256 parameters a, b and c.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func FMAOf(name string) *Intrinsic {
	vec := func(n string) Param {
		return Param{
			name: n, ctype: "__m256", etype: "FP32", immType: "", immWidth: 0,
			memWidth: 0, hint: false,
		}
	}

	return &Intrinsic{
		name: name, tech: "AVX_ALL", cpuids: []string{"FMA"}, ret: vec("dst"),
		params: []Param{vec("a"), vec("b"), vec("c")}, desc: "", op: "", instrs: nil,
		category: "", sequence: false, vexEq: false,
	}
}

// TestAltUnits checks the other C functions of an FMA: the untied one has the pad first,
// so that a, b and c are in X1..X3; the one with c first has c in X0.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func TestAltUnits(t *testing.T) {
	t.Parallel()

	base := NewUnit(FMAOf("_mm256_fmadd_ps"), VariantBase, "F0")

	alts := AltUnits([]*Unit{base})
	if len(alts) != 2 || alts[0].kind != AltUntied || alts[1].kind != AltAcc {
		t.Fatalf("alts: %+v", alts)
	}

	untied, acc := alts[0].unit, alts[1].unit

	want := "__m128 pad, __m256 p0, __m256 p1, __m256 p2"
	if got := strings.Join(untied.CParams(), ", "); got != want {
		t.Errorf("untied params: %s", got)
	}

	if got := strings.Join(acc.CParams(), ", "); got != "__m256 p2, __m256 p0, __m256 p1" {
		t.Errorf("acc params: %s", got)
	}

	if got := strings.Join(acc.CArgs(), ", "); got != "p0, p1, p2" {
		t.Errorf("acc args: %s", got)
	}

	for _, c := range []struct {
		unit *Unit
		want []int
	}{
		{unit: base, want: []int{0, 1, 2}},
		{unit: untied, want: []int{1, 2, 3}},
		{unit: acc, want: []int{1, 2, 0}},
	} {
		regs := ArgRegs(c.unit)

		got := []int{regs[0].num, regs[1].num, regs[2].num}
		if !slices.Equal(got, c.want) {
			t.Errorf("%s: registers of a, b, c: %v, want %v", c.unit.fn, got, c.want)
		}
	}

	add := NewUnit(FMAOf("_mm256_add_ps"), VariantBase, "F1")
	if alts := AltUnits([]*Unit{add}); len(alts) != 1 {
		t.Errorf("add: %d other functions, want 1 (no FMA)", len(alts))
	}
}
