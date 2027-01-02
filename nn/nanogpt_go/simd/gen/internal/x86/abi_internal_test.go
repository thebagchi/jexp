package x86

import (
	"testing"
)

// TestCommuteSources checks that CommuteSources puts the later parameter (b, in zmm1) into
// the last Intel source of the commutative instructions only. The register zmm0 holds a.
//
// Revisions:
//   - 2027-01-02 12:20: initial creation
func TestCommuteSources(t *testing.T) {
	t.Parallel()

	for _, c := range []struct {
		text, want string
	}{
		{"vpmaxsd zmm2,zmm1,zmm0", "vpmaxsd zmm2, zmm0, zmm1"},
		{"vpminud zmm2{k1}{z},zmm1,zmm0", "vpminud zmm2{k1}{z}, zmm0, zmm1"},
		{"vpaddsb zmm2,zmm1,zmm0", "vpaddsb zmm2, zmm0, zmm1"},
		{"vpxord zmm2,zmm1,zmm0", "vpxord zmm2, zmm0, zmm1"},
		{"vpmaxsd zmm2,zmm0,zmm1", "vpmaxsd zmm2, zmm0, zmm1"},
		{"vpcmpgtd xmm2,xmm1,xmm0", "vpcmpgtd xmm2, xmm1, xmm0"},
		{"vmaxps zmm2,zmm1,zmm0", "vmaxps zmm2, zmm1, zmm0"},
		{"vpandnd zmm2,zmm1,zmm0", "vpandnd zmm2, zmm1, zmm0"},
		{"vpmaxsd zmm2,zmm1,zmm3", "vpmaxsd zmm2, zmm1, zmm3"},
	} {
		ins, ok := ParseIns(c.text)
		if !ok {
			t.Fatalf("%s: no instruction", c.text)
		}

		sh := Shape{
			core: []Ins{ins}, code: nil, result: Reg{class: 0, num: 0, bits: 0},
			holders: map[Reg]int{
				{class: ClassVec, num: 0, bits: 0}: 0,
				{class: ClassVec, num: 1, bits: 0}: 1,
			},
			void: false, literal: false, zig: false, why: "",
		}

		CommuteSources(&sh)

		if got := RenderIntel(sh.core[0], nil); got != c.want {
			t.Errorf("%s: got %s, want %s", c.text, got, c.want)
		}

		if got := sh.core[0].text; got != c.want && got != c.text {
			t.Errorf("%s: the text %s, want %s", c.text, got, c.want)
		}
	}
}
