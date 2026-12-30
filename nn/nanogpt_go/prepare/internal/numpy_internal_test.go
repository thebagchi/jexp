package internal

import (
	"testing"
)

// NumpyCase is the start of default_rng([2357, index]) of numpy 2.5.4: generate_state(4,
// np.uint64) of the SeedSequence, the state of PCG64, and the first values of random().
//
// Revisions:
//   - 2026-12-30 14:41: initial creation
type NumpyCase struct {
	index  uint32
	words  [StateWords64]uint64
	hi, lo uint64
	random []float64
}

// NumpyCases are the values of numpy for the files 0, 1 and 79 of OpenWebText.
//
// Revisions:
//   - 2026-12-30 14:41: initial creation
func NumpyCases() []NumpyCase {
	return []NumpyCase{
		{
			0,
			[4]uint64{
				0x8b21db77792d950a, 0x9651a62fa47ddf8f, 0xe1d75b5147ca1aed,
				0x8ce7c169c08db64f,
			},
			0x463f1afc91d27df0, 0xea28973f39492905,
			[]float64{
				0.1926647608465457, 0.9381472150160931, 0.3731407305103228,
				0.25096191148771496,
			},
		},
		{
			1,
			[4]uint64{
				0x26fd75e8f19327ae, 0x2dd106c0be513c6, 0x25b8f44d8135be48,
				0xeaa9e7585201e322,
			},
			0x29a8b39bb54fe491, 0x629f10bc65111d3c,
			[]float64{
				0.09979419412339274, 0.477991188480716, 0.07568973882133412,
				0.3861419988154533,
			},
		},
		{
			79,
			[4]uint64{
				0x204c77f3bafc2a0e, 0xf78dd56cba5127a6, 0xed26fd596a1e149c,
				0xc6943c55db21b3b6,
			},
			0x78ebc410a0e8007d, 0x9b456d1b9fee398c,
			[]float64{
				0.2389845099192348, 0.6855094969873778, 0.6056647950026269,
				0.7899222319773491,
			},
		},
	}
}

// TestNumpy checks SeedState, the state of NewPCG64 and Random against numpy.
//
// Revisions:
//   - 2026-12-30 14:41: initial creation
func TestNumpy(t *testing.T) {
	t.Parallel()

	for _, c := range NumpyCases() {
		seed := []uint32{OWTSeed, c.index}
		if got := SeedState(seed); got != c.words {
			t.Errorf("file %d: generate_state %x, want %x", c.index, got, c.words)
		}

		g := NewPCG64(seed)
		if g.hi != c.hi || g.lo != c.lo {
			t.Errorf("file %d: state %x %x, want %x %x", c.index, g.hi, g.lo, c.hi,
				c.lo)
		}

		for i, want := range c.random {
			if got := g.Random(); got != want {
				t.Errorf("file %d: random %d = %v, want %v", c.index, i, got, want)
			}
		}
	}
}

// BenchmarkPCG64 measures Random.
//
// Revisions:
//   - 2026-12-30 14:41: initial creation
func BenchmarkPCG64(b *testing.B) {
	var (
		g   = NewPCG64([]uint32{OWTSeed, 0})
		sum float64
	)

	for b.Loop() {
		sum += g.Random()
	}

	if sum < 0 {
		b.Fatal(sum)
	}
}
