package internal

import (
	"math"
	"testing"
)

// TestLearningRate compares the schedule with values of get_lr in train.py (warmup 100,
// lr_decay_iters 5000, learning_rate 1e-3, min_lr 1e-4).
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func TestLearningRate(t *testing.T) {
	t.Parallel()

	s := Defaults()
	s.warmupIters, s.lRDecayIters, s.learningRate, s.minLR = 100, 5000, 1e-3, 1e-4
	tr := new(Trainer)
	tr.s = s

	cases := map[int]float64{
		0:    1e-3 * 1 / 101,
		99:   1e-3 * 100 / 101,
		100:  1e-3,
		2550: 1e-4 + 0.5*(1e-3-1e-4),
		5000: 1e-4,
		6000: 1e-4,
	}

	for it, want := range cases {
		if got := tr.LearningRate(it); math.Abs(got-want) > 1e-15 {
			t.Errorf("iteration %d: got %v, want %v", it, got, want)
		}
	}
}

// TestCommas compares with the {:,} format of Python.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func TestCommas(t *testing.T) {
	t.Parallel()

	cases := map[int]string{
		0: "0", 999: "999", 1000: "1,000", 491520: "491,520",
		-1234567: "-1,234,567",
	}

	for n, want := range cases {
		if got := Commas(n); got != want {
			t.Errorf("%d: got %q, want %q", n, got, want)
		}
	}
}
