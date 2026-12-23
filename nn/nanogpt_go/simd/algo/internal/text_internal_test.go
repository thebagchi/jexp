package internal

import (
	"math"
	"math/rand/v2"
	"slices"
	"testing"
)

// TestClassify compares each kernel set with the pure-Go set: each byte value at each
// position of a block, and random text.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
//   - 2026-12-19 10:31: quantized matrices, Q1_0, SWAR decoders, var blocks
func TestClassify(t *testing.T) {
	t.Parallel()

	const values, blocks = 256, 1024

	raw := make([]byte, 0, (values+blocks)*TextBlock)
	for b := range values {
		for i := range TextBlock {
			raw = append(raw, byte((b+i)%values))
		}
	}

	random := make([]byte, blocks*TextBlock)
	_, _ = rand.NewChaCha8([32]byte{}).Read(random)
	raw = append(raw, random...)

	var (
		text = string(raw)
		want = make([]ByteMasks, values+blocks)
	)
	ClassifyGo(want, text)

	for _, k := range AllKernels() {
		got := make([]ByteMasks, len(want)+1)
		k.Classify(got[:len(want)], text)

		if !slices.Equal(got[:len(want)], want) {
			t.Errorf("%s: the masks are different from the go set", k.name)
		}

		if got[len(want)] != (ByteMasks{}) {
			t.Errorf("%s: writes after the last mask", k.name)
		}
	}
}

// TestMinIndex compares each kernel set with the pure-Go set, with equal values and with
// the limits of int32.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func TestMinIndex(t *testing.T) {
	t.Parallel()

	rng := rand.New(rand.NewPCG(7, 8))

	for _, k := range AllKernels() {
		for n := 1; n < 100; n++ {
			x := make([]int32, n)
			for i := range x {
				x[i] = rng.Int32N(100) - 50
			}

			if rng.IntN(2) == 0 {
				x[rng.IntN(n)] = math.MaxInt32
				x[rng.IntN(n)] = math.MinInt32
			}

			if got, want := k.MinIndex(x), MinIndexGo(x); got != want {
				t.Errorf("%s n=%d: got %d, want %d", k.name, n, got, want)
			}

			for i := range x {
				x[i] = math.MaxInt32
			}

			if got := k.MinIndex(x); got != 0 {
				t.Errorf("%s n=%d, all equal: got %d, want 0", k.name, n, got)
			}
		}
	}
}
