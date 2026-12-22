package internal

import (
	"math"
	"math/rand/v2"
	"slices"
	"testing"
)

// SortKeepTopK is KeepTopK with a sort of a copy of the scores (the code before
// KthLargest).
func SortKeepTopK(scores []float64, k int) {
	if k <= 0 || k >= len(scores) {
		return
	}

	var (
		sorted = slices.Sorted(slices.Values(scores))
		limit  = sorted[len(sorted)-k]
	)

	for i, v := range scores {
		if v < limit {
			scores[i] = math.Inf(-1)
		}
	}
}

// TopKInputs gives scores of n values: random with many equal values, in increasing
// order, and in decreasing order (the most changes of the heap).
func TopKInputs(rng *rand.Rand, n int) [][]float64 {
	var (
		random = make([]float64, n)
		up     = make([]float64, n)
		down   = make([]float64, n)
	)

	for i := range random {
		random[i] = float64(rng.IntN(n/3+1)) - rng.Float64()*float64(i%2)
		up[i] = float64(i)
		down[i] = float64(n - i)
	}

	return [][]float64{random, up, down}
}

// TestMaxScore compares MaxScore with slices.Max for each length from 1 to 9 and the
// inputs of TopKInputs.
func TestMaxScore(t *testing.T) {
	t.Parallel()

	rng := rand.New(rand.NewPCG(3, 4))

	for n := 1; n <= 9; n++ {
		for _, x := range TopKInputs(rng, n) {
			x[rng.IntN(n)] = math.Inf(-1)

			if got, want := MaxScore(x), slices.Max(x); got != want {
				t.Errorf("%v: %v, want %v", x, got, want)
			}
		}
	}
}

// TestKeepTopK compares KeepTopK with SortKeepTopK for each k from 0 to n+1.
func TestKeepTopK(t *testing.T) {
	t.Parallel()

	rng := rand.New(rand.NewPCG(1, 2))

	for _, n := range []int{1, 2, 7, 100, 1000} {
		for j, x := range TopKInputs(rng, n) {
			heap := make([]float64, n)

			for k := 0; k <= n+1; k += max(1, n/37) {
				var (
					got  = slices.Clone(x)
					want = slices.Clone(x)
				)

				KeepTopK(got, heap, k)
				SortKeepTopK(want, k)

				if !slices.Equal(got, want) {
					t.Fatalf("n %d, input %d, k %d: other kept scores", n, j,
						k)
				}
			}
		}
	}
}
