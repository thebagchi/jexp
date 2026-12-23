package internal

import (
	"math"
	"math/rand/v2"
	"slices"
	"testing"
)

// SortKeepTopK is KeepTopK with a sort of a copy of the scores (the code before
// KthLargest).
//
// Revisions:
//   - 2026-12-22 23:41: initial creation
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

// RefDrawToken is the token selection before SampleToken: the softmax of all scores (-Inf
// after SortKeepTopK gets the probability 0) and one draw at random in the order of the
// tokens.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
//   - 2026-12-19 10:31: quantized matrices, Q1_0, SWAR decoders, var blocks
//   - 2026-12-22 23:41: faster selection of the next token
//   - 2026-12-23 18:51: select the next token on the float32 logits
func RefDrawToken(scores []float64, rng *rand.Rand) int32 {
	var (
		top = slices.Max(scores)
		low = math.Inf(-1)
		sum float64
	)

	for i, v := range scores {
		if v == low {
			scores[i] = 0

			continue
		}

		scores[i] = math.Exp(v - top)
		sum += scores[i]
	}

	var (
		target = rng.Float64() * sum
		last   = int32(0)
	)

	for i, p := range scores {
		if p == 0 {
			continue
		}

		last = int32(i)

		target -= p
		if target < 0 {
			return last
		}
	}

	return last
}

// TopKInputs gives logits of n values: random with many equal values, in increasing
// order, and in decreasing order (the most changes of the heap).
//
// Revisions:
//   - 2026-12-22 23:41: initial creation
//   - 2026-12-23 18:51: select the next token on the float32 logits
func TopKInputs(rng *rand.Rand, n int) [][]float32 {
	var (
		random = make([]float32, n)
		up     = make([]float32, n)
		down   = make([]float32, n)
	)

	for i := range random {
		random[i] = float32(rng.IntN(n/3+1)) - rng.Float32()*float32(i%2)
		up[i] = float32(i)
		down[i] = float32(n - i)
	}

	return [][]float32{random, up, down}
}

// TestKthLargest compares KthLargest with a sorted copy for each k from 1 to n.
//
// Revisions:
//   - 2026-12-22 23:41: initial creation
//   - 2026-12-23 18:51: select the next token on the float32 logits
func TestKthLargest(t *testing.T) {
	t.Parallel()

	rng := rand.New(rand.NewPCG(1, 2))

	for _, n := range []int{1, 2, 7, 100, 1000} {
		for j, x := range TopKInputs(rng, n) {
			var (
				heap   = make([]float32, n)
				sorted = slices.Sorted(slices.Values(x))
			)

			for k := 1; k <= n; k += max(1, n/37) {
				got, want := KthLargest(x, heap, k), sorted[n-k]
				if got != want {
					t.Fatalf("n %d, input %d, k %d: %v, want %v", n, j, k, got,
						want)
				}
			}
		}
	}
}

// TestSampleToken compares SampleToken with the code before it (the scores, SortKeepTopK
// and RefDrawToken) for each k from 0 to n+1 and 3 temperatures: with the same random
// numbers both give the same tokens.
//
// Revisions:
//   - 2026-12-23 18:51: initial creation
func TestSampleToken(t *testing.T) {
	t.Parallel()

	rng := rand.New(rand.NewPCG(5, 6))

	for _, n := range []int{1, 2, 7, 100, 1000} {
		for j, logits := range TopKInputs(rng, n) {
			logits[rng.IntN(n)] = float32(math.Inf(-1))

			for k := 0; k <= n+1; k += max(1, n/37) {
				for _, temp := range []float64{0.8, 1, 1.7} {
					CheckSampleToken(t, logits, k, temp)
				}
			}

			if t.Failed() {
				t.Fatalf("n %d, input %d", n, j)
			}
		}
	}
}

// CheckSampleToken checks 5 tokens of SampleToken against the code before it, for top k
// and the temperature temp.
//
// Revisions:
//   - 2026-12-23 18:51: initial creation
func CheckSampleToken(t *testing.T, logits []float32, k int, temp float64) {
	t.Helper()

	var (
		opt = NewGenerateOptions(rand.New(rand.NewPCG(7, 8))).WithTopK(k).
			WithTemperature(temp)
		ref     = rand.New(rand.NewPCG(7, 8))
		sampler = NewSampler(k, len(logits))
		scores  = make([]float64, len(logits))
	)

	for range 5 {
		for i, v := range logits {
			scores[i] = float64(v) / temp
		}

		SortKeepTopK(scores, k)

		got, want := sampler.SampleToken(logits, opt), RefDrawToken(scores, ref)
		if got != want {
			t.Errorf("k %d, temperature %g: token %d, want %d", k, temp, got, want)
		}
	}
}
