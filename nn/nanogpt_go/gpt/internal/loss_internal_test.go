package internal

import (
	"math"
	"math/rand/v2"
	"slices"
	"testing"

	"github.com/thebagchi/jexp/nn/nanogpt_go/simd/algo"
)

// LossTol is the largest difference of TestCrossEntropy from the float64 reference: for a
// loss, and for a probability.
//
// Revisions:
//   - 2026-12-24 07:15: initial creation
const (
	LossTol = 1e-5
	ProbTol = 1e-6
)

// TestCrossEntropy compares CrossEntropyForward (the losses and the probabilities) and
// CrossEntropyLoss of each kernel set with a float64 reference, for widths with and without
// a tail of the SIMD lanes. CrossEntropyLoss must give the same losses as
// CrossEntropyForward, bit for bit.
//
// Revisions:
//   - 2026-12-24 07:15: initial creation
func TestCrossEntropy(t *testing.T) {
	t.Parallel()

	rng := rand.New(rand.NewPCG(15, 16))

	for _, k := range algo.AllKernels() {
		for _, c := range []int32{1, 7, 64, 1003} {
			pool := NewPool(2, k)
			t.Cleanup(pool.team.Stop)

			var (
				r       = Rows{pool: pool, n: 3, c: int(c)}
				logits  = make([]float32, r.n*r.c)
				targets = []int32{0, c / 2, c - 1}
			)

			for i := range logits {
				logits[i] = rng.Float32()*20 - 10
			}

			CheckCrossEntropy(t, r, logits, targets)
		}
	}
}

// CheckCrossEntropy checks the losses and the probabilities of r for logits and targets
// (TestCrossEntropy).
//
// Revisions:
//   - 2026-12-24 07:15: initial creation
func CheckCrossEntropy(t *testing.T, r Rows, logits []float32, targets []int32) {
	t.Helper()

	var (
		probs  = make([]float32, len(logits))
		losses = make([]float32, r.n)
		evals  = make([]float32, r.n)
	)

	r.CrossEntropyForward(probs, losses, logits, targets)

	name := r.pool.kern.Name()

	for i := range r.n {
		want, p := SoftmaxRef(RowOf(logits, i, r.c), int(targets[i]))

		if math.Abs(float64(losses[i])-want) > LossTol {
			t.Fatalf("%s c %d row %d: loss %v, want %v", name, r.c, i, losses[i], want)
		}

		for j, v := range RowOf(probs, i, r.c) {
			if math.Abs(float64(v)-p[j]) > ProbTol {
				t.Fatalf("%s c %d row %d: p[%d] %v, want %v", name, r.c, i, j, v,
					p[j])
			}
		}
	}

	r.CrossEntropyLoss(evals, slices.Clone(logits), targets)

	if !slices.Equal(evals, losses) {
		t.Fatalf("%s c %d: CrossEntropyLoss %v, CrossEntropyForward %v", name, r.c, evals,
			losses)
	}
}

// SoftmaxRef gives the loss of a row for the target and its probabilities, in float64.
//
// Revisions:
//   - 2026-12-24 07:15: initial creation
func SoftmaxRef(l []float32, target int) (float64, []float64) {
	var (
		maxv = float64(slices.Max(l))
		p    = make([]float64, len(l))
		sum  float64
	)

	for j, v := range l {
		p[j] = math.Exp(float64(v) - maxv)
		sum += p[j]
	}

	for j := range p {
		p[j] /= sum
	}

	return math.Log(sum) - (float64(l[target]) - maxv), p
}
