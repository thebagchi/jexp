package internal

import (
	"math"
	"math/rand/v2"
	"slices"
	"testing"

	"github.com/thebagchi/jexp/nn/nanogpt_go/internal/must"
)

// EvalTol is the largest relative difference between the losses of train mode and eval
// mode: only the order of the float32 sums can differ.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
const (
	EvalTol = 1e-6
)

// TestEvalMode compares the loss and the last-position logits of eval mode with train
// mode. B=5, T=3 makes the eval loss go in parts (the logits buffer has 5 rows of 15).
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func TestEvalMode(t *testing.T) {
	t.Parallel()

	const batch, seqLen = 5, 3

	m := must.Get(New(SmallConfig())).Of(t)
	must.Close(t, m)
	m.InitWeights(3)

	rng := rand.New(rand.NewPCG(1, 2))
	x, y := make([]int32, batch*seqLen), make([]int32, batch*seqLen)

	for i := range x {
		x[i], y[i] = rng.Int32N(11), rng.Int32N(11)
	}

	want := must.Get(m.Forward(x, y, batch, seqLen)).Of(t)
	must.Get(m.Forward(x, nil, batch, seqLen)).Of(t)
	wantLast := slices.Clone(m.Logits()[:batch*11])

	m.Eval()

	got := must.Get(m.Forward(x, y, batch, seqLen)).Of(t)
	if math.Abs(float64(got-want)) > EvalTol*math.Abs(float64(want)) {
		t.Errorf("eval loss %v, train loss %v", got, want)
	}

	must.Get(m.Forward(x, nil, batch, seqLen)).Of(t)

	for i, v := range m.Logits()[:batch*11] {
		if math.Abs(float64(v-wantLast[i])) > EvalTol*(1+math.Abs(float64(wantLast[i]))) {
			t.Fatalf("last logits [%d]: eval %v, train %v", i, v, wantLast[i])
		}
	}

	m.Train()

	if again := must.Get(m.Forward(x, y, batch, seqLen)).Of(t); again != want {
		t.Errorf("train loss after Train(): %v, before Eval(): %v", again, want)
	}
}
