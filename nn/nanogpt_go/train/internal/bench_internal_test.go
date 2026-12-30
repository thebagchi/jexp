package internal

import (
	"encoding/binary"
	"io"
	"math/rand/v2"
	"os"
	"path/filepath"
	"testing"

	"github.com/thebagchi/jexp/nn/nanogpt_go/data"
	"github.com/thebagchi/jexp/nn/nanogpt_go/gpt"
	"github.com/thebagchi/jexp/nn/nanogpt_go/internal/must"
)

// BenchBlock, BenchBatch, BenchVocab, BenchLayers, BenchHeads and BenchEmbd are the shape of
// the OpenWebText model of the README (batch 12 x 64). BenchTokens is the number of tokens
// of each split; BenchEvalIters the eval_iters of BenchmarkMeanLoss.
//
// Revisions:
//   - 2026-12-19 21:41: initial creation
const (
	BenchBlock     = 64
	BenchBatch     = 12
	BenchVocab     = 1000
	BenchLayers    = 4
	BenchHeads     = 4
	BenchEmbd      = 128
	BenchTokens    = 16*BenchBatch*BenchBlock + 5
	BenchEvalIters = 4
	BenchLR        = 6e-4
)

// IDBytes is the size of a token id in a token file.
//
// Revisions:
//   - 2026-12-19 21:41: initial creation
const (
	IDBytes = 2
)

// BenchSplit writes a token file of BenchTokens random tokens below BenchVocab and opens it.
//
// Revisions:
//   - 2026-12-19 21:41: initial creation
func BenchSplit(b *testing.B) *data.Tokens {
	b.Helper()

	var (
		rng = rand.New(rand.NewPCG(1, 2))
		raw []byte
	)

	for range BenchTokens {
		id := uint16(rng.IntN(BenchVocab)) //nolint:gosec // less than BenchVocab
		raw = binary.LittleEndian.AppendUint16(raw, id)
	}

	path := filepath.Join(b.TempDir(), "train.bin")
	if err := os.WriteFile(path, raw, 0o600); err != nil {
		b.Fatal(err)
	}

	split, err := data.OpenTokens(path)
	if err != nil {
		b.Fatal(err)
	}

	b.Cleanup(func() {
		_ = split.Close()
	})

	return split
}

// BenchTrainer gives a trainer of the OpenWebText model with the default settings of
// train.py (gradient clip 1.0, no gradient accumulation), with BenchSplit as both splits.
// Each token has 1 byte, for the exact evaluation.
//
// Revisions:
//   - 2026-12-19 21:41: initial creation
func BenchTrainer(b *testing.B) *Trainer {
	b.Helper()

	var (
		t     = new(Trainer)
		split = BenchSplit(b)
		n     = BenchBatch * BenchBlock
	)

	t.s = Defaults()
	t.s.blockSize, t.s.batchSize, t.s.evalIters = BenchBlock, BenchBatch, BenchEvalIters
	t.s.gradientAccumulationSteps = 1
	t.m = must.Get(gpt.New(gpt.NewConfig(BenchBlock, BenchVocab).
		WithLayers(BenchLayers, BenchHeads, BenchEmbd))).Of(b)
	must.Close(b, t.m)
	t.m.InitWeights(1)
	t.splits = [NumSplits]*data.Tokens{split, split}
	t.rng = rand.New(rand.NewPCG(1, 2))
	t.x, t.y = make([]int32, n), make([]int32, n)
	t.ex, t.ey = make([]int32, n), make([]int32, n)
	t.tokenBytes = make([]int, BenchVocab)
	t.out = io.Discard

	for i := range t.tokenBytes {
		t.tokenBytes[i] = 1
	}

	must.OK(b, t.splits[SplitTrain].Batch(t.rng, t.x, t.y, BenchBlock))

	return t
}

// ReportTokens reports the tokens of each operation as tokens/s.
//
// Revisions:
//   - 2026-12-19 21:41: initial creation
func ReportTokens(b *testing.B, tokens int) {
	b.Helper()
	b.ReportMetric(float64(tokens)*float64(b.N)/b.Elapsed().Seconds(), "tokens/s")
}

// BenchmarkStep measures Trainer.Step: one training iteration (forward, backward, the next
// batch, the gradient clip and AdamW). The bytes are the bytes of the token ids of a batch.
//
// Revisions:
//   - 2026-12-19 21:41: initial creation
//   - 2026-12-28 08:30: the errors of the model
func BenchmarkStep(b *testing.B) {
	t := BenchTrainer(b)

	b.SetBytes(int64(len(t.x) * IDBytes))

	for b.Loop() {
		must.Get(t.Step(BenchLR)).Of(b)
	}

	ReportTokens(b, len(t.x))
}

// BenchmarkMeanLoss measures Trainer.MeanLoss: eval_iters random batches, with the sums of
// the bits per byte (each token of BenchTrainer has 1 byte).
//
// Revisions:
//   - 2026-12-19 21:41: initial creation
//   - 2026-12-28 08:30: the errors of the model
//   - 2026-12-30 09:00: the sums of the bits per byte
func BenchmarkMeanLoss(b *testing.B) {
	var (
		t = BenchTrainer(b)
		e Exact
	)

	t.m.Eval()

	b.SetBytes(int64(BenchEvalIters * len(t.ex) * IDBytes))

	for b.Loop() {
		must.Get(t.MeanLoss(b.Context(), t.splits[SplitVal], &e)).Of(b)
	}

	ReportTokens(b, BenchEvalIters*len(t.ex))
}

// BenchmarkExactLoss measures Trainer.ExactLoss: each token of a split one time, with a
// shorter window at the end.
//
// Revisions:
//   - 2026-12-19 21:41: initial creation
//   - 2026-12-28 08:30: the errors of the model
func BenchmarkExactLoss(b *testing.B) {
	t := BenchTrainer(b)
	t.m.Eval()

	split := t.splits[SplitVal]

	b.SetBytes(int64(split.Len() * IDBytes))

	for b.Loop() {
		must.Get(t.ExactLoss(b.Context(), split)).Of(b)
	}

	ReportTokens(b, split.Len()-1)
}
