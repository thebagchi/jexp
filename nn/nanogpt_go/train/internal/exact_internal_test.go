package internal

import (
	"encoding/binary"
	"errors"
	"io"
	"math"
	"math/rand/v2"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/thebagchi/jexp/nn/nanogpt_go/data"
	"github.com/thebagchi/jexp/nn/nanogpt_go/gpt"
	"github.com/thebagchi/jexp/nn/nanogpt_go/internal/must"
	"github.com/thebagchi/jexp/nn/nanogpt_go/tokenizer"
)

// ExactTest is the setting of TestExactLoss: 2 full batches of 2 windows of 8 tokens, and 5
// tokens more for the last, shorter window.
//
// Revisions:
//   - 2026-12-18 17:32: initial creation
const (
	ExactBlock = 8
	ExactBatch = 2
	ExactVocab = 9
	ExactLen   = 2*ExactBatch*ExactBlock + 5 + 1
)

// TestExactLoss compares ExactLoss with one forward pass for each window, and checks the
// number of tokens and bytes, and the stop of ExactLoss, MeanLoss and Loop (CheckStop).
//
// Revisions:
//   - 2026-12-18 17:32: initial creation
//   - 2026-12-28 08:30: the errors of the model
//   - 2026-12-28 12:00: CheckStop
func TestExactLoss(t *testing.T) {
	t.Parallel()

	split := ExactSplit(t)
	defer func() {
		_ = split.Close()
	}()

	tr := new(Trainer)
	tr.s = Defaults()
	tr.s.blockSize, tr.s.batchSize = ExactBlock, ExactBatch
	tr.m = must.Get(gpt.New(gpt.NewConfig(ExactBlock, ExactVocab).WithLayers(1, 2, 4))).Of(t)
	must.Close(t, tr.m)
	tr.m.InitWeights(1)
	tr.ex, tr.ey = make([]int32, ExactBatch*ExactBlock), make([]int32, ExactBatch*ExactBlock)
	tr.tokenBytes = []int{0, 1, 2, 3, 1, 2, 3, 1, 2} // token 0 is a special token
	tr.out = io.Discard

	got := must.Get(tr.ExactLoss(t.Context(), split)).Of(t)

	var want Exact

	x, y := make([]int32, ExactBlock), make([]int32, ExactBlock)

	for start := 0; start < ExactLen-1; start += ExactBlock {
		n := min(ExactBlock, ExactLen-1-start)
		must.OK(t, split.Window(x[:n], y[:n], start))
		must.Get(tr.m.Forward(x[:n], y[:n], 1, n)).Of(t)

		for i, loss := range tr.m.Losses() {
			want.nats += float64(loss)
			want.tokens++

			if b := tr.tokenBytes[y[i]]; b > 0 {
				want.textNats += float64(loss)
				want.bytes += b
			}
		}
	}

	if got.tokens != ExactLen-1 || got.tokens != want.tokens || got.bytes != want.bytes {
		t.Errorf("tokens %d, bytes %d; want %d, %d", got.tokens, got.bytes, want.tokens,
			want.bytes)
	}

	if math.Abs(got.Mean()-want.Mean()) > 1e-5 ||
		math.Abs(got.BitsPerByte()-want.BitsPerByte()) > 1e-5 {
		t.Errorf("loss %v, bits per byte %v; want %v, %v", got.Mean(), got.BitsPerByte(),
			want.Mean(), want.BitsPerByte())
	}

	CheckStop(t, tr, split)
}

// TestMeanLossBytes compares the mean loss and the bits per byte of MeanLoss with the same
// random batches (the same seed), one forward pass for each batch.
//
// Revisions:
//   - 2026-12-30 09:00: initial creation
func TestMeanLossBytes(t *testing.T) {
	t.Parallel()

	split := ExactSplit(t)
	defer func() {
		_ = split.Close()
	}()

	tr := new(Trainer)
	tr.s = Defaults()
	tr.s.blockSize, tr.s.batchSize, tr.s.evalIters = ExactBlock, ExactBatch, 3
	tr.m = must.Get(gpt.New(gpt.NewConfig(ExactBlock, ExactVocab).WithLayers(1, 2, 4))).Of(t)
	must.Close(t, tr.m)
	tr.m.InitWeights(1)
	tr.ex, tr.ey = make([]int32, ExactBatch*ExactBlock), make([]int32, ExactBatch*ExactBlock)
	tr.tokenBytes = []int{0, 1, 2, 3, 1, 2, 3, 1, 2} // token 0 is a special token
	tr.rng = rand.New(rand.NewPCG(3, 4))
	tr.out = io.Discard

	var got Exact

	mean := must.Get(tr.MeanLoss(t.Context(), split, &got)).Of(t)

	var (
		want Exact
		sum  float64
		rng  = rand.New(rand.NewPCG(3, 4))
		x, y = make([]int32, ExactBatch*ExactBlock), make([]int32, ExactBatch*ExactBlock)
	)

	for range tr.s.evalIters {
		must.OK(t, split.Batch(rng, x, y, ExactBlock))
		sum += float64(must.Get(tr.m.Forward(x, y, ExactBatch, ExactBlock)).Of(t))

		for i, loss := range tr.m.Losses() {
			want.nats += float64(loss)
			want.tokens++

			if b := tr.tokenBytes[y[i]]; b > 0 {
				want.textNats += float64(loss)
				want.bytes += b
			}
		}
	}

	if want.bytes == 0 || got.tokens != want.tokens || got.bytes != want.bytes {
		t.Errorf("tokens %d, bytes %d; want %d, %d", got.tokens, got.bytes, want.tokens,
			want.bytes)
	}

	if math.Abs(mean-sum/3) > 1e-6 || math.Abs(got.BitsPerByte()-want.BitsPerByte()) > 1e-6 {
		t.Errorf("loss %v, bits per byte %v; want %v, %v", mean, got.BitsPerByte(), sum/3,
			want.BitsPerByte())
	}
}

// CheckStop checks that ExactLoss, MeanLoss and Loop give the cause of an ended context.
//
// Revisions:
//   - 2026-12-28 12:00: initial creation
//   - 2026-12-30 09:00: the Exact of MeanLoss
func CheckStop(t *testing.T, tr *Trainer, split *data.Tokens) {
	t.Helper()

	var (
		ctx      = must.Canceled(t)
		_, exact = tr.ExactLoss(ctx, split)
		_, mean  = tr.MeanLoss(ctx, split, new(Exact))
	)

	tr.splits = [NumSplits]*data.Tokens{split, split}
	tr.rng = rand.New(rand.NewPCG(1, 2))
	tr.x, tr.y = tr.ex, tr.ey

	for name, err := range map[string]error{
		"ExactLoss": exact, "MeanLoss": mean,
		"Loop": tr.Loop(ctx),
	} {
		if !errors.Is(err, must.ErrStop) {
			t.Errorf("%s: error %v, want must.ErrStop", name, err)
		}
	}
}

// ExactSplit writes a token file of ExactLen tokens and opens it.
//
// Revisions:
//   - 2026-12-18 17:32: initial creation
func ExactSplit(t *testing.T) *data.Tokens {
	t.Helper()

	path := filepath.Join(t.TempDir(), "val.bin")

	var raw []byte
	for i := range uint16(ExactLen) {
		raw = binary.LittleEndian.AppendUint16(raw, (i*7+i/3)%ExactVocab)
	}

	if err := os.WriteFile(path, raw, 0o600); err != nil {
		t.Fatal(err)
	}

	split, err := data.OpenTokens(path)
	if err != nil {
		t.Fatal(err)
	}

	return split
}

// BytesCase is one case of TestLoadTokenBytes: the data set, the tokens of the model, and the
// number of token sizes that LoadTokenBytes gives (0: none).
//
// Revisions:
//   - 2026-12-30 10:00: initial creation
type BytesCase struct {
	dataset string
	vocab   int
	want    int
}

// SaveBytesVocab saves a vocabulary of KindBytes with n tokens (256 bytes, then pairs of
// "a") at path.
//
// Revisions:
//   - 2026-12-30 10:00: initial creation
func SaveBytesVocab(t *testing.T, path string, n int) {
	t.Helper()

	tokens := make([][]byte, 0, n)
	for c := range 256 {
		tokens = append(tokens, []byte{byte(c)})
	}

	for len(tokens) < n {
		tokens = append(tokens, []byte(strings.Repeat("a", len(tokens)-254)))
	}

	must.OK(t, must.Get(tokenizer.NewVocab(tokenizer.KindBytes, tokens)).Of(t).Save(path))
}

// TestLoadTokenBytes checks the vocabulary files of LoadTokenBytes in a directory with
// vocab/gpt2.bin (256 tokens) and vocab/own.bin (300 tokens): the own file for any model;
// gpt2.bin for a data set without its own file and a model with the GPT-2 tokens (from 256
// to Gpt2VocabSize); none for a model with fewer or more tokens.
//
// Revisions:
//   - 2026-12-30 10:00: initial creation
//
//nolint:paralleltest // Chdir
func TestLoadTokenBytes(t *testing.T) {
	t.Chdir(t.TempDir())
	must.OK(t, os.Mkdir("vocab", 0o750))
	SaveBytesVocab(t, filepath.Join("vocab", "gpt2.bin"), 256)
	SaveBytesVocab(t, filepath.Join("vocab", "own.bin"), 300)

	for _, c := range []BytesCase{
		{dataset: "own", vocab: 300, want: 300},
		{dataset: "own", vocab: 65, want: 300},
		{dataset: "openwebtext", vocab: Gpt2VocabSize, want: 256},
		{dataset: "openwebtext", vocab: 256, want: 256},
		{dataset: "openwebtext", vocab: 65, want: 0},
		{dataset: "openwebtext", vocab: Gpt2VocabSize + 1, want: 0},
	} {
		tr := new(Trainer)
		tr.s = Defaults()
		tr.s.dataset = c.dataset
		tr.m = must.Get(gpt.New(gpt.NewConfig(4, c.vocab).WithLayers(1, 1, 4))).Of(t)
		must.Close(t, tr.m)
		tr.out = io.Discard

		must.OK(t, tr.LoadTokenBytes())

		if len(tr.tokenBytes) != c.want {
			t.Errorf("%s, %d tokens: %d token sizes, want %d", c.dataset, c.vocab,
				len(tr.tokenBytes), c.want)
		}
	}
}
