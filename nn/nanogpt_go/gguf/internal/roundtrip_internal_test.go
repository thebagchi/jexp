package internal

import (
	"bytes"
	"fmt"
	"math"
	"math/rand/v2"
	"path/filepath"
	"slices"
	"strings"
	"testing"

	"github.com/thebagchi/jexp/nn/nanogpt_go/gpt"
	"github.com/thebagchi/jexp/nn/nanogpt_go/internal/must"
	"github.com/thebagchi/jexp/nn/nanogpt_go/tokenizer"
)

// The sizes of the round-trip test: the positions of a row, the rows of a batch, the
// training steps, the new tokens of Generate and the size of the learned vocabularies.
//
// Revisions:
//   - 2026-12-31 23:05: initial creation
const (
	RoundSeq    = 16
	RoundBatch  = 4
	RoundSteps  = 30
	RoundTokens = 24
	RoundVocab  = 300
)

// RoundCase is a vocabulary of the round-trip test and its name.
//
// Revisions:
//   - 2026-12-31 23:05: initial creation
type RoundCase struct {
	name  string
	vocab *tokenizer.Vocab
}

// RoundText is the training text of the round-trip test.
//
// No benchmark: a test helper.
//
// Revisions:
//   - 2026-12-31 23:05: initial creation
func RoundText() string {
	return strings.Repeat("the cat sat on the mat. The rat ate the hat! 12 345\n\n", 20)
}

// RoundCases gives the vocabularies of the round-trip test: byte-level BPE (GPT-2 form in
// the file), GPT-4 BPE with the nanochat special tokens, and two kinds that the file keeps
// in the key nanogpt_go.vocab (char and unigram) with the nanogpt_go special tokens.
//
// No benchmark: a test helper.
//
// Revisions:
//   - 2026-12-31 23:05: initial creation
func RoundCases(t *testing.T) []RoundCase {
	t.Helper()

	var (
		text  = RoundText()
		cases = make([]RoundCase, 0, 4)
	)

	cases = append(cases, RoundCase{name: "bytebpe", vocab: SmallVocab(t)})

	for _, c := range []struct {
		name   string
		kind   tokenizer.Kind
		family tokenizer.Family
	}{
		{name: "gpt4bpe", kind: tokenizer.KindGPT4, family: tokenizer.FamilyNanochat},
		{name: "char", kind: tokenizer.KindChars, family: tokenizer.FamilyNanogptGo},
		{name: "unigram", kind: tokenizer.KindUnigram, family: tokenizer.FamilyNanogptGo},
	} {
		opt := tokenizer.NewOptions(c.kind, RoundVocab).WithSpecials(c.family)

		vocab, err := tokenizer.TrainWith(text, opt)
		if err != nil {
			t.Fatalf("%s: %v", c.name, err)
		}

		cases = append(cases, RoundCase{name: c.name, vocab: vocab})
	}

	return cases
}

// RoundRows gives the inputs and the targets of RoundBatch rows at random places of ids.
//
// No benchmark: a test helper.
//
// Revisions:
//   - 2026-12-31 23:05: initial creation
func RoundRows(rng *rand.Rand, ids []int32) ([]int32, []int32) {
	var (
		inputs  = make([]int32, 0, RoundBatch*RoundSeq)
		targets = make([]int32, 0, RoundBatch*RoundSeq)
	)

	for range RoundBatch {
		at := rng.IntN(len(ids) - RoundSeq)
		inputs = append(inputs, ids[at:at+RoundSeq]...)
		targets = append(targets, ids[at+1:at+1+RoundSeq]...)
	}

	return inputs, targets
}

// RoundModel trains a small model with biases on the tokens of RoundText for RoundSteps
// AdamW steps, so that the parameters are not the values of InitWeights.
//
// No benchmark: a test helper.
//
// Revisions:
//   - 2026-12-31 23:05: initial creation
func RoundModel(t *testing.T, vocab *tokenizer.Vocab, ids []int32) *gpt.GPT {
	t.Helper()

	var (
		cfg = gpt.NewConfig(RoundSeq, vocab.Size()+3).
			WithLayers(2, 2, Q1Len).
			WithBias(true)
		m   = must.Get(gpt.New(cfg)).Of(t)
		rng = rand.New(rand.NewPCG(3, 4))
		opt = gpt.NewAdamW(1e-2)
	)

	must.Close(t, m)
	m.InitWeights(5)
	m.Train()

	for range RoundSteps {
		inputs, targets := RoundRows(rng, ids)

		if err := m.ZeroGrad(); err != nil {
			t.Fatal(err)
		}

		if _, err := m.Forward(inputs, targets, RoundBatch, RoundSeq); err != nil {
			t.Fatal(err)
		}

		if err := m.Backward(1 / float32(RoundBatch*RoundSeq)); err != nil {
			t.Fatal(err)
		}

		if err := m.Update(opt); err != nil {
			t.Fatal(err)
		}
	}

	m.Eval()

	return m
}

// RoundResult is what the round-trip test compares: the loss of a batch, the logits of the
// last position of a prompt, and the tokens of Generate with a fixed seed.
//
// Revisions:
//   - 2026-12-31 23:05: initial creation
type RoundResult struct {
	loss   float32
	logits []float32
	tokens []int32
}

// RoundRun gives the RoundResult of a model in eval mode with the batch of s.
//
// No benchmark: a test helper.
//
// Revisions:
//   - 2026-12-31 23:05: initial creation
func RoundRun(t *testing.T, m *gpt.GPT, s RoundSetup) RoundResult {
	t.Helper()

	loss, err := m.Forward(s.inputs, s.targets, RoundBatch, RoundSeq)
	if err != nil {
		t.Fatal(err)
	}

	prompt := s.inputs[:RoundSeq/2]
	if _, err := m.Forward(prompt, nil, 1, len(prompt)); err != nil {
		t.Fatal(err)
	}

	logits := slices.Clone(m.Logits()[:m.Config().VocabSize()])

	opt := gpt.NewGenerateOptions(rand.New(rand.NewPCG(1, 2))).WithMaxNewTokens(RoundTokens)

	tokens, err := m.Generate(prompt, opt)
	if err != nil {
		t.Fatal(err)
	}

	return RoundResult{loss: loss, logits: logits, tokens: tokens}
}

// RoundTolerances gives the largest change of the loss (in nats) for each type of matrix.
// The largest changes for the four vocabularies, all kernel sets, with and without the integer
// dot products (PC avx2/sse/go, SDE avx512, Jetson neon/go): f16 4.3e-5, q8_0 7.0e-4, q4_0
// 3.0e-3, q1_0 0.175.
//
// No benchmark: a test helper.
//
// Revisions:
//   - 2026-12-31 23:05: initial creation
func RoundTolerances() map[Type]float64 {
	return map[Type]float64{
		TypeF32:  0,
		TypeF16:  1e-3,
		TypeQ8_0: 2e-3,
		TypeQ4_0: 2e-2,
		TypeQ1_0: 0.5,
	}
}

// TestRoundTrip trains a small model for each vocabulary of RoundCases (to a loss at least 1
// nat below the loss of the uniform distribution), writes it with Export for each type of
// ExportTypes, and reads it with Load (CheckType).
//
// Revisions:
//   - 2026-12-31 23:05: initial creation
func TestRoundTrip(t *testing.T) {
	t.Parallel()

	for _, c := range RoundCases(t) {
		var (
			ids             = must.Get(c.vocab.Encode(RoundText())).Of(t)
			m               = RoundModel(t, c.vocab, ids)
			inputs, targets = RoundRows(rand.New(rand.NewPCG(7, 8)), ids)
			s               = RoundSetup{
				RoundCase: c,
				model:     m,
				inputs:    inputs,
				targets:   targets,
			}
			loss    = RoundRun(t, m, s).loss
			uniform = math.Log(float64(m.Config().VocabSize()))
		)

		if float64(loss) > uniform-1 { // the model learned the text
			t.Fatalf("%s: loss %v after training, uniform %v", c.name, loss, uniform)
		}

		for _, typ := range ExportTypes() {
			CheckType(t, s, typ)
		}
	}
}

// RoundSetup is a trained model of TestRoundTrip, its vocabulary and a batch.
//
// Revisions:
//   - 2026-12-31 23:05: initial creation
type RoundSetup struct {
	RoundCase

	model           *gpt.GPT
	inputs, targets []int32
}

// RoundCheck is the name of one comparison of CheckType and the change of the loss that it
// accepts: 0 for the same bits.
//
// Revisions:
//   - 2026-12-31 23:05: initial creation
type RoundCheck struct {
	name string
	tol  float64
}

// RoundModes gives the settings of the integer dot products for a type of matrix: off, and
// also on (as sample --int8) for the quantized types.
//
// No benchmark: a test helper.
//
// Revisions:
//   - 2026-12-31 23:05: initial creation
func RoundModes(typ Type) []bool {
	if typ == TypeF32 || typ == TypeF16 {
		return []bool{false}
	}

	return []bool{false, true}
}

// CheckType writes the model of s as a GGUF file of type typ and reads it with Load. The file
// must give the same vocabulary (the bytes of the vocabulary file, thus the special tokens
// too). Then for each kernel set (and RoundModes) CompareRound compares the RoundResult of the
// two models with the same kernel set, with RoundTolerances.
//
// No benchmark: a test helper.
//
// Revisions:
//   - 2026-12-31 23:05: initial creation
func CheckType(t *testing.T, s RoundSetup, typ Type) {
	t.Helper()

	path := filepath.Join(t.TempDir(), "model.gguf")
	if err := Export(s.model, s.vocab, NewExportOptions(path).WithType(typ)); err != nil {
		t.Fatalf("%s %v: %v", s.name, typ, err)
	}

	m, vocab, err := Load(path)
	if err != nil {
		t.Fatalf("%s %v: %v", s.name, typ, err)
	}

	must.Close(t, m)
	m.Eval()

	if !bytes.Equal(vocab.Bytes(), s.vocab.Bytes()) {
		t.Errorf("%s %v: the vocabulary is not the same", s.name, typ)
	}

	for _, k := range gpt.KernelNames() {
		for _, int8 := range RoundModes(typ) {
			check := RoundCheck{
				name: fmt.Sprintf("%s %v %s int8 %v", s.name, typ, k, int8),
				tol:  RoundTolerances()[typ],
			}

			if err := s.model.Apply(gpt.NewExec().WithKernels(k)); err != nil {
				t.Fatal(err)
			}

			exec := gpt.NewExec().WithKernels(k).WithIntDot(int8)
			if err := m.Apply(exec); err != nil {
				t.Fatal(err)
			}

			CompareRound(t, check, RoundRun(t, m, s), RoundRun(t, s.model, s))
		}
	}
}

// CompareRound compares the RoundResult of a loaded model with the one of the model in memory:
// with the tolerance 0 the loss, the logits and the tokens of Generate must be the same bits,
// else the loss may change by the tolerance.
//
// No benchmark: a test helper.
//
// Revisions:
//   - 2026-12-31 23:05: initial creation
func CompareRound(t *testing.T, c RoundCheck, got, want RoundResult) {
	t.Helper()

	diff := math.Abs(float64(got.loss) - float64(want.loss))
	t.Logf("%s: loss %.6f, want %.6f (diff %.2e)", c.name, got.loss, want.loss, diff)

	switch {
	case c.tol > 0 && diff > c.tol:
		t.Errorf("%s: loss %v, want %v within %v", c.name, got.loss, want.loss, c.tol)
	case c.tol > 0:
	case math.Float32bits(got.loss) != math.Float32bits(want.loss):
		t.Errorf("%s: loss %v, want %v", c.name, got.loss, want.loss)
	case !slices.Equal(got.logits, want.logits):
		t.Errorf("%s: the logits are not the same", c.name)
	case !slices.Equal(got.tokens, want.tokens):
		t.Errorf("%s: Generate gives %v, want %v", c.name, got.tokens, want.tokens)
	}
}
