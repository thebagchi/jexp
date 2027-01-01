package internal

import (
	"errors"
	"math"
	"os"
	"path/filepath"
	"reflect"
	"slices"
	"strings"
	"testing"

	"github.com/thebagchi/jexp/nn/nanogpt_go/gpt"
	"github.com/thebagchi/jexp/nn/nanogpt_go/internal/must"
	"github.com/thebagchi/jexp/nn/nanogpt_go/internal/progress"
	"github.com/thebagchi/jexp/nn/nanogpt_go/tokenizer"
)

// TestOptions sets the same values with the methods and with the arguments: the results must
// be the same.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
//   - 2026-12-28 03:00: ctx_size
//   - 2026-12-28 05:00: ctx_shift
//   - 2027-01-01 08:29: top_p
//   - 2027-01-01 08:54: repetition_penalty
//   - 2027-01-01 16:04: batch
func TestOptions(t *testing.T) {
	t.Parallel()

	file := filepath.Join(t.TempDir(), "prompt.txt")
	if err := os.WriteFile(file, []byte("from a file"), 0o600); err != nil {
		t.Fatal(err)
	}

	cases := []struct {
		opt  Options
		args []string
	}{
		{NewOptions(filepath.Join("out", ModelFile)), nil},
		{NewOptions(filepath.Join("a", ModelFile)), []string{"--out_dir=a"}},
		{NewOptions("m").WithPrompt("Hi").WithVocab("v.bin").WithSamples(1, 2), []string{
			"--init_from=m", "--start=Hi", "--vocab=v.bin", "--num_samples=1",
			"--max_new_tokens=2",
		}},
		{NewOptions("m.bin").WithPromptIDs(1, 2).WithTemperature(0.5), []string{
			"--init_from=m.bin", "--start_ids=1, 2", "--temperature=0.5",
		}},
		{NewOptions("m.bin").WithPrompt("from a file").WithTopK(3).WithSeed(4), []string{
			"--init_from=m.bin", "--start=FILE:" + file, "--top_k=3", "--seed=4",
		}},
		{NewOptions("m.bin").WithTopP(0.9), []string{"--init_from=m.bin", "--top_p=0.9"}},
		{NewOptions("m.bin").WithRepeatPenalty(1.3), []string{
			"--init_from=m.bin", "--repetition_penalty=1.3",
		}},
		{NewOptions("m.bin").WithBatch(3), []string{"--init_from=m.bin", "--batch=3"}},
		{NewOptions("m.bin").WithContext(256).WithShift(true), []string{
			"--init_from=m.bin", "--ctx_size=256", "--ctx_shift",
		}},
	}

	for i, c := range cases {
		want, err := ParseOptions(c.args)
		if err != nil {
			t.Fatal(err)
		}

		if !reflect.DeepEqual(c.opt, want) {
			t.Errorf("case %d:\ngot  %+v\nwant %+v", i, c.opt, want)
		}
	}
}

// TestValidate gives values that Validate must refuse.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
//   - 2026-12-28 03:00: ctx_size
//   - 2027-01-01 08:29: top_p
//   - 2027-01-01 08:54: repetition_penalty
//   - 2027-01-01 16:04: batch
func TestValidate(t *testing.T) {
	t.Parallel()

	for i, opt := range []Options{
		NewOptions("m.bin").WithTemperature(0),
		NewOptions("m.bin").WithSamples(-1, 1),
		NewOptions("m.bin").WithSamples(1, -1),
		NewOptions("m.bin").WithTopK(-1),
		NewOptions("m.bin").WithContext(-1),
		NewOptions("m.bin").WithTopP(0),
		NewOptions("m.bin").WithTopP(1.5),
		NewOptions("m.bin").WithTopP(math.NaN()),
		NewOptions("m.bin").WithRepeatPenalty(0),
		NewOptions("m.bin").WithRepeatPenalty(1e-50),
		NewOptions("m.bin").WithRepeatPenalty(math.Inf(1)),
		NewOptions("m.bin").WithRepeatPenalty(math.NaN()),
		NewOptions("m.bin").WithBatch(0),
		NewOptions("m.bin").WithBatch(-1),
	} {
		if err := Validate(&opt); !errors.Is(err, ErrOption) {
			t.Errorf("case %d: got %v, want %v", i, err, ErrOption)
		}
	}
}

// SmallModel writes a model file of one layer with random weights, and its vocabulary file
// of 300 tokens, in a temporary folder. It gives the paths of the two files.
//
// No benchmark: a test helper.
//
// Revisions:
//   - 2027-01-01 07:21: initial creation (from TestRunLog)
func SmallModel(t *testing.T) (string, string) {
	t.Helper()

	var (
		text      = strings.Repeat("the cat sat on the mat.\n", 20)
		vocab     = must.Get(tokenizer.Train(tokenizer.KindBytes, text, 300)).Of(t)
		dir       = t.TempDir()
		vocabPath = filepath.Join(dir, "vocab.bin")
		model     = filepath.Join(dir, ModelFile)
		cfg       = gpt.NewConfig(8, vocab.Size()).WithLayers(1, 1, 8)
		m         = must.Get(gpt.New(cfg)).Of(t)
	)

	must.Close(t, m)
	m.InitWeights(1)
	must.OK(t, vocab.Save(vocabPath))
	must.OK(t, m.Save(model, gpt.NewInfo("small")))

	return model, vocabPath
}

// TestRunLog writes 2 samples of a small model file with a writer of the samples: the
// writer must have 2 separator lines, WithLog(nil) must write nothing, and options without
// NewOptions must give ErrOption.
//
// Revisions:
//   - 2027-01-01 00:10: initial creation
//   - 2027-01-01 07:21: the files of SmallModel
func TestRunLog(t *testing.T) {
	t.Parallel()

	var (
		model, vocabPath = SmallModel(t)
		log              strings.Builder
	)

	opt := NewOptions(model).WithVocab(vocabPath).WithSamples(2, 4)
	must.OK(t, Run(t.Context(), opt.WithLog(&log), gpt.NewExec()))

	if n := strings.Count(log.String(), Separator+"\n"); n != 2 {
		t.Errorf("log %q has %d separator lines, want 2", log.String(), n)
	}

	must.OK(t, Run(t.Context(), opt.WithLog(nil), gpt.NewExec()))

	var zero Options

	if err := Run(t.Context(), zero, gpt.NewExec()); !errors.Is(err, ErrOption) {
		t.Errorf("Run of the zero Options: %v, want ErrOption", err)
	}
}

// TestRunProgress writes 2 samples of a small model file with a progress function: the
// values must be 1 and 2 of 2 samples. A function that panics must give ErrPanic.
//
// Revisions:
//   - 2027-01-01 07:21: initial creation
func TestRunProgress(t *testing.T) {
	t.Parallel()

	var (
		model, vocabPath = SmallModel(t)
		got              []string
	)

	opt := NewOptions(model).WithVocab(vocabPath).WithSamples(2, 4).WithLog(nil)
	must.OK(t, Run(t.Context(), opt.WithProgress(func(p progress.Progress) {
		got = append(got, p.String())
	}), gpt.NewExec()))

	want := []string{"sample: 1 of 2 samples", "sample: 2 of 2 samples"}
	if !slices.Equal(got, want) {
		t.Errorf("got %q, want %q", got, want)
	}

	err := Run(t.Context(), opt.WithProgress(func(progress.Progress) {
		panic("a bad progress function")
	}), gpt.NewExec())
	if !errors.Is(err, progress.ErrPanic) {
		t.Errorf("panic: %v, want ErrPanic", err)
	}
}

// TestRunVocabSize checks that a vocabulary with more tokens than the model (as vocab/gpt2.bin
// for a model of train --vocab) gives ErrOption and a hint to --vocab.
//
// Revisions:
//   - 2027-01-01 08:01: initial creation
func TestRunVocabSize(t *testing.T) {
	t.Parallel()

	var (
		model, _ = SmallModel(t)
		text     = strings.Repeat("many words: abcdefghijklmnopqrstuvwxyz. ", 50)
		vocab    = must.Get(tokenizer.Train(tokenizer.KindBytes, text, 400)).Of(t)
		big      = filepath.Join(t.TempDir(), "big.bin")
	)

	must.OK(t, vocab.Save(big))

	err := Run(t.Context(), NewOptions(model).WithVocab(big).WithLog(nil), gpt.NewExec())
	if !errors.Is(err, ErrOption) || !strings.Contains(err.Error(), "--vocab") {
		t.Errorf("%d tokens: %v, want ErrOption and --vocab", vocab.Size(), err)
	}
}
