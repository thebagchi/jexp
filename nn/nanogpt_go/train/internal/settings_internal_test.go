package internal

import (
	"errors"
	"os"
	"path/filepath"
	"reflect"
	"testing"
)

// TestParse applies a config file of nanoGPT and then --key=value arguments.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
//   - 2026-12-19 10:31: quantized matrices, Q1_0, SWAR decoders, var blocks
func TestParse(t *testing.T) {
	t.Parallel()

	config := `# a comment
import time
out_dir = 'out-test' # the out dir
gradient_accumulation_steps = 5 * 8
batch_size = 64
dropout = 0.2
learning_rate = 1e-3
always_save_checkpoint = False
wandb_run_name='mini-gpt'
`

	path := filepath.Join(t.TempDir(), "config.py")
	if err := os.WriteFile(path, []byte(config), 0o600); err != nil {
		t.Fatal(err)
	}

	s, log, err := Parse([]string{
		path, "--batch_size=12", "--device=cpu",
		"--min_lr=1", "--init_from=resume",
	})
	if err != nil {
		t.Fatal(err)
	}

	var (
		got = []any{
			s.outDir,
			s.gradientAccumulationSteps,
			s.batchSize,
			s.dropout,
			s.learningRate,
			s.alwaysSaveCheckpoint,
			s.wandbRunName,
			s.device,
			s.minLR,
			s.initFrom,
		}
		want = []any{
			"out-test",
			40,
			12,
			0.2,
			1e-3,
			false,
			"mini-gpt",
			"cpu",
			1.0,
			"resume",
		}
	)

	for i := range want {
		if got[i] != want[i] {
			t.Errorf("value %d: got %v, want %v", i, got[i], want[i])
		}
	}

	if len(log) != 6 || log[2] != "Overriding: batch_size = 12" {
		t.Errorf("log: got %q", log)
	}
}

// TestParseErrors gives arguments that Parse or Validate must refuse.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func TestParseErrors(t *testing.T) {
	t.Parallel()

	cases := []struct {
		arg  string
		want error
	}{
		{"--no_such_key=1", ErrUnknownKey},
		{"--batch_size=1.5", ErrType},
		{"--bias=1", ErrType},
		{"--n_head=5", ErrValue},
		{"batch_size=12", ErrSyntax},
	}

	for _, c := range cases {
		opt, _, err := Parse([]string{c.arg})
		if err == nil {
			err = Validate(&opt)
		}

		if !errors.Is(err, c.want) {
			t.Errorf("%s: got %v, want %v", c.arg, err, c.want)
		}
	}
}

// TestOptions sets the same values with the methods and with the arguments: the results must
// be the same.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
//   - 2027-01-01 07:21: reflect.DeepEqual (the options have a function)
//   - 2027-01-01 08:01: vocab
func TestOptions(t *testing.T) {
	t.Parallel()

	cases := []struct {
		opt  Options
		args []string
	}{
		{NewOptions("a"), []string{"--dataset=a"}},
		{NewOptions("a").WithOutDir("b").WithDataRoot("c").WithModelFile("d"), []string{
			"--dataset=a", "--out_dir=b", "--data_root=c", "--init_from=d",
		}},
		{NewOptions("a").WithResume().WithEvalOnly().WithSaveBest(), []string{
			"--dataset=a", "--init_from=resume", "--eval_only=True",
			"--always_save_checkpoint=False",
		}},
		{NewOptions("a").WithLayers(2, 3, 6).WithBias(true).WithBatch(4, 5), []string{
			"--dataset=a", "--n_layer=2", "--n_head=3", "--n_embd=6", "--bias=True",
			"--batch_size=4", "--block_size=5",
		}},
		{NewOptions("a").WithAccumulation(2).WithMaxIters(3).WithConstantRate(), []string{
			"--dataset=a", "--gradient_accumulation_steps=2", "--max_iters=3",
			"--decay_lr=False",
		}},
		{NewOptions("a").WithLearningRate(1).WithMinLR(0.5).WithWarmup(2), []string{
			"--dataset=a", "--learning_rate=1", "--min_lr=0.5", "--warmup_iters=2",
		}},
		{NewOptions("a").WithDecayIters(3).WithAdamW(0.1, 0.2, 0.3), []string{
			"--dataset=a", "--lr_decay_iters=3", "--beta1=0.1", "--beta2=0.2",
			"--weight_decay=0.3",
		}},
		{NewOptions("a").WithGradClip(2).WithEval(3, 4).WithLogInterval(5), []string{
			"--dataset=a", "--grad_clip=2", "--eval_interval=3", "--eval_iters=4",
			"--log_interval=5",
		}},
		{NewOptions("a").WithSeed(6), []string{"--dataset=a", "--seed=6"}},
		{NewOptions("a").WithVocab("v.bin"), []string{"--dataset=a", "--vocab=v.bin"}},
	}

	for i, c := range cases {
		want, _, err := Parse(c.args)
		if err != nil {
			t.Fatal(err)
		}

		if !reflect.DeepEqual(c.opt, want) {
			t.Errorf("case %d:\ngot  %+v\nwant %+v", i, c.opt, want)
		}
	}
}
