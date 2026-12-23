package internal

import (
	"errors"
	"reflect"
	"testing"

	"github.com/thebagchi/jexp/nn/nanogpt_go/gpt"
)

// TestOptions sets the same values with the methods and with the arguments: the results must
// be the same.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func TestOptions(t *testing.T) {
	t.Parallel()

	var (
		def = gpt.NewConfig(DefBlockSize, DefVocabSize).
			WithLayers(DefLayers, DefHeads, DefEmbd)
		small = gpt.NewConfig(8, 9).WithLayers(1, 2, 4).WithBias(true)
	)

	cases := []struct {
		opt  Options
		args []string
	}{
		{NewOptions(def, DefBatchSize), nil},
		{NewOptions(small, 3).WithIters(4, 0).WithThreads(1, 2), []string{
			"--block_size=8", "--vocab_size=9", "--n_layer=1", "--n_head=2",
			"--n_embd=4", "--bias", "--batch_size=3",
			"--iters=4", "--warmup=0", "--sweep=1, 2",
		}},
		{NewOptions(def, DefBatchSize).WithKernels("sse", "go").WithProfile("p"), []string{
			"--kernel_sweep=sse,go", "--cpuprofile=p",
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
func TestValidate(t *testing.T) {
	t.Parallel()

	cfg := gpt.NewConfig(8, 9).WithLayers(1, 2, 4)

	for i, opt := range []Options{
		NewOptions(gpt.NewConfig(8, 9), 1),
		NewOptions(cfg.WithLayers(1, 3, 4), 1),
		NewOptions(cfg, 0),
		NewOptions(cfg, 1).WithIters(0, 1),
		NewOptions(cfg, 1).WithIters(1, -1),
		NewOptions(cfg, 1).WithThreads(1, 0),
	} {
		if err := Validate(&opt); !errors.Is(err, ErrOption) {
			t.Errorf("case %d: got %v, want %v", i, err, ErrOption)
		}
	}
}
