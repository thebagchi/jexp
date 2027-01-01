package internal

import (
	"errors"
	"reflect"
	"slices"
	"strings"
	"testing"

	"github.com/thebagchi/jexp/nn/nanogpt_go/gpt"
	"github.com/thebagchi/jexp/nn/nanogpt_go/internal/must"
	"github.com/thebagchi/jexp/nn/nanogpt_go/internal/progress"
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

// TestMeasureStop checks that Measure gives the cause of an ended context before the first
// iteration.
//
// Revisions:
//   - 2026-12-28 12:00: initial creation
func TestMeasureStop(t *testing.T) {
	t.Parallel()

	var (
		m   = must.Get(gpt.New(gpt.NewConfig(8, 16).WithLayers(1, 1, 8))).Of(t)
		opt = NewOptions(m.Config(), 1)
	)

	must.Close(t, m)

	if _, err := Measure(must.Canceled(t), m, opt); !errors.Is(err, must.ErrStop) {
		t.Errorf("error %v, want must.ErrStop", err)
	}
}

// TestRunLog measures a small model with a writer of the log: the log must have one result
// line for each kernel set, and options without NewOptions must give ErrOption.
//
// Revisions:
//   - 2027-01-01 00:10: initial creation
func TestRunLog(t *testing.T) {
	t.Parallel()

	var (
		cfg = gpt.NewConfig(8, 16).WithLayers(1, 1, 8)
		opt = NewOptions(cfg, 1).WithIters(1, 0).WithThreads(1).WithKernels("go")
		log strings.Builder
	)

	must.OK(t, Run(t.Context(), opt.WithLog(&log), gpt.NewExec()))

	if !strings.Contains(log.String(), "go ") {
		t.Errorf("log %q has no line of the kernel set go", log.String())
	}

	var zero Options

	if err := Run(t.Context(), zero, gpt.NewExec()); !errors.Is(err, ErrOption) {
		t.Errorf("Run of the zero Options: %v, want ErrOption", err)
	}
}

// TestRunProgress measures a small model with 2 thread counts and a progress function: the
// values must be 1 and 2 of 2 measurements. A function that panics must give ErrPanic.
//
// Revisions:
//   - 2027-01-01 07:21: initial creation
func TestRunProgress(t *testing.T) {
	t.Parallel()

	var (
		cfg = gpt.NewConfig(8, 16).WithLayers(1, 1, 8)
		opt = NewOptions(cfg, 1).WithIters(1, 0).WithThreads(1, 2).WithKernels("go").
			WithLog(nil)
		got []string
	)

	must.OK(t, Run(t.Context(), opt.WithProgress(func(p progress.Progress) {
		got = append(got, p.String())
	}), gpt.NewExec()))

	want := []string{"bench: 1 of 2 measurements", "bench: 2 of 2 measurements"}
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
