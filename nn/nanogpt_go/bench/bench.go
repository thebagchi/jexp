// Package bench is the "bench" command: it measures the speed of one training iteration
// (forward pass, backward pass, AdamW update) of a model with random weights and random
// tokens. It needs no data files.
package bench

import (
	"context"

	"github.com/thebagchi/jexp/nn/nanogpt_go/bench/internal"
	"github.com/thebagchi/jexp/nn/nanogpt_go/gpt"
)

// Options are the size of the model and the settings of the measurement. Each With method
// gives a copy with other values.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
//   - 2027-01-01 00:10: the writer of the table (WithLog)
type Options = internal.Options

// ErrOption is the error of Run and RunArgs for a value that is not correct.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
var (
	ErrOption = internal.ErrOption
)

// NewOptions gives the options to measure a model of the size cfg with a batch size: 20
// iterations after 3 iterations of warmup, with the thread count and the kernel set of Run,
// and the table on standard output (WithLog changes the writer).
//
// Example:
//
//	cfg := gpt.NewConfig(64, 65).WithLayers(4, 4, 128)
//	opt := bench.NewOptions(cfg, 12).
//		WithIters(10, 2).      // measured iterations, warmup
//		WithThreads(1, 2, 4).  // one line for each thread count
//		WithKernels("", "go"). // "" is the best kernel set of this CPU
//		WithLog(&log).         // the table; nil for none
//		WithProgress(bar)      // a progress.Func; nil for none
//	if err := bench.Run(ctx, opt, gpt.NewExec()); err != nil {
//		return err
//	}
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
//   - 2027-01-01 00:10: WithLog and the context in the example
//   - 2027-01-01 07:21: WithProgress in the example
func NewOptions(cfg gpt.Config, batchSize int) Options {
	return internal.NewOptions(cfg, batchSize)
}

// Run measures the speed of a training iteration and writes a table to standard output,
// with one line for each kernel set and thread count. ex has the goroutines and the kernel
// set when opt does not have them. It stops after the iteration that runs when ctx ends.
// The error is then the cause of ctx (context.Cause).
//
// Example:
//
//	opt := bench.NewOptions(gpt.NewConfig(64, 65).WithLayers(4, 4, 128), 12)
//	if err := bench.Run(ctx, opt, gpt.NewExec()); err != nil {
//		return err
//	}
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
//   - 2026-12-28 12:00: the context (stop at the next step)
func Run(ctx context.Context, opt Options, ex gpt.Exec) error {
	return internal.Run(ctx, opt, ex)
}

// RunArgs is Run for the command line: args are the options of the command bench. It stops
// as Run when ctx ends. The error is then the cause of ctx (context.Cause).
//
// Example:
//
//	args := []string{"--n_layer=4", "--sweep=1,2,4"}
//	if err := bench.RunArgs(ctx, args, gpt.NewExec()); err != nil {
//		return err
//	}
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
//   - 2026-12-28 12:00: the context (stop at the next step)
func RunArgs(ctx context.Context, args []string, ex gpt.Exec) error {
	return internal.RunArgs(ctx, args, ex)
}
