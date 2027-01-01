// Package train is the "train" command: the training loop of nanoGPT's train.py, on the
// CPU, in float32. Run takes typed options; RunArgs takes the arguments of train.py: config
// files and --key=value settings (see train/internal/settings.go).
package train

import (
	"context"

	"github.com/thebagchi/jexp/nn/nanogpt_go/gpt"
	"github.com/thebagchi/jexp/nn/nanogpt_go/train/internal"
)

// Options are the settings of a training run. NewOptions gives the defaults of train.py; each
// With method gives a copy with other values.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
//   - 2027-01-01 00:10: the writer of the log (WithLog)
type Options = internal.Options

// The errors of Run and RunArgs: ErrSyntax, ErrUnknownKey and ErrType for the arguments,
// ErrValue for a value that is not in its range, and ErrSetting for options that do not agree
// with the model or the data.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
var (
	ErrSyntax     = internal.ErrSyntax
	ErrUnknownKey = internal.ErrUnknownKey
	ErrType       = internal.ErrType
	ErrValue      = internal.ErrValue
	ErrSetting    = internal.ErrSetting
)

// NewOptions gives the options to train on a data set: the name of a folder with train.bin
// and val.bin. All other options have the defaults of train.py; the log is on standard
// output (WithLog changes the writer).
//
// Example:
//
//	opt := train.NewOptions("shakespeare_char").
//		WithOutDir("out-shakespeare-char").
//		WithLayers(4, 4, 128). // layers, heads, width
//		WithBatch(12, 64).     // sequences, tokens in a sequence
//		WithAccumulation(1).   // batches in an iteration
//		WithMaxIters(2000).
//		WithLearningRate(1e-3).
//		WithMinLR(1e-4).
//		WithWarmup(100).
//		WithDecayIters(2000).
//		WithEval(250, 20). // each 250 iterations, on 20 batches
//		WithLog(&log).     // the log; nil for none
//		WithProgress(bar)  // a progress.Func; nil for none
//	if err := train.Run(ctx, opt, gpt.NewExec()); err != nil {
//		return err
//	}
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
//   - 2027-01-01 00:10: WithLog and the context in the example
//   - 2027-01-01 07:21: WithProgress in the example
func NewOptions(dataset string) Options {
	return internal.NewOptions(dataset)
}

// Run trains a model and writes the log to standard output. ex has the goroutines and the
// kernel set of the model. It stops at the next iteration or evaluation batch when ctx
// ends. The error is then the cause of ctx (context.Cause).
//
// Example:
//
//	opt := train.NewOptions("shakespeare_char").WithMaxIters(100)
//	if err := train.Run(ctx, opt, gpt.NewExec()); err != nil {
//		return err
//	}
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
//   - 2026-12-28 12:00: the context (stop at the next step)
func Run(ctx context.Context, opt Options, ex gpt.Exec) error {
	return internal.Run(ctx, opt, ex)
}

// RunArgs is Run for the command line: args are the arguments of train.py, config files
// and --key=value settings. It stops as Run when ctx ends. The error is then the cause of
// ctx (context.Cause).
//
// Example:
//
//	args := []string{"--dataset=shakespeare_char", "--max_iters=100"}
//	if err := train.RunArgs(ctx, args, gpt.NewExec()); err != nil {
//		return err
//	}
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
//   - 2026-12-28 12:00: the context (stop at the next step)
func RunArgs(ctx context.Context, args []string, ex gpt.Exec) error {
	return internal.RunArgs(ctx, args, ex)
}
