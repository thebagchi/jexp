// Package sample is the "sample" command: it loads a model file and writes text, as
// sample.py of nanoGPT. Run takes typed options; RunArgs takes the options of sample.py.
package sample

import (
	"context"

	"github.com/thebagchi/jexp/nn/nanogpt_go/gpt"
	"github.com/thebagchi/jexp/nn/nanogpt_go/sample/internal"
)

// Options are the settings of the samples. NewOptions gives the defaults of sample.py; each
// With method gives a copy with other values.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
//   - 2027-01-01 00:10: the writer of the samples (WithLog)
type Options = internal.Options

// The errors of Run and RunArgs: ErrOption for a value that is not correct, and ErrPrompt for
// a prompt that the model cannot use.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
var (
	ErrOption = internal.ErrOption
	ErrPrompt = internal.ErrPrompt
)

// NewOptions gives the options to write text with a model file, with the samples on standard
// output (WithLog changes the writer). All other options have the defaults of sample.py.
//
// Example:
//
//	opt := sample.NewOptions("out-gpt2/ckpt.bin").
//		WithPrompt("Hello, I am a language model,").
//		WithSamples(2, 50).   // samples, new tokens in each sample
//		WithTemperature(0.8).
//		WithTopK(200).
//		WithTopP(0.9). // the nucleus; 1 (the default) keeps all tokens
//		WithRepeatPenalty(1.2). // fewer repeats; 1 (the default) changes nothing
//		WithBatch(2). // the samples in one batch: faster, other text; 1 is the default
//		WithSeed(1337).
//		WithLog(&out). // the samples; nil for none
//		WithProgress(bar) // a progress.Func; nil for none
//	if err := sample.Run(ctx, opt, gpt.NewExec()); err != nil {
//		return err
//	}
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
//   - 2027-01-01 00:10: WithLog and the context in the example
//   - 2027-01-01 07:21: WithProgress in the example
//   - 2027-01-01 08:29: WithTopP in the example
//   - 2027-01-01 08:54: WithRepeatPenalty in the example
//   - 2027-01-01 16:15: WithBatch in the example
func NewOptions(model string) Options {
	return internal.NewOptions(model)
}

// Run loads the model file and writes the samples to the writer of WithLog (default standard
// output): the prompt, then the text of each new token when it is ready. A UTF-8 character
// that is split between tokens waits for its last byte. ex has the goroutines and the
// kernel set of the model. It stops at the next token when ctx ends. The error is then the
// cause of ctx (context.Cause).
//
// Example:
//
//	opt := sample.NewOptions("out-gpt2/ckpt.bin").WithPrompt("Hello").WithSamples(1, 20)
//	if err := sample.Run(ctx, opt, gpt.NewExec()); err != nil {
//		return err
//	}
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
//   - 2026-12-28 12:00: the context (stop at the next step)
//   - 2027-01-01 09:13: each token when it is ready
func Run(ctx context.Context, opt Options, ex gpt.Exec) error {
	return internal.Run(ctx, opt, ex)
}

// RunArgs is Run for the command line: args are the options of sample.py. It stops as Run
// when ctx ends. The error is then the cause of ctx (context.Cause).
//
// Example:
//
//	args := []string{"--init_from=out-gpt2/ckpt.bin", "--start=Hello", "--num_samples=1"}
//	if err := sample.RunArgs(ctx, args, gpt.NewExec()); err != nil {
//		return err
//	}
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
//   - 2026-12-28 12:00: the context (stop at the next step)
func RunArgs(ctx context.Context, args []string, ex gpt.Exec) error {
	return internal.RunArgs(ctx, args, ex)
}
