// Package sample is the "sample" command: it loads a model file and writes text, as
// sample.py of nanoGPT. Run takes typed options; RunArgs takes the options of sample.py.
package sample

import (
	"github.com/thebagchi/jexp/nn/nanogpt_go/gpt"
	"github.com/thebagchi/jexp/nn/nanogpt_go/sample/internal"
)

// Options are the settings of the samples. NewOptions gives the defaults of sample.py; each
// With method gives a copy with other values.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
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

// NewOptions gives the options to write text with a model file. All other options have the
// defaults of sample.py.
//
// Example:
//
//	opt := sample.NewOptions("out-gpt2/ckpt.bin").
//		WithPrompt("Hello, I am a language model,").
//		WithSamples(2, 50).   // samples, new tokens in each sample
//		WithTemperature(0.8).
//		WithTopK(200).
//		WithSeed(1337)
//	if err := sample.Run(opt, gpt.NewExec()); err != nil {
//		return err
//	}
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func NewOptions(model string) Options {
	return internal.NewOptions(model)
}

// Run loads the model file and writes the samples to standard output. ex has the goroutines
// and the kernel set of the model.
//
// Example:
//
//	opt := sample.NewOptions("out-gpt2/ckpt.bin").WithPrompt("Hello").WithSamples(1, 20)
//	if err := sample.Run(opt, gpt.NewExec()); err != nil {
//		return err
//	}
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func Run(opt Options, ex gpt.Exec) error {
	return internal.Run(opt, ex)
}

// RunArgs is Run for the command line: args are the options of sample.py.
//
// Example:
//
//	args := []string{"--init_from=out-gpt2/ckpt.bin", "--start=Hello", "--num_samples=1"}
//	if err := sample.RunArgs(args, gpt.NewExec()); err != nil {
//		return err
//	}
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func RunArgs(args []string, ex gpt.Exec) error {
	return internal.RunArgs(args, ex)
}
