// Package weights is the "weights" command: it writes a nanogpt_go model file from the
// GPT-2 weights of Hugging Face (model.safetensors, downloaded with a pinned revision and
// SHA-256) or from a nanoGPT checkpoint (ckpt.pt). The model file is the same, byte for
// byte, as the one of "python tools/export.py weights"; no Python is needed.
package weights

import (
	"context"

	"github.com/thebagchi/jexp/nn/nanogpt_go/weights/internal"
)

// Options are the settings of a conversion. Each With method gives a copy with other
// values.
//
// Revisions:
//   - 2026-12-30 14:46: initial creation
type Options = internal.Options

// ErrOption is the error of Run and RunArgs for a wrong option; ErrFormat for a source file
// that is not correct or not supported.
//
// Revisions:
//   - 2026-12-30 14:46: initial creation
var (
	ErrOption = internal.ErrOption
	ErrFormat = internal.ErrFormat
)

// NewOptions gives the options to write the model file out. Give the source with WithGPT2
// or WithCheckpoint (exactly one). The downloads go into nanogpt_go in the cache directory
// of the user; the summary goes to standard output.
//
// Example:
//
//	opt := weights.NewOptions("out-gpt2/ckpt.bin").
//		WithGPT2("gpt2").             // gpt2, gpt2-medium, gpt2-large or gpt2-xl
//		WithCache("/tmp/hf").         // directory of the downloads
//		WithProgress(bar)             // a progress.Func (the download); nil for none
//	if err := weights.Run(ctx, opt); err != nil {
//		return err
//	}
//
// Revisions:
//   - 2026-12-30 14:46: initial creation
//   - 2027-01-01 07:21: WithProgress in the example
func NewOptions(out string) Options {
	return internal.NewOptions(out)
}

// Run writes the model file of opt. With WithGPT2 it downloads model.safetensors first, but
// not again when the file is in the cache with the correct SHA-256. It stops when ctx ends;
// the model file is then not written, and the error is the cause of ctx (context.Cause).
//
// Example:
//
//	opt := weights.NewOptions("out/ckpt.bin").WithCheckpoint("out-shakespeare-char/ckpt.pt")
//	if err := weights.Run(ctx, opt); err != nil {
//		return err
//	}
//
// Revisions:
//   - 2026-12-30 14:46: initial creation
func Run(ctx context.Context, opt Options) error {
	return internal.Run(ctx, opt)
}

// RunArgs is Run for the command line: args are the options of the command weights
// (--gpt2=NAME or --ckpt=PATH, --out=FILE, --cache=DIR).
//
// Example:
//
//	args := []string{"--gpt2=gpt2", "--out=out-gpt2/ckpt.bin"}
//	if err := weights.RunArgs(ctx, args); err != nil {
//		return err
//	}
//
// Revisions:
//   - 2026-12-30 14:46: initial creation
func RunArgs(ctx context.Context, args []string) error {
	return internal.RunArgs(ctx, args)
}
