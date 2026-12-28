// Package encode is the "encode" command: it changes a text file of any size into a token
// file (train.bin or val.bin) with a vocabulary file. It reads the text in parts and
// encodes the parts in parallel.
package encode

import (
	"context"

	"github.com/thebagchi/jexp/nn/nanogpt_go/encode/internal"
)

// Options are the settings of an encoding. Each With method gives a copy with other values.
//
// Revisions:
//   - 2026-12-18 17:32: initial creation
type Options = internal.Options

// ErrOption is the error of Run and RunArgs for a value that is not correct.
//
// Revisions:
//   - 2026-12-18 17:32: initial creation
var (
	ErrOption = internal.ErrOption
)

// NewOptions gives the options to encode a text file into a token file with a vocabulary
// file: one goroutine for each CPU, and parts of 4 MiB of text.
//
// Example:
//
//	opt := encode.NewOptions("vocab/owt_superbpe.bin", "../nanogpt/data/owt_text/input.txt",
//		"../nanogpt/data/owtfull_superbpe/train.bin").
//		WithWorkers(6).       // goroutines
//		WithChunk(8 << 20)    // bytes of text in one part
//	if err := encode.Run(opt); err != nil {
//		return err
//	}
//
// Revisions:
//   - 2026-12-18 17:32: initial creation
func NewOptions(vocab, input, output string) Options {
	return internal.NewOptions(vocab, input, output)
}

// Run encodes the text file into the token file, and writes a summary to standard output.
// The input "-" is the standard input. It stops at the next part of the text when ctx
// ends; the token file is then not written. The error is then the cause of ctx
// (context.Cause).
//
// Example:
//
//	opt := encode.NewOptions("vocab/owt_superbpe.bin", "val.txt", "val.bin")
//	if err := encode.Run(ctx, opt); err != nil {
//		return err
//	}
//
// Revisions:
//   - 2026-12-18 17:32: initial creation
//   - 2026-12-28 12:00: the context (stop at the next step)
func Run(ctx context.Context, opt Options) error {
	return internal.Run(ctx, opt)
}

// RunArgs is Run for the command line: args are the options of the command encode. It
// stops as Run when ctx ends. The error is then the cause of ctx (context.Cause).
//
// Example:
//
//	args := []string{"--vocab=vocab/owt_superbpe.bin", "--input=val.txt", "--out=val.bin"}
//	if err := encode.RunArgs(ctx, args); err != nil {
//		return err
//	}
//
// Revisions:
//   - 2026-12-18 17:32: initial creation
//   - 2026-12-28 12:00: the context (stop at the next step)
func RunArgs(ctx context.Context, args []string) error {
	return internal.RunArgs(ctx, args)
}
