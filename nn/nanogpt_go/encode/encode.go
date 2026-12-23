// Package encode is the "encode" command: it changes a text file of any size into a token
// file (train.bin or val.bin) with a vocabulary file. It reads the text in parts and
// encodes the parts in parallel.
package encode

import (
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
// The input "-" is the standard input.
//
// Example:
//
//	opt := encode.NewOptions("vocab/owt_superbpe.bin", "val.txt", "val.bin")
//	if err := encode.Run(opt); err != nil {
//		return err
//	}
//
// Revisions:
//   - 2026-12-18 17:32: initial creation
func Run(opt Options) error {
	return internal.Run(opt)
}

// RunArgs is Run for the command line: args are the options of the command encode.
//
// Example:
//
//	args := []string{"--vocab=vocab/owt_superbpe.bin", "--input=val.txt", "--out=val.bin"}
//	if err := encode.RunArgs(args); err != nil {
//		return err
//	}
//
// Revisions:
//   - 2026-12-18 17:32: initial creation
func RunArgs(args []string) error {
	return internal.RunArgs(args)
}
