// Package encode is the "encode" command: it changes a text file of any size into a token
// file (train.bin or val.bin) with a vocabulary file. It reads the text in parts and
// encodes the parts in parallel. It can also encode again the documents of a token file of
// another vocabulary (NewDocOptions), with the start token of the vocabulary before each
// document.
package encode

import (
	"context"

	"github.com/thebagchi/jexp/nn/nanogpt_go/encode/internal"
)

// Options are the settings of an encoding. Each With method gives a copy with other values:
// WithWorkers, WithChunk, WithDocSep, WithOutDir, WithLog, and for NewDocOptions WithSource
// and WithMaxBytes.
//
// Revisions:
//   - 2026-12-18 17:32: initial creation
//   - 2026-12-31 22:28: WithSource and WithMaxBytes
//   - 2027-01-01 00:10: WithDocSep, WithOutDir and WithLog in the list
type Options = internal.Options

// ErrOption is the error of Run and RunArgs for a value that is not correct.
//
// Revisions:
//   - 2026-12-18 17:32: initial creation
var (
	ErrOption = internal.ErrOption
)

// NewOptions gives the options to encode a text file into a token file with a vocabulary
// file: one goroutine for each CPU, parts of 4 MiB of text, and the log on standard output
// (WithLog changes the writer). WithDocSep reads the text as documents with a separator (the
// start token of the vocabulary before each one); WithOutDir writes train.bin and val.bin in
// a folder in place of the output file ("").
//
// Example:
//
//	opt := encode.NewOptions("vocab/owt_superbpe.bin", "../nanogpt/data/owt_text/input.txt",
//		"../nanogpt/data/owtfull_superbpe/train.bin").
//		WithWorkers(6).       // goroutines
//		WithChunk(8 << 20)    // bytes of text in one part
//	if err := encode.Run(ctx, opt); err != nil {
//		return err
//	}
//
//	docs := encode.NewOptions("vocab/my_bytebpe.bin", "my_text.txt", "").
//		WithDocSep("\n\n").                           // an empty line ends a document
//		WithOutDir("../nanogpt/data/my_text", 0.1).    // train.bin and 10% in val.bin
//		WithLog(&log).                                // the log; nil for none
//		WithProgress(bar)                             // a progress.Func; nil for none
//	if err := encode.Run(ctx, docs); err != nil {
//		return err
//	}
//
// Revisions:
//   - 2026-12-18 17:32: initial creation
//   - 2026-12-31 23:48: WithDocSep and WithOutDir
//   - 2027-01-01 00:10: the log (WithLog)
//   - 2027-01-01 07:21: WithProgress in the example
func NewOptions(vocab, input, output string) Options {
	return internal.NewOptions(vocab, input, output)
}

// NewDocOptions gives the options to encode again the documents of a token file into a token
// file with a vocabulary file: the start token of the vocabulary (DocumentStart) before each
// document, and its tokens (EncodeOrdinary). The documents are between the start tokens of
// the source vocabulary, vocab/gpt2.bin (<|endoftext|> in train.bin of openwebtext);
// WithSource changes it. WithMaxBytes stops after the document that reaches a number of
// bytes of text.
//
// Example:
//
//	opt := encode.NewDocOptions("vocab/owt_ours.bin", "../nanogpt/data/openwebtext/val.bin",
//		"../nanogpt/data/owt_ours/val.bin").
//		WithMaxBytes(100_000_000) // the first 100 MB of text
//	if err := encode.Run(ctx, opt); err != nil {
//		return err
//	}
//
// Revisions:
//   - 2026-12-31 22:28: initial creation
func NewDocOptions(vocab, tokens, output string) Options {
	return internal.NewDocOptions(vocab, tokens, output)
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
