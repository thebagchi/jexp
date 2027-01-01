// Package prepare is the commands "prepare" and "vocab", without Python. prepare writes a
// data set of nanoGPT (train.bin and val.bin, as the prepare.py scripts of nanoGPT) and its
// vocabulary file: shakespeare_char, shakespeare and openwebtext. vocab writes the
// vocabulary file of GPT-2, of GPT-4 or of a byte-level BPE tokenizer.json, as
// "tools/export.py vocab". The downloads have a fixed SHA-256.
package prepare

import (
	"context"

	"github.com/thebagchi/jexp/nn/nanogpt_go/prepare/internal"
)

// Options are the settings of the command prepare. Each With method gives a copy with
// other values.
//
// Revisions:
//   - 2026-12-30 14:41: initial creation
type Options = internal.Options

// VocabOptions are the settings of the command vocab. Each With method gives a copy with
// other values.
//
// Revisions:
//   - 2026-12-30 14:41: initial creation
type VocabOptions = internal.VocabOptions

// Source is the origin of a vocabulary of the command vocab.
//
// Revisions:
//   - 2026-12-30 14:41: initial creation
type Source = internal.Source

// The data sets of the command prepare.
//
// Revisions:
//   - 2026-12-30 14:41: initial creation
const (
	DatasetChars       = internal.DatasetChars
	DatasetShakespeare = internal.DatasetShakespeare
	DatasetOWT         = internal.DatasetOWT
)

// The sources of the command vocab: the GPT-2 and GPT-4 vocabularies of tiktoken, and a
// tokenizer.json (VocabOptions.WithFile).
//
// Revisions:
//   - 2026-12-30 14:41: initial creation
const (
	SourceGPT2 = internal.SourceGPT2
	SourceGPT4 = internal.SourceGPT4
	SourceFile = internal.SourceFile
)

// ErrOption is the error for a wrong option; ErrData for data that the commands cannot use.
//
// Revisions:
//   - 2026-12-30 14:41: initial creation
var (
	ErrOption = internal.ErrOption
	ErrData   = internal.ErrData
)

// NewOptions gives the options of a data set (DatasetChars, DatasetShakespeare or
// DatasetOWT): the data sets in ../nanogpt/data (data_root of train), the vocabulary files
// in vocab, the downloads in the user cache, all files of OpenWebText, one goroutine for
// each CPU, and the log on standard output.
//
// Example:
//
//	opt := prepare.NewOptions(prepare.DatasetChars).
//		WithDataRoot("data").
//		WithProgress(bar) // a progress.Func (the downloads, the files of openwebtext)
//	if err := prepare.Run(ctx, opt); err != nil {
//		return err
//	}
//
// Revisions:
//   - 2026-12-30 14:41: initial creation
//   - 2027-01-01 07:21: WithProgress in the example
func NewOptions(dataset string) Options {
	return internal.NewOptions(dataset)
}

// Run writes the data set of opt. It stops when ctx ends; the error is then the cause of
// ctx (context.Cause).
//
// Example:
//
//	err := prepare.Run(ctx, prepare.NewOptions(prepare.DatasetShakespeare))
//
// Revisions:
//   - 2026-12-30 14:41: initial creation
func Run(ctx context.Context, opt Options) error {
	return internal.Run(ctx, opt)
}

// RunArgs is Run for the command line: args are the options of the command prepare.
//
// Example:
//
//	err := prepare.RunArgs(ctx, []string{"--dataset=shakespeare_char"})
//
// Revisions:
//   - 2026-12-30 14:41: initial creation
func RunArgs(ctx context.Context, args []string) error {
	return internal.RunArgs(ctx, args)
}

// NewVocabOptions gives the options of a vocabulary of the source: the file in vocab
// (gpt2.bin or gpt4.bin; SourceFile needs WithFile and WithOut), the downloads in the user
// cache, and the log on standard output.
//
// Example:
//
//	opt := prepare.NewVocabOptions(prepare.SourceGPT2).
//		WithProgress(bar) // a progress.Func (the download); nil for none
//	if err := prepare.RunVocab(ctx, opt); err != nil {
//		return err
//	}
//
// Revisions:
//   - 2026-12-30 14:41: initial creation
//   - 2027-01-01 07:21: WithProgress in the example
func NewVocabOptions(source Source) VocabOptions {
	return internal.NewVocabOptions(source)
}

// RunVocab writes the vocabulary file of opt. It stops when ctx ends.
//
// Example:
//
//	opt := prepare.NewVocabOptions(prepare.SourceFile).WithFile("tokenizer.json").
//		WithOut("vocab/qwen3.bin")
//	err := prepare.RunVocab(ctx, opt)
//
// Revisions:
//   - 2026-12-30 14:41: initial creation
func RunVocab(ctx context.Context, opt VocabOptions) error {
	return internal.RunVocab(ctx, opt)
}

// VocabArgs is RunVocab for the command line: args are the options of the command vocab.
//
// Example:
//
//	err := prepare.VocabArgs(ctx, []string{"--gpt4"})
//
// Revisions:
//   - 2026-12-30 14:41: initial creation
func VocabArgs(ctx context.Context, args []string) error {
	return internal.VocabArgs(ctx, args)
}
