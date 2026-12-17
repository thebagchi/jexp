// Package tokens is the "tokens" command: it trains each kind of tokenizer on the same text,
// with the same number of tokens, and compares them.
package tokens

import (
	"github.com/thebagchi/jexp/nn/nanogpt_go/tokens/internal"
)

// Options are the settings of the comparison. Each With method gives a copy with other
// values.
type Options = internal.Options

// The errors of Run and RunArgs: ErrOption for a value that is not correct, and ErrText when
// the tokens do not give the same text again.
var (
	ErrOption = internal.ErrOption
	ErrText   = internal.ErrText
)

// NewOptions gives the options to compare the tokenizers on a text file, with vocabSize
// tokens in each vocabulary.
//
// Example:
//
//	opt := tokens.NewOptions("../nanogpt/data/shakespeare/input.txt", 1000).
//		WithTransition(800).                // one-word tokens of SuperBPE
//		WithMaxBytes(500_000).              // use this part of the text
//		WithSave("shk", "../nanogpt/data")  // write the data sets shk_<tokenizer>
//	if err := tokens.Run(opt); err != nil {
//		return err
//	}
func NewOptions(input string, vocabSize int) Options {
	return internal.NewOptions(input, vocabSize)
}

// Run compares the tokenizers and writes a table to standard output.
//
// Example:
//
//	opt := tokens.NewOptions("../nanogpt/data/shakespeare/input.txt", 1000)
//	if err := tokens.Run(opt); err != nil {
//		return err
//	}
func Run(opt Options) error {
	return internal.Run(opt)
}

// RunArgs is Run for the command line: args are the options of the command tokens.
//
// Example:
//
//	args := []string{"--input=../nanogpt/data/shakespeare/input.txt", "--vocab_size=1000"}
//	if err := tokens.RunArgs(args); err != nil {
//		return err
//	}
func RunArgs(args []string) error {
	return internal.RunArgs(args)
}
