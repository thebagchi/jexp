// Package tokens is the "tokens" command: it trains each kind of tokenizer on the same text,
// with the same number of tokens, and compares them.
package tokens

import (
	"context"

	"github.com/thebagchi/jexp/nn/nanogpt_go/gpt"
	"github.com/thebagchi/jexp/nn/nanogpt_go/tokens/internal"
)

// Options are the settings of the comparison. Each With method gives a copy with other
// values.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
//   - 2027-01-01 00:10: the writer of the table (WithLog)
type Options = internal.Options

// The errors of Run and RunArgs: ErrOption for a value that is not correct, and ErrText when
// the tokens do not give the same text again.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
var (
	ErrOption = internal.ErrOption
	ErrText   = internal.ErrText
)

// NewOptions gives the options to compare the tokenizers on a text file, with vocabSize
// tokens in each vocabulary, and the table on standard output (WithLog changes the writer).
//
// Example:
//
//	opt := tokens.NewOptions("../nanogpt/data/shakespeare/input.txt", 1000).
//		WithTransition(800).                     // one-word tokens of SuperBPE
//		WithMaxBytes(500_000).                   // use this part of the text
//		WithThreads(4).                          // goroutines of the training
//		WithKinds("bytebpe", "superbpe").        // only these tokenizers
//		WithSpecials(tokenizer.FamilyNanogptGo). // <|bos|> and the chat tokens
//		WithSave("shk", "../nanogpt/data").      // the data sets shk_<tokenizer>
//		WithLog(&log).                           // the table; nil for none
//		WithProgress(bar)                        // a progress.Func; nil for none
//	if err := tokens.Run(ctx, opt); err != nil {
//		return err
//	}
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
//   - 2026-12-18 00:17: Add SuperBPE and the GPT-4 and Qwen split rules
//   - 2026-12-21 22:50: train the unigram tokenizer on several cores
//   - 2026-12-31 23:46: WithKinds and WithSpecials in the example
//   - 2027-01-01 00:10: WithLog in the example
//   - 2027-01-01 07:21: WithProgress in the example
func NewOptions(input string, vocabSize int) Options {
	return internal.NewOptions(input, vocabSize)
}

// Run compares the tokenizers and writes a table to standard output. It stops before the
// next tokenizer when ctx ends. The error is then the cause of ctx (context.Cause).
//
// Example:
//
//	opt := tokens.NewOptions("../nanogpt/data/shakespeare/input.txt", 1000)
//	if err := tokens.Run(ctx, opt); err != nil {
//		return err
//	}
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
//   - 2026-12-28 12:00: the context (stop at the next step)
func Run(ctx context.Context, opt Options) error {
	return internal.Run(ctx, opt)
}

// RunArgs is Run for the command line: args are the options of the command tokens, and ex
// has the number of goroutines. It stops as Run when ctx ends. The error is then the cause
// of ctx (context.Cause).
//
// Example:
//
//	args := []string{"--input=../nanogpt/data/shakespeare/input.txt", "--vocab_size=1000"}
//	if err := tokens.RunArgs(ctx, args, gpt.NewExec().WithThreads(4)); err != nil {
//		return err
//	}
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
//   - 2026-12-21 22:50: train the unigram tokenizer on several cores
//   - 2026-12-28 12:00: the context (stop at the next step)
func RunArgs(ctx context.Context, args []string, ex gpt.Exec) error {
	return internal.RunArgs(ctx, args, ex)
}
