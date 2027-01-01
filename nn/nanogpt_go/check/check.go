// Package check is the "check" command: it compares the Go model with nanoGPT in PyTorch.
// The reference file comes from: python tools/export.py check --out <file>
package check

import (
	"context"

	"github.com/thebagchi/jexp/nn/nanogpt_go/check/internal"
	"github.com/thebagchi/jexp/nn/nanogpt_go/gpt"
)

// The errors of Run: ErrUsage for an empty list of files, ErrFormat for a file that is not a
// reference file, and ErrFailed when the results are different.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
var (
	ErrUsage  = internal.ErrUsage
	ErrFormat = internal.ErrFormat
	ErrFailed = internal.ErrFailed
)

// Options are the reference files and the writer of the result lines. Each With method gives
// a copy with other values.
//
// Revisions:
//   - 2027-01-01 00:10: initial creation
type Options = internal.Options

// NewOptions gives the options to compare the Go model with the reference files (paths), with
// the result lines on standard output. WithLog changes the writer.
//
// Example:
//
//	var log strings.Builder
//
//	opt := check.NewOptions("checks/check_bias.json", "checks/check_nobias.json").
//		WithLog(&log). // the result lines; nil for none
//		WithProgress(bar) // a progress.Func; nil for none
//	if err := check.Run(ctx, opt, gpt.NewExec()); err != nil {
//		return err
//	}
//
// Revisions:
//   - 2027-01-01 00:10: initial creation
//   - 2027-01-01 07:21: WithProgress in the example
func NewOptions(files ...string) Options {
	return internal.NewOptions(files...)
}

// Run compares the Go model with each reference file of opt and writes the result lines to
// the writer of opt. ex has the goroutines and the kernel set of the model. It stops before
// the next file when ctx ends. The error is then the cause of ctx (context.Cause).
//
// Example:
//
//	opt := check.NewOptions("checks/check_bias.json", "checks/check_nobias.json")
//	if err := check.Run(ctx, opt, gpt.NewExec()); err != nil {
//		return err
//	}
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
//   - 2026-12-28 12:00: the context (stop at the next step)
//   - 2027-01-01 00:10: the options (NewOptions); the files of the command line in RunArgs
func Run(ctx context.Context, opt Options, ex gpt.Exec) error {
	return internal.Run(ctx, opt, ex)
}

// RunArgs is Run for the command line: files are the paths of the reference files, and the
// result lines go to standard output.
//
// Example:
//
//	files := []string{"checks/check_bias.json", "checks/check_nobias.json"}
//	if err := check.RunArgs(ctx, files, gpt.NewExec()); err != nil {
//		return err
//	}
//
// Revisions:
//   - 2027-01-01 00:10: initial creation (the Run of the command line)
func RunArgs(ctx context.Context, files []string, ex gpt.Exec) error {
	return internal.RunArgs(ctx, files, ex)
}
