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

// Run compares the Go model with each reference file and writes the results to standard
// output. files are the paths of the files. ex has the goroutines and the kernel set of
// the model. It stops before the next file when ctx ends. The error is then the cause of
// ctx (context.Cause).
//
// Example:
//
//	files := []string{"checks/check_bias.json", "checks/check_nobias.json"}
//	if err := check.Run(ctx, files, gpt.NewExec()); err != nil {
//		return err
//	}
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
//   - 2026-12-28 12:00: the context (stop at the next step)
func Run(ctx context.Context, files []string, ex gpt.Exec) error {
	return internal.Run(ctx, files, ex)
}
