// Package internal is the code of the command gen: it reads the command line and runs
// the stages of the generator: x86 for the Intel intrinsics, arm for the macros of the
// NEON intrinsics, and asl for their Go equivalents.
//
// No benchmark: a tool of the developers, not a part of the models.
package internal

import (
	"context"
	"fmt"
	"io"

	"github.com/thebagchi/jexp/nn/nanogpt_go/internal/safe"
	"github.com/thebagchi/jexp/nn/nanogpt_go/simd/gen/internal/core"
)

// The exit codes: ExitOK when the generator succeeds, ExitError when it fails,
// ExitUsage for a wrong command line.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
const (
	ExitOK    = 0
	ExitError = 1
	ExitUsage = 2
)

// Run runs the generator with the arguments of the command line. SIGINT and SIGTERM end
// the context of Generate.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
//   - 2026-12-28 11:00: a panic gives ExitPanic (safe.Main)
//   - 2026-12-28 12:00: SIGINT and SIGTERM stop the generator (safe.Command)
func Run(errOut io.Writer, args []string) int {
	return safe.Command(errOut, func(ctx context.Context) int {
		o, err := core.ParseOptions(errOut, args)
		if err != nil {
			return ExitUsage
		}

		if err := Generate(ctx, errOut, o); err != nil {
			_, _ = fmt.Fprintln(errOut, err)

			return ExitError
		}

		return ExitOK
	})
}
