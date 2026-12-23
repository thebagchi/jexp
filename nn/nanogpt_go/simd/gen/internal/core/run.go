package core

import (
	"bytes"
	"context"
	"fmt"
	"os/exec"
	"strings"
)

// MaxRetries is the number of times a compiler or assembler run is repeated after the
// functions that it rejected are removed.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
const (
	MaxRetries = 6
)

// FirstLine gives the first line of the text.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func FirstLine(s string) string {
	line, _, _ := strings.Cut(s, "\n")

	return line
}

// The go command, and its arguments that run the Go assembler.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
const (
	GoCommand = "go"
	GoTool    = "tool"
	GoAsm     = "asm"
)

// RunTool runs a command and gives its standard error.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func RunTool(ctx context.Context, name string, args ...string) (string, error) {
	cmd := exec.CommandContext(ctx, name, args...) //nolint:gosec // the tools of the generator

	var stderr bytes.Buffer

	cmd.Stderr = &stderr

	if err := cmd.Run(); err != nil {
		return stderr.String(), fmt.Errorf("%w: %s: %w", ErrTool, name, err)
	}

	return stderr.String(), nil
}

// RunOutput runs a command and gives its standard output.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func RunOutput(ctx context.Context, name string, args ...string) (string, error) {
	cmd := exec.CommandContext(ctx, name, args...) //nolint:gosec // the tools of the generator

	var stdout, stderr bytes.Buffer

	cmd.Stdout = &stdout
	cmd.Stderr = &stderr

	if err := cmd.Run(); err != nil {
		return stdout.String(), fmt.Errorf(
			"%w: %s: %w: %s", ErrTool, name, err, FirstLine(stderr.String()),
		)
	}

	return stdout.String(), nil
}
