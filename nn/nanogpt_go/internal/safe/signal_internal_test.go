package safe

import (
	"bytes"
	"context"
	"errors"
	"os"
	"syscall"
	"testing"
	"time"
)

// SignalWait is the longest wait for the context after a signal.
//
// Revisions:
//   - 2026-12-28 12:00: initial creation
const (
	SignalWait = 5 * time.Second
)

// TestSignals sends SIGINT to the test process: the context ends with a SignalError and
// the exit code 130. stop without a signal ends the context without a SignalError. The
// test does not run in parallel: each Signals of the process gets each signal.
//
// Revisions:
//   - 2026-12-28 12:00: initial creation
//
//nolint:paralleltest // a signal goes to each Signals of the process
func TestSignals(t *testing.T) {
	ctx, stop := Signals(t.Context())
	defer stop()

	Send(t, os.Interrupt)

	sig := WaitSignal(ctx, t)
	if code := sig.ExitCode(); code != ExitSignal+int(syscall.SIGINT) {
		t.Errorf("exit code %d, want 130", code)
	}

	quiet, stopQuiet := Signals(t.Context())
	stopQuiet()
	stopQuiet()

	if err := context.Cause(quiet); !errors.Is(err, context.Canceled) {
		t.Errorf("cause %v, want context.Canceled", err)
	}
}

// TestCommand sends SIGTERM to the test process while a command runs: Command gives the
// exit code 143.
//
// Revisions:
//   - 2026-12-28 12:00: initial creation
//
//nolint:paralleltest // a signal goes to each Signals of the process
func TestCommand(t *testing.T) {
	var out bytes.Buffer

	code := Command(&out, func(ctx context.Context) int {
		Send(t, syscall.SIGTERM)
		_ = WaitSignal(ctx, t)

		return 1
	})
	if code != ExitSignal+int(syscall.SIGTERM) {
		t.Errorf("exit code %d, want 143", code)
	}

	code = Command(&out, func(context.Context) int {
		return 3
	})
	if code != 3 {
		t.Errorf("exit code %d, want 3", code)
	}
}

// Send sends the signal sig to the test process.
//
// Revisions:
//   - 2026-12-28 12:00: initial creation
func Send(t *testing.T, sig os.Signal) {
	t.Helper()

	p, err := os.FindProcess(os.Getpid())
	if err != nil {
		t.Fatal(err)
	}

	if err := p.Signal(sig); err != nil {
		t.Fatal(err)
	}
}

// WaitSignal waits for the end of ctx and gives its cause, a SignalError.
//
// Revisions:
//   - 2026-12-28 12:00: initial creation
func WaitSignal(ctx context.Context, t *testing.T) SignalError {
	t.Helper()

	select {
	case <-ctx.Done():
	case <-time.After(SignalWait):
		t.Fatal("no end of the context after the signal")
	}

	sig, ok := errors.AsType[SignalError](context.Cause(ctx))
	if !ok {
		t.Fatalf("cause %v, want a SignalError", context.Cause(ctx))
	}

	return sig
}
