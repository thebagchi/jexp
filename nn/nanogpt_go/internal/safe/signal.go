package safe

import (
	"context"
	"errors"
	"fmt"
	"io"
	"os"
	"os/signal"
	"sync"
	"syscall"
)

// ExitSignal is the base of the exit code after a signal: 128 + the number of the signal,
// as a shell gives it (130 for SIGINT, 143 for SIGTERM).
//
// Revisions:
//   - 2026-12-28 12:00: initial creation
const (
	ExitSignal = 128
)

// SignalError is the cause of the context of Signals after a signal.
//
// Revisions:
//   - 2026-12-28 12:00: initial creation
type SignalError struct {
	sig os.Signal
}

// Error gives the name of the signal.
//
// Revisions:
//   - 2026-12-28 12:00: initial creation
func (e SignalError) Error() string {
	return fmt.Sprintf("stopped by the signal %q", e.sig)
}

// ExitCode gives ExitSignal + the number of the signal.
//
// Revisions:
//   - 2026-12-28 12:00: initial creation
func (e SignalError) ExitCode() int {
	if s, ok := e.sig.(syscall.Signal); ok {
		return ExitSignal + int(s)
	}

	return ExitSignal
}

// Signals gives a context that ends at the first SIGINT or SIGTERM, with a SignalError as
// its cause (context.Cause). After that signal the program has the default handling of the
// signals again, so a second signal ends it at once. stop ends the context and the
// handling; call it when the work is done.
//
// Example:
//
//	ctx, stop := safe.Signals(context.Background())
//	defer stop()
//
//	err := train(ctx) // stops at the next step after Ctrl-C
//
// Revisions:
//   - 2026-12-28 12:00: initial creation
func Signals(parent context.Context) (context.Context, func()) {
	var (
		ctx, cancel = context.WithCancelCause(parent)
		ch          = make(chan os.Signal, 1)
		done        = make(chan struct{})
	)

	signal.Notify(ch, os.Interrupt, syscall.SIGTERM)

	go func() {
		select {
		case s := <-ch:
			signal.Stop(ch)
			cancel(SignalError{sig: s})
		case <-done:
		}
	}()

	stop := sync.OnceFunc(func() {
		signal.Stop(ch)
		close(done)
		cancel(nil)
	})

	return ctx, stop
}

// Command is Main for a command that stops on SIGINT and SIGTERM: run gets the context of
// Signals. After a signal the exit code is that of the signal (SignalError.ExitCode).
//
// Example:
//
//	func Run(errOut io.Writer, args []string) int {
//		return safe.Command(errOut, func(ctx context.Context) int {
//			return Dispatch(ctx, errOut, args)
//		})
//	}
//
// Revisions:
//   - 2026-12-28 12:00: initial creation
func Command(errOut io.Writer, run func(ctx context.Context) int) int {
	ctx, stop := Signals(context.Background())
	defer stop()

	code := Main(errOut, func() int {
		return run(ctx)
	})

	if sig, ok := errors.AsType[SignalError](context.Cause(ctx)); ok {
		return sig.ExitCode()
	}

	return code
}
