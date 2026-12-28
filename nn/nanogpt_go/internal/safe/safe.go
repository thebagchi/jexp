// Package safe handles panics and signals: a goroutine that does a part of a job gives its
// panic to the goroutine that waits for the job (Slot), a command writes a panic and its
// stack and ends with the exit code ExitPanic (Main), and a command stops at the next step
// after SIGINT or SIGTERM (Signals, Command).
//
// Revisions:
//   - 2026-12-28 11:00: initial creation
//   - 2026-12-28 12:00: Signals and Command
package safe

import (
	"errors"
	"fmt"
	"io"
	"runtime/debug"
	"sync/atomic"
)

// ExitPanic is the exit code of a command after a panic, as the exit code of the Go runtime
// for a panic that nobody recovers.
//
// Revisions:
//   - 2026-12-28 11:00: initial creation
const (
	ExitPanic = 2
)

// PanicError is a panic of a different goroutine: its value and the stack of that
// goroutine.
//
// Revisions:
//   - 2026-12-28 11:00: initial creation
type PanicError struct {
	value any
	stack []byte
}

// Error gives the value and the stack of the goroutine that panicked.
//
// Revisions:
//   - 2026-12-28 11:00: initial creation
func (p *PanicError) Error() string {
	return fmt.Sprintf("panic in a different goroutine: %v\n\n%s", p.value, p.stack)
}

// Unwrap gives the value of the panic if it is an error, else nil.
//
// Revisions:
//   - 2026-12-28 11:00: initial creation
func (p *PanicError) Unwrap() error {
	err, _ := p.value.(error)

	return err
}

// Value gives the value of the panic.
//
// Revisions:
//   - 2026-12-28 11:00: initial creation
func (p *PanicError) Value() any {
	return p.value
}

// Slot keeps the first panic of the goroutines of a job. The zero value is ready.
//
// Revisions:
//   - 2026-12-28 11:00: initial creation
type Slot struct {
	first atomic.Pointer[PanicError]
}

// Catch recovers the panic of the goroutine and keeps it if it is the first one. Call it
// only with defer, as the first defer of the goroutine (it then runs last).
//
// Example:
//
//	var slot safe.Slot
//
//	wg.Go(func() {
//		defer slot.Catch()
//		work()
//	})
//	wg.Wait()
//	slot.Raise()
//
// Revisions:
//   - 2026-12-28 11:00: initial creation
func (s *Slot) Catch() {
	if v := recover(); v != nil {
		s.Keep(v)
	}
}

// Keep keeps the panic value v and the stack of the goroutine if it is the first panic. A
// deferred function calls it after its own recover.
//
// Example:
//
//	defer func() {
//		if v := recover(); v != nil {
//			slot.Keep(v)
//			endJob()
//		}
//	}()
//
// Revisions:
//   - 2026-12-28 11:00: initial creation
func (s *Slot) Keep(v any) {
	s.first.CompareAndSwap(nil, &PanicError{value: v, stack: debug.Stack()})
}

// Raise panics with the first panic (a *PanicError) on the goroutine that calls it, and
// empties the slot; without a panic it does nothing.
//
// Example:
//
//	wg.Wait()
//	slot.Raise()
//
// Revisions:
//   - 2026-12-28 11:00: initial creation
func (s *Slot) Raise() {
	if p := s.first.Swap(nil); p != nil {
		panic(p)
	}
}

// Main calls run and gives its exit code. After a panic of run it writes the panic and the
// stack to errOut (Report) and gives ExitPanic. A command calls it in its internal.Run or
// internal.Main.
//
// Example:
//
//	func Main(errOut io.Writer, args []string) int {
//		return safe.Main(errOut, func() int {
//			return run(args)
//		})
//	}
//
// Revisions:
//   - 2026-12-28 11:00: initial creation
func Main(errOut io.Writer, run func() int) int {
	code := ExitPanic

	func() {
		defer Report(errOut)

		code = run()
	}()

	return code
}

// Report recovers a panic and writes its value and the stack to errOut; for a *PanicError,
// the stack of the goroutine that panicked and of the goroutine that waited. Call it only
// with defer.
//
// Revisions:
//   - 2026-12-28 11:00: initial creation
func Report(errOut io.Writer) {
	v := recover()
	if v == nil {
		return
	}

	var p *PanicError
	if err, ok := v.(error); ok && errors.As(err, &p) {
		_, _ = fmt.Fprintf(errOut, "panic: %v\n\n%s", p.value, p.stack)
		_, _ = fmt.Fprintf(errOut, "\nthe goroutine that waited:\n\n%s", debug.Stack())

		return
	}

	_, _ = fmt.Fprintf(errOut, "panic: %v\n\n%s", v, debug.Stack())
}
