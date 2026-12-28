// Package must stops a test or a benchmark at an error of the code under test, so that a
// test can use a function with an error result in an expression; Close closes a value at
// the end of the test, Panic gives the panic of a function. Only tests import it.
//
// Revisions:
//   - 2026-12-28 08:30: initial creation
//   - 2026-12-28 10:00: Close
//   - 2026-12-28 11:00: Panic and Recovered
package must

import (
	"io"
	"testing"

	"github.com/thebagchi/jexp/nn/nanogpt_go/internal/safe"
)

// Result is the value and the error of a call, for Of.
//
// Revisions:
//   - 2026-12-28 08:30: initial creation
type Result[V any] struct {
	v   V
	err error
}

// Get keeps the value and the error of a call. Of gives the value, or stops the test at
// the error.
//
// Example:
//
//	loss := must.Get(m.Forward(x, y, 1, len(x))).Of(t)
//
// Revisions:
//   - 2026-12-28 08:30: initial creation
func Get[V any](v V, err error) Result[V] {
	return Result[V]{v: v, err: err}
}

// Of gives the value of r, or stops the test tb at the error of r.
//
// Example:
//
//	m := must.Get(gpt.New(cfg)).Of(b)
//
// Revisions:
//   - 2026-12-28 08:30: initial creation
func (r Result[V]) Of(tb testing.TB) V {
	tb.Helper()

	if r.err != nil {
		tb.Fatal(r.err)
	}

	return r.v
}

// OK stops the test tb at err, if err is not nil.
//
// Example:
//
//	must.OK(t, m.Backward(1))
//
// Revisions:
//   - 2026-12-28 08:30: initial creation
func OK(tb testing.TB, err error) {
	tb.Helper()

	if err != nil {
		tb.Fatal(err)
	}
}

// Close closes c at the end of the test tb (tb.Cleanup); the error of Close is ignored.
//
// Example:
//
//	m := must.Get(gpt.New(cfg)).Of(t)
//	must.Close(t, m)
//
// Revisions:
//   - 2026-12-28 10:00: initial creation
func Close(tb testing.TB, c io.Closer) {
	tb.Helper()
	tb.Cleanup(func() {
		_ = c.Close()
	})
}

// Panic calls fn and gives its panic, a *safe.PanicError (the panic of a different goroutine);
// it stops the test tb if fn does not panic so.
//
// Example:
//
//	p := must.Panic(t, func() { team.Run(n, 1, fn) })
//
// Revisions:
//   - 2026-12-28 11:00: initial creation
func Panic(tb testing.TB, fn func()) *safe.PanicError {
	tb.Helper()

	v := Recovered(fn)

	p, ok := v.(*safe.PanicError)
	if !ok {
		tb.Fatalf("panic %v (%T), want a *safe.PanicError", v, v)
	}

	return p
}

// Recovered calls fn and gives the value of its panic, or nil.
//
// Example:
//
//	if v := must.Recovered(func() { f(x) }); v != nil {
//		t.Errorf("panic %v", v)
//	}
//
// Revisions:
//   - 2026-12-28 11:00: initial creation
func Recovered(fn func()) any {
	var v any

	func() {
		defer func() {
			v = recover()
		}()

		fn()
	}()

	return v
}
