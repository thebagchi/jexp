// Package must stops a test or a benchmark at an error of the code under test, so that a
// test can use a function with an error result in an expression; Close closes a value at
// the end of the test. Only tests import it.
//
// Revisions:
//   - 2026-12-28 08:30: initial creation
//   - 2026-12-28 10:00: Close
package must

import (
	"io"
	"testing"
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
