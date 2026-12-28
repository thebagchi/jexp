// Package must stops a test or a benchmark at an error of the code under test, so that a
// test can use a function with an error result in an expression. Only tests import it.
//
// Revisions:
//   - 2026-12-28 08:30: initial creation
package must

import (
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
