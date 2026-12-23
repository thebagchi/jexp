package internal

import "errors"

// ErrValue is the error for a global option with a bad value.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
var (
	ErrValue = errors.New("bad value")
)
