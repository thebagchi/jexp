package internal

import "errors"

// ErrValue is the error for a global option with a bad value.
var (
	ErrValue = errors.New("bad value")
)
