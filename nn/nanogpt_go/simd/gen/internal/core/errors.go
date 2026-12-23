package core

import (
	"errors"
)

// The errors of the generator: ErrNoData for an empty data file, ErrTool for an external
// tool that failed, ErrUsage for a wrong command line, ErrPseudo for pseudocode that the
// translator cannot read, ErrMissing for a tool that is not installed, ErrChecksum for a
// download whose SHA-256 is wrong, ErrAsl for ASL that the parser does not take, ErrAslGo
// for an ASL operation that has no Go translation, ErrBadData for a downloaded data file
// that is not JSON, ErrNoModule when no folder above the current one has a go.mod file.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
//   - 2026-12-17 21:47: Use one module: github.com/thebagchi/jexp
var (
	ErrAsl      = errors.New("asl")
	ErrAslGo    = errors.New("asl to go")
	ErrBadData  = errors.New("bad data file")
	ErrChecksum = errors.New("wrong checksum")
	ErrMissing  = errors.New("missing tool")
	ErrNoData   = errors.New("no data")
	ErrNoModule = errors.New("no go.mod file")
	ErrPseudo   = errors.New("pseudocode")
	ErrTool     = errors.New("tool failed")
	ErrUsage    = errors.New("bad usage")
)
