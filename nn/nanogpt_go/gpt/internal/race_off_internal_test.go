//go:build !race

package internal

// RaceEnabled is true when the tests run with the race detector (go test -race).
//
// Revisions:
//   - 2026-12-28 00:30: initial creation
const (
	RaceEnabled = false
)
