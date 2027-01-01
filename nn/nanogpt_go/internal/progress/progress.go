// Package progress is the code of the progress values of the commands (package progress of
// nanogpt_go is its facade): the value, the Func, and the Reporter that calls a Func one call
// at a time and gives its panic as an error.
//
// No benchmark: a progress value is a few fields; the commands send one for each part of
// their work (a part of the text, an iteration, a file), not for each token.
//
// Revisions:
//   - 2027-01-01 07:21: initial creation
package progress

import (
	"errors"
	"fmt"
	"sync"
)

// The steps of the progress values: the commands, and the downloads of prepare, vocab and
// weights.
//
// Revisions:
//   - 2027-01-01 07:21: initial creation
const (
	StepBench    = "bench"
	StepCheck    = "check"
	StepDownload = "download"
	StepEncode   = "encode"
	StepGGUF     = "gguf"
	StepPrepare  = "prepare"
	StepSample   = "sample"
	StepTokens   = "tokens"
	StepTrain    = "train"
	StepWeights  = "weights"
)

// The units of Done and Total.
//
// Revisions:
//   - 2027-01-01 07:21: initial creation
const (
	UnitBytes        = "bytes"
	UnitFiles        = "files"
	UnitIterations   = "iterations"
	UnitMeasurements = "measurements"
	UnitSamples      = "samples"
	UnitSteps        = "steps"
	UnitTokenizers   = "tokenizers"
)

// ErrPanic is the error of a command when its progress function panics.
//
// Revisions:
//   - 2027-01-01 07:21: initial creation
var (
	ErrPanic = errors.New("the progress function panicked")
)

// Progress is how far a step of a command is: done of total units. total is 0 when the
// command does not know it (for example a text from standard input).
//
// Revisions:
//   - 2027-01-01 07:21: initial creation
type Progress struct {
	step, unit  string
	done, total int64
}

// Func is a function that gets the progress values of a command. The command calls it in
// its own goroutine, one call at a time; a slow function makes the command slow.
//
// Revisions:
//   - 2027-01-01 07:21: initial creation
type Func func(Progress)

// New gives the progress value of done of total units of a step.
//
// Revisions:
//   - 2027-01-01 07:21: initial creation
func New(step, unit string, done, total int64) Progress {
	return Progress{step: step, unit: unit, done: done, total: total}
}

// Step gives the name of the step, for example StepEncode.
//
// Revisions:
//   - 2027-01-01 07:21: initial creation
func (p Progress) Step() string {
	return p.step
}

// Unit gives the unit of Done and Total, for example UnitBytes.
//
// Revisions:
//   - 2027-01-01 07:21: initial creation
func (p Progress) Unit() string {
	return p.unit
}

// Done gives the number of units that are done.
//
// Revisions:
//   - 2027-01-01 07:21: initial creation
func (p Progress) Done() int64 {
	return p.done
}

// Total gives the number of units of the step; 0 when it is not known.
//
// Revisions:
//   - 2027-01-01 07:21: initial creation
func (p Progress) Total() int64 {
	return p.total
}

// Fraction gives Done / Total, at most 1; -1 when Total is not known.
//
// Revisions:
//   - 2027-01-01 07:21: initial creation
func (p Progress) Fraction() float64 {
	if p.total <= 0 {
		return -1
	}

	return min(1, max(0, float64(p.done)/float64(p.total)))
}

// String gives the value as text, for example "encode: 3 of 8 bytes".
//
// Revisions:
//   - 2027-01-01 07:21: initial creation
func (p Progress) String() string {
	if p.total <= 0 {
		return fmt.Sprintf("%s: %d %s", p.step, p.done, p.unit)
	}

	return fmt.Sprintf("%s: %d of %d %s", p.step, p.done, p.total, p.unit)
}

// Reporter sends the progress values of a command to its Func: one call at a time, also
// from several goroutines. After a panic of the Func it calls it no more, and each Send gives
// the error of the panic. A nil *Reporter sends nothing.
//
// Revisions:
//   - 2027-01-01 07:21: initial creation
type Reporter struct {
	mu  sync.Mutex
	f   Func
	err error
}

// NewReporter gives the Reporter of f; nil for a nil f.
//
// Revisions:
//   - 2027-01-01 07:21: initial creation
func NewReporter(f Func) *Reporter {
	if f == nil {
		return nil
	}

	return &Reporter{mu: sync.Mutex{}, f: f, err: nil}
}

// Send calls the Func with p. It gives an error that wraps ErrPanic if the Func panics now
// or panicked before.
//
// Revisions:
//   - 2027-01-01 07:21: initial creation
func (r *Reporter) Send(p Progress) error {
	if r == nil {
		return nil
	}

	r.mu.Lock()
	defer r.mu.Unlock()

	if r.err == nil {
		r.err = Call(r.f, p)
	}

	return r.err
}

// Call calls f with p and gives an error that wraps ErrPanic if f panics.
//
// Revisions:
//   - 2027-01-01 07:21: initial creation
func Call(f Func, p Progress) (err error) {
	defer func() {
		if v := recover(); v != nil {
			err = fmt.Errorf("%w: %v (%s)", ErrPanic, v, p)
		}
	}()

	f(p)

	return nil
}
