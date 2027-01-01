// Package progress is the progress values of the commands, for a progress bar: each command
// with a WithProgress option calls a Func with how far its step is (done of total units).
package progress

import (
	internal "github.com/thebagchi/jexp/nn/nanogpt_go/internal/progress"
)

// Progress is how far a step of a command is: Step, Unit, Done, Total (0 when not known),
// Fraction (-1 when Total is not known) and String.
//
// Example:
//
//	opt := encode.NewOptions("vocab/my_bytebpe.bin", "my_text.txt", "my_text.bin").
//		WithProgress(func(p progress.Progress) {
//			fmt.Printf("%s: %.0f%%\n", p.Step(), 100*p.Fraction()) // encode: 25%
//		})
//
// Revisions:
//   - 2027-01-01 07:21: initial creation
type Progress = internal.Progress

// Func is a function that gets the progress values of a command. The command calls it in
// its own goroutine, one call at a time; a slow function makes the command slow. When it
// panics, the command stops with an error that wraps ErrPanic.
//
// Revisions:
//   - 2027-01-01 07:21: initial creation
type Func = internal.Func

// The steps of the progress values: the commands, and the downloads of prepare, vocab and
// weights (StepDownload).
//
// Revisions:
//   - 2027-01-01 07:21: initial creation
const (
	StepBench    = internal.StepBench
	StepCheck    = internal.StepCheck
	StepDownload = internal.StepDownload
	StepEncode   = internal.StepEncode
	StepGGUF     = internal.StepGGUF
	StepPrepare  = internal.StepPrepare
	StepSample   = internal.StepSample
	StepTokens   = internal.StepTokens
	StepTrain    = internal.StepTrain
	StepWeights  = internal.StepWeights
)

// The units of Done and Total.
//
// Revisions:
//   - 2027-01-01 07:21: initial creation
const (
	UnitBytes        = internal.UnitBytes
	UnitFiles        = internal.UnitFiles
	UnitIterations   = internal.UnitIterations
	UnitMeasurements = internal.UnitMeasurements
	UnitSamples      = internal.UnitSamples
	UnitSteps        = internal.UnitSteps
	UnitTokenizers   = internal.UnitTokenizers
)

// ErrPanic is the error of a command when its progress function panics.
//
// Revisions:
//   - 2027-01-01 07:21: initial creation
var (
	ErrPanic = internal.ErrPanic
)
