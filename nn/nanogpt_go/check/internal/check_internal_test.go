package internal

import (
	"errors"
	"io"
	"slices"
	"strings"
	"testing"

	"github.com/thebagchi/jexp/nn/nanogpt_go/gpt"
	"github.com/thebagchi/jexp/nn/nanogpt_go/internal/must"
	"github.com/thebagchi/jexp/nn/nanogpt_go/internal/progress"
)

// TestReferenceFiles compares the Go model with the PyTorch results of each reference file.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func TestReferenceFiles(t *testing.T) {
	t.Parallel()

	for _, name := range []string{"check_bias.json", "check_nobias.json"} {
		c := &Checker{out: io.Discard, err: nil, failed: 0, ex: gpt.NewExec()}

		if err := c.RunFile("../../checks/" + name); err != nil {
			t.Fatal(err)
		}

		if c.failed != 0 {
			t.Errorf("%s: %d comparisons failed", name, c.failed)
		}
	}
}

// TestParseDataErrors checks that a text that is not a reference file gives ErrFormat.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func TestParseDataErrors(t *testing.T) {
	t.Parallel()

	for _, text := range []string{
		"not JSON",
		"{}",
		`{"format": "other", "version": 2}`,
		`{"format": "nanogpt_go check", "version": 1}`,
		`{"format": "nanogpt_go check", "version": 2, "block_size": "64"}`,
	} {
		if _, err := ParseData([]byte(text)); !errors.Is(err, ErrFormat) {
			t.Errorf("%s: err %v, want %v", text, err, ErrFormat)
		}
	}
}

// TestRunStop checks that Run gives the cause of an ended context before the first file.
//
// Revisions:
//   - 2026-12-28 12:00: initial creation
//   - 2027-01-01 00:10: the options
func TestRunStop(t *testing.T) {
	t.Parallel()

	err := Run(must.Canceled(t), NewOptions("no such file"), gpt.NewExec())
	if !errors.Is(err, must.ErrStop) {
		t.Errorf("error %v, want must.ErrStop", err)
	}
}

// TestRunLog runs the command with a writer of the result lines: the lines must be in the
// writer, and no files or options without NewOptions must give ErrUsage.
//
// Revisions:
//   - 2027-01-01 00:10: initial creation
//   - 2027-01-01 07:21: prog in the options without NewOptions
func TestRunLog(t *testing.T) {
	t.Parallel()

	var log strings.Builder

	opt := NewOptions("../../checks/check_bias.json").WithLog(&log)
	must.OK(t, Run(t.Context(), opt, gpt.NewExec()))

	if !strings.HasSuffix(log.String(), "check: all comparisons passed\n") {
		t.Errorf("log %q has no last line", log.String())
	}

	for _, opt := range []Options{NewOptions(), {files: []string{"x"}, log: nil, prog: nil}} {
		if err := Run(t.Context(), opt, gpt.NewExec()); !errors.Is(err, ErrUsage) {
			t.Errorf("%+v: %v, want ErrUsage", opt, err)
		}
	}
}

// TestRunProgress compares two reference files with a progress function: the values must be
// 1 and 2 of 2 files. A function that panics must give ErrPanic.
//
// Revisions:
//   - 2027-01-01 07:21: initial creation
func TestRunProgress(t *testing.T) {
	t.Parallel()

	var (
		opt = NewOptions("../../checks/check_bias.json", "../../checks/check_nobias.json").
			WithLog(nil)
		got []string
	)

	must.OK(t, Run(t.Context(), opt.WithProgress(func(p progress.Progress) {
		got = append(got, p.String())
	}), gpt.NewExec()))

	want := []string{"check: 1 of 2 files", "check: 2 of 2 files"}
	if !slices.Equal(got, want) {
		t.Errorf("got %q, want %q", got, want)
	}

	err := Run(t.Context(), opt.WithProgress(func(progress.Progress) {
		panic("a bad progress function")
	}), gpt.NewExec())
	if !errors.Is(err, progress.ErrPanic) {
		t.Errorf("panic: %v, want ErrPanic", err)
	}
}
