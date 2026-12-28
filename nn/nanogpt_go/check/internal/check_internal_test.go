package internal

import (
	"errors"
	"io"
	"testing"

	"github.com/thebagchi/jexp/nn/nanogpt_go/gpt"
	"github.com/thebagchi/jexp/nn/nanogpt_go/internal/must"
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
func TestRunStop(t *testing.T) {
	t.Parallel()

	err := Run(must.Canceled(t), []string{"no such file"}, gpt.NewExec())
	if !errors.Is(err, must.ErrStop) {
		t.Errorf("error %v, want must.ErrStop", err)
	}
}
