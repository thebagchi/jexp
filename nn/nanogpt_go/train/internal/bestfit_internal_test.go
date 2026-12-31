package internal

import (
	"context"
	"encoding/binary"
	"errors"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/thebagchi/jexp/nn/nanogpt_go/gpt"
	"github.com/thebagchi/jexp/nn/nanogpt_go/internal/must"
)

// The start token of the documents of TestBestFit (<|endoftext|> of GPT-2: the data set has
// no vocabulary file) and the length of the longest document.
//
// Revisions:
//   - 2026-12-31 17:57: initial creation
const (
	FitBOS    = 50256
	FitMaxDoc = 13
)

// FitOptions gives the settings of MemOptions with bos_bestfit, and token files of documents
// of 1 to FitMaxDoc tokens that start with the token start.
//
// Revisions:
//   - 2026-12-31 17:57: initial creation
func FitOptions(t *testing.T, start uint16) Options {
	t.Helper()

	var (
		s   = MemOptions(t, 2).WithBestFit()
		ids []uint16
		raw []byte
	)

	for doc := 0; len(ids) < MemTokens; doc++ {
		ids = append(ids, start)
		for j := range doc % FitMaxDoc {
			ids = append(ids, uint16(2+(doc+j)%MemTokens))
		}
	}

	for _, id := range ids[:MemTokens] {
		raw = binary.LittleEndian.AppendUint16(raw, id)
	}

	for _, name := range []string{"train.bin", "val.bin"} {
		must.OK(t, os.WriteFile(filepath.Join(s.dataRoot, s.dataset, name), raw, 0o600))
	}

	s.maxIters, s.evalInterval, s.evalIters, s.logInterval = 2, 2, 2, 1

	return s
}

// FitTrainer gives a Trainer with the settings s that writes its log to out.
//
// Revisions:
//   - 2026-12-31 17:57: initial creation
func FitTrainer(t *testing.T, s Options, out *strings.Builder) *Trainer {
	t.Helper()

	tr := SizeTrainer(s, out)

	t.Cleanup(func() {
		_ = tr.Close()
	})

	return tr
}

// TestBestFit trains with bos_bestfit: each row of a training batch starts with the start
// token and y is x moved by one token; the log names the start token and the cut tokens.
//
// Revisions:
//   - 2026-12-31 17:57: initial creation
func TestBestFit(t *testing.T) {
	t.Parallel()

	var (
		out strings.Builder
		tr  = FitTrainer(t, FitOptions(t, FitBOS), &out)
		n   = MemBlock
	)

	must.OK(t, tr.Setup(gpt.NewExec()))

	for range 5 {
		must.OK(t, tr.TrainBatch())

		for r := range len(tr.x) / n {
			x, y := tr.x[r*n:(r+1)*n], tr.y[r*n:(r+1)*n]
			if x[0] != FitBOS || y[0] != x[1] {
				t.Fatalf("row %d: x %v, y %v", r, x, y)
			}
		}
	}

	must.OK(t, tr.Loop(context.Background()))

	for _, line := range []string{"start with token 50256", "of the training are cut off"} {
		if !strings.Contains(out.String(), line) {
			t.Errorf("the log has no %q:\n%s", line, out.String())
		}
	}
}

// TestBestFitNoStart checks that bos_bestfit stops Setup with ErrSetting when the token files
// have no start token.
//
// Revisions:
//   - 2026-12-31 17:57: initial creation
func TestBestFitNoStart(t *testing.T) {
	t.Parallel()

	var (
		out strings.Builder
		tr  = FitTrainer(t, FitOptions(t, 1), &out)
	)

	if err := tr.Setup(gpt.NewExec()); !errors.Is(err, ErrSetting) {
		t.Errorf("no start token: %v, want ErrSetting", err)
	}
}
