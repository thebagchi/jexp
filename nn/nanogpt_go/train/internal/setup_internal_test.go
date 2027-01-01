package internal

import (
	"context"
	"encoding/binary"
	"errors"
	"io"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"testing"

	"github.com/thebagchi/jexp/nn/nanogpt_go/data"
	"github.com/thebagchi/jexp/nn/nanogpt_go/gpt"
	"github.com/thebagchi/jexp/nn/nanogpt_go/internal/progress"
	"github.com/thebagchi/jexp/nn/nanogpt_go/internal/sysmem"
)

// The model of TestSetupMemory: a small model with the GPT-2 vocabulary (no vocabulary
// file), the tokens of each token file, and a batch size so large that the estimate (about
// 400 GB for the logits alone) is more than the memory of any test computer.
//
// Revisions:
//   - 2026-12-29 22:00: initial creation
const (
	MemBlock     = 8
	MemEmbd      = 64
	MemTokens    = 1000
	MemHugeBatch = 1 << 18
)

// MemOptions gives the settings of TestSetupMemory: the data set "mem" in a temporary data
// root, with a train.bin and a val.bin of MemTokens tokens, out_dir in a temporary
// directory, and batch_size batch.
//
// Revisions:
//   - 2026-12-29 22:00: initial creation
func MemOptions(t *testing.T, batch int) Options {
	t.Helper()

	var (
		root = t.TempDir()
		dir  = filepath.Join(root, "mem")
		raw  []byte
	)

	for i := range MemTokens {
		raw = binary.LittleEndian.AppendUint16(raw, uint16(i))
	}

	if err := os.MkdirAll(dir, DirMode); err != nil {
		t.Fatal(err)
	}

	for _, name := range []string{"train.bin", "val.bin"} {
		if err := os.WriteFile(filepath.Join(dir, name), raw, 0o600); err != nil {
			t.Fatal(err)
		}
	}

	s := Defaults()
	s.dataRoot, s.dataset, s.outDir = root, "mem", t.TempDir()
	s.nLayer, s.nHead, s.nEmbd = 1, 1, MemEmbd
	s.blockSize, s.batchSize, s.gradientAccumulationSteps = MemBlock, batch, 1

	return s
}

// TestSetupMemory checks the memory check of Setup: a batch too large for the memory stops
// Run with an error that wraps sysmem.ErrMemory and names the settings; a batch of 1 fits.
// The check needs /proc/meminfo (Linux) or hw.memsize (macOS); elsewhere the test skips.
//
// Revisions:
//   - 2026-12-29 22:00: initial creation
func TestSetupMemory(t *testing.T) {
	t.Parallel()

	if _, ok := sysmem.Available(); !ok {
		t.Skip("this system does not give the size of the memory")
	}

	err := Run(context.Background(), MemOptions(t, MemHugeBatch), gpt.NewExec())
	if !errors.Is(err, sysmem.ErrMemory) {
		t.Fatalf("batch_size %d: %v, want ErrMemory", MemHugeBatch, err)
	}

	if !strings.Contains(err.Error(), "batch_size") {
		t.Errorf("the error %q does not name batch_size", err)
	}

	tr := &Trainer{
		s:          MemOptions(t, 1),
		m:          nil,
		splits:     [NumSplits]*data.Tokens{},
		rng:        nil,
		bos:        0,
		packer:     nil,
		x:          nil,
		y:          nil,
		ex:         nil,
		ey:         nil,
		tokenBytes: nil,
		iterNum:    0,
		bestVal:    StartBestVal,
		out:        io.Discard,
		rep:        nil,
		err:        nil,
	}

	t.Cleanup(func() {
		_ = tr.Close()
	})

	if err := tr.Setup(gpt.NewExec()); err != nil {
		t.Errorf("batch_size 1: %v", err)
	}
}

// TestRunLog trains a small model for 2 iterations with a writer of the log: the log must
// have the size of the model and the line of each iteration, WithLog(nil) must give a run
// without a log, and options without NewOptions must give ErrValue.
//
// Revisions:
//   - 2027-01-01 00:10: initial creation
func TestRunLog(t *testing.T) {
	t.Parallel()

	var (
		s   = MemOptions(t, 1)
		log strings.Builder
	)

	s.maxIters, s.evalIters, s.lRDecayIters, s.warmupIters = 2, 1, 2, 0

	if err := Run(t.Context(), s.WithLog(&log), gpt.NewExec()); err != nil {
		t.Fatal(err)
	}

	for _, want := range []string{"number of parameters", "iter 1:"} {
		if !strings.Contains(log.String(), want) {
			t.Errorf("log %q has no %q", log.String(), want)
		}
	}

	if err := Run(t.Context(), s.WithLog(nil), gpt.NewExec()); err != nil {
		t.Errorf("WithLog(nil): %v", err)
	}

	var zero Options

	if err := Run(t.Context(), zero, gpt.NewExec()); !errors.Is(err, ErrValue) {
		t.Errorf("Run of the zero Options: %v, want ErrValue", err)
	}
}

// TestRunProgress trains a small model for the iterations 0 to 2 with a progress function:
// the values must be 1, 2 and 3 of 3 iterations. A function that panics must give ErrPanic.
//
// Revisions:
//   - 2027-01-01 07:21: initial creation
func TestRunProgress(t *testing.T) {
	t.Parallel()

	var (
		s   = MemOptions(t, 1).WithLog(nil)
		got []string
	)

	s.maxIters, s.evalIters, s.lRDecayIters, s.warmupIters = 2, 1, 2, 0

	err := Run(t.Context(), s.WithProgress(func(p progress.Progress) {
		got = append(got, p.String())
	}), gpt.NewExec())
	if err != nil {
		t.Fatal(err)
	}

	want := []string{
		"train: 1 of 3 iterations",
		"train: 2 of 3 iterations",
		"train: 3 of 3 iterations",
	}
	if !slices.Equal(got, want) {
		t.Errorf("got %q, want %q", got, want)
	}

	err = Run(t.Context(), s.WithProgress(func(progress.Progress) {
		panic("a bad progress function")
	}), gpt.NewExec())
	if !errors.Is(err, progress.ErrPanic) {
		t.Errorf("panic: %v, want ErrPanic", err)
	}
}
