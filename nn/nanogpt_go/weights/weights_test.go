package weights_test

import (
	"bytes"
	"context"
	"errors"
	"os"
	"path/filepath"
	"testing"

	"github.com/thebagchi/jexp/nn/nanogpt_go/internal/must"
	"github.com/thebagchi/jexp/nn/nanogpt_go/weights"
)

// The test checkpoint with biases and the prefix of torch.compile, and its model file of
// tools/export.py weights --ckpt.
//
// Revisions:
//   - 2026-12-30 14:57: initial creation
const (
	TestCkpt = "internal/testdata/ckpt_bias.pt"
	TestRef  = "internal/testdata/ckpt_bias.bin"
)

// TestRunArgs converts the test checkpoint through RunArgs and checks the bytes of the
// model file.
//
// Revisions:
//   - 2026-12-30 14:57: initial creation
func TestRunArgs(t *testing.T) {
	t.Parallel()

	out := filepath.Join(t.TempDir(), "ckpt.bin")
	must.OK(t, weights.RunArgs(context.Background(), []string{
		"--ckpt=" + TestCkpt,
		"--out=" + out,
	}))

	var (
		got  = must.Get(os.ReadFile(out)).Of(t)
		want = must.Get(os.ReadFile(TestRef)).Of(t)
	)

	if !bytes.Equal(got, want) {
		t.Error("the model file is not the one of tools/export.py")
	}
}

// TestRun checks Run with the Go API, and ErrOption and ErrFormat.
//
// Revisions:
//   - 2026-12-30 14:57: initial creation
func TestRun(t *testing.T) {
	t.Parallel()

	var (
		dir = t.TempDir()
		out = filepath.Join(dir, "ckpt.bin")
		opt = weights.NewOptions(out).WithCheckpoint(TestCkpt).WithLog(nil)
	)

	must.OK(t, weights.Run(context.Background(), opt))

	if err := weights.Run(context.Background(), opt.WithGPT2("gpt2")); !errors.Is(err,
		weights.ErrOption) {
		t.Errorf("two sources: %v, want ErrOption", err)
	}

	if err := weights.Run(context.Background(), opt.WithCheckpoint(TestRef)); !errors.Is(err,
		weights.ErrFormat) {
		t.Errorf("not a checkpoint: %v, want ErrFormat", err)
	}
}
