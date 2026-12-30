package internal

import (
	"bytes"
	"context"
	"crypto/sha256"
	"encoding/hex"
	"errors"
	"io"
	"os"
	"path/filepath"
	"strings"
	"testing"
	"time"

	"github.com/thebagchi/jexp/nn/nanogpt_go/gpt"
	"github.com/thebagchi/jexp/nn/nanogpt_go/internal/must"
)

// The environment variables of the tests with large files: a ckpt.pt and its model file of
// tools/export.py weights --ckpt; the cache of the GPT-2 download and the model file of
// tools/export.py weights --gpt2 gpt2.
//
// Revisions:
//   - 2026-12-30 14:57: initial creation
const (
	EnvCkpt      = "NANOGPT_WEIGHTS_CKPT"
	EnvCkptRef   = "NANOGPT_WEIGHTS_CKPT_REF"
	EnvGPT2Cache = "NANOGPT_WEIGHTS_GPT2_CACHE"
	EnvGPT2Ref   = "NANOGPT_WEIGHTS_GPT2_REF"
)

// TestParseOptions checks the flags of a GPT-2 and of a checkpoint conversion.
//
// Revisions:
//   - 2026-12-30 14:57: initial creation
func TestParseOptions(t *testing.T) {
	t.Parallel()

	opt := must.Get(ParseOptions([]string{"--gpt2=gpt2-xl", "--out=a.bin", "--cache=c"})).Of(t)
	if opt.gpt2 != "gpt2-xl" || opt.out != "a.bin" || opt.cache != "c" || opt.ckpt != "" {
		t.Errorf("options %+v", opt)
	}

	if opt := must.Get(ParseOptions([]string{"--ckpt=x.pt", "--out=b"})).Of(t); opt.ckpt !=
		"x.pt" || opt.cache != DefaultCache() || Validate(&opt) != nil {
		t.Errorf("options %+v", opt)
	}
}

// TestParseOptionsErrors checks ErrOption for no output, no source, two sources, an unknown
// GPT-2 name, no cache and an argument after the flags, and the error of an unknown flag.
//
// Revisions:
//   - 2026-12-30 14:57: initial creation
func TestParseOptionsErrors(t *testing.T) {
	t.Parallel()

	for _, args := range [][]string{
		{"--gpt2=gpt2"},
		{"--out=a"},
		{"--out=a", "--gpt2=gpt2", "--ckpt=b"},
		{"--out=a", "--gpt2=gpt3"},
		{"--out=a", "--gpt2=gpt2", "--cache="},
		{"--out=a", "--ckpt=b", "c"},
	} {
		if err := RunArgs(context.Background(), args); !errors.Is(err, ErrOption) {
			t.Errorf("%q: %v, want ErrOption", args, err)
		}
	}

	if err := RunArgs(context.Background(), []string{"--size=1"}); err == nil ||
		!strings.Contains(err.Error(), "size") {
		t.Errorf("unknown flag: %v", err)
	}
}

// TestGPT2Models checks the names and the number of parameters of the GPT-2 models, as
// nanoGPT gives them without lm_head.
//
// Revisions:
//   - 2026-12-30 14:57: initial creation
func TestGPT2Models(t *testing.T) {
	t.Parallel()

	for name, want := range map[string]int{
		"gpt2":        124_439_808,
		"gpt2-medium": 354_823_168,
		"gpt2-large":  774_030_080,
		"gpt2-xl":     1_557_611_200,
	} {
		m, ok := GPT2ModelOf(name)
		if !ok {
			t.Fatalf("no model %s", name)
		}

		if n := gpt.ParamCount(m.Config()); n != want {
			t.Errorf("%s: %d parameters, want %d", name, n, want)
		}

		if len(m.commit) != 40 || len(m.sum) != 64 {
			t.Errorf("%s: revision %q, sum %q", name, m.commit, m.sum)
		}
	}

	if _, ok := GPT2ModelOf("gpt2-small"); ok {
		t.Error("gpt2-small is a model")
	}
}

// TestCommas checks Commas against {n:,} of Python.
//
// Revisions:
//   - 2026-12-30 14:57: initial creation
func TestCommas(t *testing.T) {
	t.Parallel()

	for n, want := range map[int]string{
		0:           "0",
		999:         "999",
		1000:        "1,000",
		-1234:       "-1,234",
		-123456:     "-123,456",
		124_439_808: "124,439,808",
	} {
		if got := Commas(n); got != want {
			t.Errorf("Commas(%d) = %q, want %q", n, got, want)
		}
	}
}

// TestRunCheckpointLog checks the summary of a float16 checkpoint: the conversion to
// float32, then the parameters and the information of the model file.
//
// Revisions:
//   - 2026-12-30 14:57: initial creation
func TestRunCheckpointLog(t *testing.T) {
	t.Parallel()

	var (
		log bytes.Buffer
		out = filepath.Join(t.TempDir(), "half.bin")
		opt = NewOptions(out).WithCheckpoint(CkptPath("half")).WithLog(&log)
	)

	must.OK(t, Run(context.Background(), opt))

	want := "converted the F16 tensors to float32\nwrote " + out + ": 1,912 parameters, " +
		"dataset 'shakespeare', iter 7, best val loss 3.2500\n"
	if log.String() != want {
		t.Errorf("log %q, want %q", log.String(), want)
	}

	if err := Run(must.Canceled(t), opt); !errors.Is(err, must.ErrStop) {
		t.Errorf("canceled: %v", err)
	}
}

// TestEnvCheckpoint converts the ckpt.pt of $NANOGPT_WEIGHTS_CKPT and checks that the model
// file is $NANOGPT_WEIGHTS_CKPT_REF (of tools/export.py weights --ckpt), by SHA-256. It logs
// the time and the peak memory of the process. It skips without the variables.
//
// Revisions:
//   - 2026-12-30 14:57: initial creation
func TestEnvCheckpoint(t *testing.T) { //nolint:paralleltest // the peak memory of the process
	var (
		ckpt = os.Getenv(EnvCkpt)
		ref  = os.Getenv(EnvCkptRef)
	)

	if ckpt == "" || ref == "" {
		t.Skipf("set %s and %s", EnvCkpt, EnvCkptRef)
	}

	out := filepath.Join(t.TempDir(), "ckpt.bin")
	RunAndCompare(t, NewOptions(out).WithCheckpoint(ckpt), ref)
}

// TestEnvGPT2 downloads gpt2 (124M) into $NANOGPT_WEIGHTS_GPT2_CACHE, converts it and checks
// that the model file is $NANOGPT_WEIGHTS_GPT2_REF (of tools/export.py weights --gpt2 gpt2),
// by SHA-256. It logs the time and the peak memory of the process. It skips without the
// variables.
//
// Revisions:
//   - 2026-12-30 14:57: initial creation
func TestEnvGPT2(t *testing.T) { //nolint:paralleltest // the peak memory of the process
	var (
		cache = os.Getenv(EnvGPT2Cache)
		ref   = os.Getenv(EnvGPT2Ref)
	)

	if cache == "" || ref == "" {
		t.Skipf("set %s and %s", EnvGPT2Cache, EnvGPT2Ref)
	}

	out := filepath.Join(t.TempDir(), "gpt2.bin")
	RunAndCompare(t, NewOptions(out).WithGPT2("gpt2").WithCache(cache), ref)
}

// RunAndCompare runs opt, logs the time and the peak memory (VmHWM) of the process, and
// checks that the SHA-256 of the output is the one of the file ref.
//
// No benchmark: a test helper.
//
// Revisions:
//   - 2026-12-30 14:57: initial creation
func RunAndCompare(t *testing.T, opt Options, ref string) {
	t.Helper()

	var (
		log   bytes.Buffer
		start = time.Now()
	)

	must.OK(t, Run(context.Background(), opt.WithLog(&log)))
	t.Logf("%s%v, %s", log.String(), time.Since(start).Round(time.Millisecond), PeakMemory(t))

	got, want := FileSHA256(t, opt.out), FileSHA256(t, ref)
	if got != want {
		t.Fatalf("SHA-256 of %s is %s, of %s is %s", opt.out, got, ref, want)
	}

	t.Logf("same SHA-256 as %s: %s", ref, got)
}

// FileSHA256 gives the SHA-256 of the file path, in hex.
//
// No benchmark: a test helper.
//
// Revisions:
//   - 2026-12-30 14:57: initial creation
func FileSHA256(tb testing.TB, path string) string {
	tb.Helper()

	f := must.Get(os.Open(path)).Of(tb) //nolint:gosec // a file of the test
	must.Close(tb, f)

	h := sha256.New()
	must.Get(io.Copy(h, f)).Of(tb)

	return hex.EncodeToString(h.Sum(nil))
}

// PeakMemory gives the VmHWM line of /proc/self/status, or a note without it.
//
// No benchmark: a test helper.
//
// Revisions:
//   - 2026-12-30 14:57: initial creation
func PeakMemory(tb testing.TB) string {
	tb.Helper()

	raw, err := os.ReadFile("/proc/self/status")
	if err != nil {
		return "no /proc/self/status"
	}

	for line := range strings.SplitSeq(string(raw), "\n") {
		if strings.HasPrefix(line, "VmHWM:") {
			return strings.Join(strings.Fields(line), " ")
		}
	}

	return "no VmHWM"
}
