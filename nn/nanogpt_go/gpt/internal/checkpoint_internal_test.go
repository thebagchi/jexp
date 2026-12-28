package internal

import (
	"encoding/binary"
	"errors"
	"fmt"
	"math"
	"os"
	"path/filepath"
	"slices"
	"testing"

	"github.com/thebagchi/jexp/nn/nanogpt_go/internal/must"
)

// SmallConfig is a small model for the tests.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func SmallConfig() Config {
	return NewConfig(16, 11).WithLayers(2, 2, 8).WithBias(true)
}

// TestSaveLoad saves a model with the AdamW state, loads it again and compares all values.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
//   - 2026-12-19 10:31: quantized matrices, Q1_0, SWAR decoders, var blocks
func TestSaveLoad(t *testing.T) {
	t.Parallel()

	m := must.Get(New(SmallConfig())).Of(t)
	must.Close(t, m)
	m.InitWeights(7)
	m.m = make([]float32, len(m.mem))
	m.v = make([]float32, len(m.mem))

	for i := range m.mem {
		m.m[i] = float32(i)
		m.v[i] = -float32(i)
	}

	m.step = 42

	var (
		want = NewInfo("shakespeare_char").WithProgress(41, 1.25).WithOptimizer()
		path = filepath.Join(t.TempDir(), "ckpt.bin")
	)

	if err := m.Save(path, want); err != nil {
		t.Fatal(err)
	}

	got, info, err := Load(path)
	if err != nil {
		t.Fatal(err)
	}

	must.Close(t, got)

	switch {
	case info != want:
		t.Errorf("info: got %+v, want %+v", info, want)
	case got.cfg != m.cfg || got.step != m.step:
		t.Errorf(
			"config or step: got %+v %d, want %+v %d",
			got.cfg,
			got.step,
			m.cfg,
			m.step,
		)
	case !slices.Equal(got.mem, m.mem) || !slices.Equal(got.m, m.m) ||
		!slices.Equal(got.v, m.v):
		t.Error("the parameters or the AdamW state are not the same")
	}
}

// TrainedModel gives a model with a size of several parts of IoChunk values, and with an AdamW
// state.
//
// Revisions:
//   - 2026-12-21 21:29: initial creation
//   - 2026-12-28 08:30: tb for the errors of the model
func TrainedModel(tb testing.TB) *GPT {
	tb.Helper()

	m := must.Get(New(NewConfig(64, 1000).WithLayers(2, 4, 128).WithBias(true))).Of(tb)
	must.Close(tb, m)
	m.InitWeights(7)
	m.m, m.v, m.step = slices.Clone(m.mem), slices.Clone(m.mem), 42

	for i := range m.mem {
		m.m[i] = float32(i)
		m.v[i] = -float32(i)
	}

	return m
}

// CheckLoaded compares a loaded model and its info with the model want.
//
// Revisions:
//   - 2026-12-21 21:29: initial creation
func CheckLoaded(t *testing.T, want, got *GPT, info Info) {
	t.Helper()

	if info.HasOptimizer() != (want.m != nil) || got.step != want.step {
		t.Errorf("%+v, step %d, want step %d", info, got.step, want.step)
	}

	if !slices.Equal(got.mem, want.mem) {
		t.Error("the parameters are not the same")
	}

	if !slices.Equal(got.m, want.m) || !slices.Equal(got.v, want.v) {
		t.Error("the AdamW state is not the same")
	}
}

// TestLoadWith loads a model with different numbers of goroutines, with and without the AdamW
// state.
//
// Revisions:
//   - 2026-12-21 21:29: initial creation
func TestLoadWith(t *testing.T) {
	t.Parallel()

	var (
		m    = TrainedModel(t)
		bare = must.Get(New(m.cfg)).Of(t) // the same parameters, no AdamW state
		path = filepath.Join(t.TempDir(), "ckpt.bin")
	)

	must.Close(t, bare)
	copy(bare.mem, m.mem)

	if err := m.Save(path, NewInfo("test").WithOptimizer()); err != nil {
		t.Fatal(err)
	}

	for _, threads := range []int{1, 3, 8} {
		var (
			ex  = NewExec().WithThreads(threads).WithKernels("go")
			opt = NewLoadOptions(path).WithExec(ex)
		)

		got, info, err := LoadWith(opt)
		if err != nil {
			t.Fatal(err)
		}

		must.Close(t, got)

		if got.Threads() != threads || got.Kernels() != "go" {
			t.Errorf("%d threads, kernels %s", got.Threads(), got.Kernels())
		}

		CheckLoaded(t, m, got, info)

		got, info, err = LoadWith(opt.WithoutOptimizer())
		if err != nil {
			t.Fatal(err)
		}

		must.Close(t, got)

		CheckLoaded(t, bare, got, info)
	}
}

// TestLoadKernels loads with an unknown kernel set: LoadWith must give an error.
//
// Revisions:
//   - 2026-12-21 21:29: initial creation
func TestLoadKernels(t *testing.T) {
	t.Parallel()

	var (
		path = filepath.Join(t.TempDir(), "ckpt.bin")
		m    = must.Get(New(SmallConfig())).Of(t)
	)

	must.Close(t, m)
	must.OK(t, m.Save(path, NewInfo("test")))

	opt := NewLoadOptions(path).WithExec(NewExec().WithKernels("no such set"))
	if _, _, err := LoadWith(opt); err == nil {
		t.Error("no error")
	}
}

// TestDamagedFile loads files with a wrong size, and with impossible sizes in the header.
// LoadWith must give ErrModelFile before it asks for the memory.
//
// Revisions:
//   - 2026-12-21 21:29: initial creation
func TestDamagedFile(t *testing.T) {
	t.Parallel()

	var (
		path = filepath.Join(t.TempDir(), "ckpt.bin")
		m    = must.Get(New(SmallConfig())).Of(t)
	)

	must.Close(t, m)
	must.OK(t, m.Save(path, NewInfo("test")))

	good, err := os.ReadFile(path)
	if err != nil {
		t.Fatal(err)
	}

	header := func(at int, value uint32) []byte {
		b := slices.Clone(good)
		binary.LittleEndian.PutUint32(b[at*BytesPerFloat:], value)

		return b
	}

	// the values 2 to 6 of the header are the sizes, 7 is the bias, 8 the AdamW state
	files := map[string][]byte{
		"short":     good[:len(good)-1],
		"long":      append(slices.Clone(good), 0),
		"no bias":   header(7, 0),
		"optimizer": header(8, 1),
		"heads":     header(5, 3),
	}

	for at := 2; at <= 6; at++ {
		for _, v := range []uint32{0, 1 << 20, math.MaxInt32, math.MaxUint32} {
			files[fmt.Sprintf("value %d is %d", at, v)] = header(at, v)
		}
	}

	for name, raw := range files {
		if err := os.WriteFile(path, raw, 0o600); err != nil {
			t.Fatal(err)
		}

		if _, _, err := Load(path); !errors.Is(err, ErrModelFile) {
			t.Errorf("%s: got error %v, want %v", name, err, ErrModelFile)
		}
	}
}

// TestSizeOverflow checks a header whose number of parameters is 2^64 / 4: the size in bytes
// overflows to that of a file with no parameters.
//
// Revisions:
//   - 2026-12-21 21:29: initial creation
func TestSizeOverflow(t *testing.T) {
	t.Parallel()

	var h FileHeader

	h.blockSize, h.vocabSize = math.MaxInt32, math.MaxInt32-1
	h.nLayer, h.nHead, h.nEmbd = 1, 1, 1<<30

	if n := ParamCount(h.Config()) * BytesPerFloat; n != 0 {
		t.Fatalf("%d bytes: the test needs an overflow to 0", n)
	}

	if err := h.Check(HeaderLen); !errors.Is(err, ErrModelFile) {
		t.Errorf("got error %v, want %v", err, ErrModelFile)
	}
}

// ErrBroken is the error of BrokenReader.
//
// Revisions:
//   - 2026-12-21 21:29: initial creation
var (
	ErrBroken = errors.New("broken disk")
)

// BrokenReader gives an error for all reads from position at.
//
// Revisions:
//   - 2026-12-21 21:29: initial creation
type BrokenReader struct {
	at int64
}

// ReadAt gives zeros, or ErrBroken.
//
// Revisions:
//   - 2026-12-21 21:29: initial creation
func (r BrokenReader) ReadAt(p []byte, off int64) (int, error) {
	if off+int64(len(p)) > r.at {
		return 0, ErrBroken
	}

	return len(p), nil
}

// TestReadError checks that an error in the last part is the error of ReadState.
//
// Revisions:
//   - 2026-12-21 21:29: initial creation
func TestReadError(t *testing.T) {
	t.Parallel()

	var (
		m    = TrainedModel(t)
		size = int64(HeaderLen + len(m.mem)*BytesPerFloat)
	)

	for at, want := range map[int64]error{size: nil, size - 1: ErrBroken} {
		err := ReadState(m, BrokenReader{at: at}, NewInfo("test"))
		if !errors.Is(err, want) {
			t.Errorf("error %v, want %v", err, want)
		}
	}
}

// TestLoadBadFile loads a file that is not a model file.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func TestLoadBadFile(t *testing.T) {
	t.Parallel()

	path := filepath.Join(t.TempDir(), "bad.bin")
	if err := os.WriteFile(path, make([]byte, 256), 0o600); err != nil {
		t.Fatal(err)
	}

	if _, _, err := Load(path); !errors.Is(err, ErrModelFile) {
		t.Errorf("got error %v, want %v", err, ErrModelFile)
	}
}
