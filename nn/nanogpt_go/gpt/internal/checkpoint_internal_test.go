package internal

import (
	"errors"
	"os"
	"path/filepath"
	"slices"
	"testing"
)

// SmallConfig is a small model for the tests.
func SmallConfig() Config {
	return NewConfig(16, 11).WithLayers(2, 2, 8).WithBias(true)
}

// TestSaveLoad saves a model with the AdamW state, loads it again and compares all values.
func TestSaveLoad(t *testing.T) {
	t.Parallel()

	m := New(SmallConfig())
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

// TestLoadBadFile loads a file that is not a model file.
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
