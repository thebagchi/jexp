package internal

import (
	"os"
	"path/filepath"
	"testing"

	"github.com/thebagchi/jexp/nn/nanogpt_go/internal/must"
)

// FuzzLoad checks that a damaged model file gives an error, and no panic: a model that Load
// gives must have the number of parameters of its size. The seeds are a small model with and
// without the AdamW state.
//
// Revisions:
//   - 2027-01-02 12:58: initial creation
func FuzzLoad(f *testing.F) {
	m := must.Get(New(SmallConfig())).Of(f)
	must.Close(f, m)
	m.InitWeights(7)

	path := filepath.Join(f.TempDir(), "seed.bin")
	must.OK(f, m.Save(path, NewInfo("test")))
	f.Add(must.Get(os.ReadFile(path)).Of(f))

	m.m, m.v = make([]float32, len(m.mem)), make([]float32, len(m.mem))
	must.OK(f, m.Save(path, NewInfo("test").WithOptimizer()))
	f.Add(must.Get(os.ReadFile(path)).Of(f))

	f.Fuzz(func(t *testing.T, data []byte) {
		file := filepath.Join(t.TempDir(), "ckpt.bin")
		must.OK(t, os.WriteFile(file, data, 0o600))

		got, _, err := Load(file)
		if err != nil {
			return
		}

		if got.NumParams() == 0 || len(got.mem) != ParamCount(got.Config()) {
			t.Errorf("%d values for the size %+v", len(got.mem), got.Config())
		}

		must.OK(t, got.Close())
	})
}
