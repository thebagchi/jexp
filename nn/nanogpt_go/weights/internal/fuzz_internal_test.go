package internal

import (
	"context"
	"errors"
	"math"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/thebagchi/jexp/nn/nanogpt_go/gpt"
	"github.com/thebagchi/jexp/nn/nanogpt_go/internal/must"
)

// MaxErrorLen is the largest length of the error of Unpickle.
//
// Revisions:
//   - 2027-01-02 12:58: initial creation
const (
	MaxErrorLen = 1 << 10
)

// TestUnpickleNested checks that the error for a tuple of tuples is short: the tuple has 20
// levels of (x, x), and its text has 2^20 values.
//
// Revisions:
//   - 2027-01-02 12:58: initial creation
func TestUnpickleNested(t *testing.T) {
	t.Parallel()

	nested := "\x80\x02K\x01" + strings.Repeat("2\x86", 20)

	for name, data := range map[string]string{
		"persistent id": nested + "Q.",
		"parameter":     "ctorch._utils\n_rebuild_parameter\n" + nested + "R.",
	} {
		_, err := Unpickle([]byte(data))
		if !errors.Is(err, ErrFormat) {
			t.Errorf("%s: %v, want ErrFormat", name, err)
		} else if n := len(err.Error()); n > MaxErrorLen {
			t.Errorf("%s: an error of %d bytes", name, n)
		}
	}
}

// TestReadValuesRange checks ErrFormat for an offset and a storage size whose sums and products
// do not fit in an int: with them the reader gave bytes of another part of the file.
//
// Revisions:
//   - 2027-01-02 12:58: initial creation
func TestReadValuesRange(t *testing.T) {
	t.Parallel()

	c := must.Get(OpenCheckpoint(CkptPath("bias"))).Of(t)
	must.Close(t, c)

	for _, v := range []struct {
		offset, numel int
	}{
		{math.MaxInt, 1},
		{1<<62 - 1, 1 << 62},
		{1, 1},
	} {
		ts := &Tensor{
			storage: &Storage{key: "0", dtype: DTypeF32, numel: v.numel},
			offset:  v.offset,
			shape:   []int{1},
			stride:  []int{1},
		}

		if err := c.ReadValues(ts, make([]float32, 1)); !errors.Is(err, ErrFormat) {
			t.Errorf("value %d of %d: %v, want ErrFormat", v.offset, v.numel, err)
		}
	}
}

// TestCheckParams checks that a model of the size of the file is correct, and ErrFormat for a
// model that is much larger, also when its size does not fit in an int.
//
// Revisions:
//   - 2027-01-02 12:58: initial creation
func TestCheckParams(t *testing.T) {
	t.Parallel()

	must.OK(t, CheckParams(TinyConfig(), 1<<10))

	for _, vocab := range []int{1 << 30, math.MaxInt} {
		cfg := gpt.NewConfig(TinyBlock, vocab).WithLayers(TinyLayers, TinyHeads, TinyEmbd)
		if err := CheckParams(cfg, 1<<10); !errors.Is(err, ErrFormat) {
			t.Errorf("%d tokens: %v, want ErrFormat", vocab, err)
		}
	}
}

// TestSafeShape checks ErrFormat for a shape whose size does not fit in an int: the product of
// 2^32 and 2^32 is 0 in 64 bits, as the number of its bytes here.
//
// Revisions:
//   - 2027-01-02 12:58: initial creation
func TestSafeShape(t *testing.T) {
	t.Parallel()

	for shape, want := range map[string]error{
		"[0]":                         nil,
		"[4294967296,4294967296]":     ErrFormat,
		"[4611686018427387904]":       ErrFormat,
		"[1]":                         ErrFormat,
		"[9223372036854775807,2,0,1]": ErrFormat,
	} {
		raw := `{"x":{"dtype":"F32","shape":` + shape + `,"data_offsets":[0,0]}}`
		if _, err := ParseSafeHeader([]byte(raw), 0); !errors.Is(err, want) {
			t.Errorf("shape %s: %v, want %v", shape, err, want)
		}
	}
}

// PickleOf gives the data.pkl of the test checkpoint name.
//
// Revisions:
//   - 2027-01-02 12:58: initial creation
func PickleOf(tb testing.TB, name string) []byte {
	tb.Helper()

	c := must.Get(OpenCheckpoint(CkptPath(name))).Of(tb)
	must.Close(tb, c)

	return must.Get(c.ReadFile(FilePickle)).Of(tb)
}

// FuzzUnpickle checks that damaged pickle data gives a short ErrFormat, and no panic. The seeds
// are the pickles of the tests and of a checkpoint.
//
// Revisions:
//   - 2027-01-02 12:58: initial creation
func FuzzUnpickle(f *testing.F) {
	f.Add([]byte(PickleDict))
	f.Add([]byte(PickleOrdered))
	f.Add([]byte(PickleMemo))
	f.Add(PickleOf(f, "bias"))

	f.Fuzz(func(t *testing.T, data []byte) {
		v, err := Unpickle(data)

		switch {
		case err == nil && len(Show(v)) > MaxErrorLen:
			t.Errorf("a text of %d bytes", len(Show(v)))
		case err != nil && !errors.Is(err, ErrFormat):
			t.Errorf("%v, want ErrFormat", err)
		case err != nil && len(err.Error()) > MaxErrorLen:
			t.Errorf("an error of %d bytes", len(err.Error()))
		}
	})
}

// FuzzCheckpoint converts a checkpoint with a damaged data.pkl: Run must give an error, or a
// model file that gpt.Load reads. The seeds are the pickles of the test checkpoints.
//
// Revisions:
//   - 2027-01-02 12:58: initial creation
func FuzzCheckpoint(f *testing.F) {
	for _, name := range []string{"bias", "nobias", "half"} {
		f.Add(PickleOf(f, name))
	}

	f.Fuzz(func(t *testing.T, pickle []byte) {
		var (
			dir  = t.TempDir()
			out  = filepath.Join(dir, "ckpt.bin")
			path = CopyZip(t, dir, func(name string, data []byte) (string, []byte) {
				if strings.HasSuffix(name, FilePickle) {
					return name, pickle
				}

				return name, data
			})
			opt = NewOptions(out).WithCheckpoint(path).WithLog(nil)
		)

		if err := Run(context.Background(), opt); err != nil {
			return
		}

		m, _, err := gpt.Load(out)
		must.OK(t, err)
		must.OK(t, m.Close())
	})
}

// FuzzSafe checks that a damaged safetensors file gives an error, and no panic: each tensor of a
// float type of a file that OpenSafe accepts must be readable. The seed is a small GPT-2.
//
// Revisions:
//   - 2027-01-02 12:58: initial creation
func FuzzSafe(f *testing.F) {
	f.Add(must.Get(os.ReadFile(WriteSafe(f, f.TempDir(), TinyTensors("")))).Of(f))

	f.Fuzz(func(t *testing.T, data []byte) {
		path := filepath.Join(t.TempDir(), "model.safetensors")
		must.OK(t, os.WriteFile(path, data, 0o600))

		s, err := OpenSafe(path)
		if err != nil {
			return
		}

		must.Close(t, s)

		for name, e := range s.entries {
			if _, ok := e.dtype.Size(); !ok {
				continue
			}

			dst := make([]float32, Numel(e.shape))
			must.OK(t, s.ReadTensor(name, e.shape, dst))
		}
	})
}
