package internal

import (
	"archive/zip"
	"bytes"
	"context"
	"errors"
	"io"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/thebagchi/jexp/nn/nanogpt_go/internal/must"
)

// TestCheckpointFiles checks that the model file of each test checkpoint is the same, byte
// for byte, as the one of tools/export.py weights --ckpt: biases with the prefix of
// torch.compile, no biases, float16.
//
// Revisions:
//   - 2026-12-30 14:46: initial creation
func TestCheckpointFiles(t *testing.T) {
	t.Parallel()

	for _, name := range []string{"bias", "nobias", "half"} {
		var (
			out = filepath.Join(t.TempDir(), "ckpt.bin")
			opt = NewOptions(out).WithCheckpoint(CkptPath(name)).WithLog(nil)
		)

		must.OK(t, Run(context.Background(), opt))

		got, err := os.ReadFile(out)
		if err != nil {
			t.Fatal(err)
		}

		if !bytes.Equal(got, CkptRef(t, name)) {
			t.Errorf("%s: the model file is not the one of export.py", name)
		}
	}
}

// TestCheckpointInfo checks the size and the information of the test checkpoint with biases.
//
// Revisions:
//   - 2026-12-30 14:46: initial creation
func TestCheckpointInfo(t *testing.T) {
	t.Parallel()

	c, err := OpenCheckpoint(CkptPath("bias"))
	if err != nil {
		t.Fatal(err)
	}

	must.Close(t, c)

	cfg := must.Get(c.Config()).Of(t)
	if cfg.NLayer() != 2 || cfg.NEmbd() != 8 || cfg.VocabSize() != 11 || !cfg.Bias() {
		t.Errorf("config %+v", cfg)
	}

	info := must.Get(c.Info()).Of(t)
	if info.Dataset() != "shakespeare_char" || info.IterNum() != 7 ||
		info.BestValLoss() != 1.2345 {
		t.Errorf("info %s %d %v", info.Dataset(), info.IterNum(), info.BestValLoss())
	}
}

// TestCheckpointRead checks ErrFormat for a tensor of a wrong shape and a tensor that the
// test checkpoint with biases does not have.
//
// Revisions:
//   - 2026-12-30 14:57: initial creation
func TestCheckpointRead(t *testing.T) {
	t.Parallel()

	c := must.Get(OpenCheckpoint(CkptPath("bias"))).Of(t)
	must.Close(t, c)

	err := c.Read(PrefixModel+"wte.weight", []int{8, 11}, make([]float32, 88))
	if !errors.Is(err, ErrFormat) {
		t.Errorf("wrong shape: %v, want ErrFormat", err)
	}

	if err := c.Read("x", []int{1}, make([]float32, 1)); !errors.Is(err, ErrFormat) {
		t.Errorf("no tensor: %v, want ErrFormat", err)
	}
}

// TestCheckpointErrors checks ErrFormat for a file that is not a zip file, for a byte order
// "big", a zip file without data.pkl, a cut pickle, and a missing storage; and an error for
// a missing file and a Read after Close.
//
// Revisions:
//   - 2026-12-30 14:46: initial creation
func TestCheckpointErrors(t *testing.T) {
	t.Parallel()

	var (
		dir  = t.TempDir()
		junk = filepath.Join(dir, "junk.pt")
	)

	must.OK(t, os.WriteFile(junk, []byte("not a zip file"), 0o600))

	cases := map[string]string{
		"not zip": junk,
		"big": CopyZip(t, dir, func(name string, data []byte) (string, []byte) {
			if strings.HasSuffix(name, FileByteOrder) {
				return name, []byte("big")
			}

			return name, data
		}),
		"no pickle": CopyZip(t, dir, func(name string, data []byte) (string, []byte) {
			return strings.Replace(name, FilePickle, "x.pkl", 1), data
		}),
		"cut pickle": CopyZip(t, dir, func(name string, data []byte) (string, []byte) {
			if strings.HasSuffix(name, FilePickle) {
				return name, data[:len(data)/2]
			}

			return name, data
		}),
		"no storage": CopyZip(t, dir, func(name string, data []byte) (string, []byte) {
			return strings.Replace(name, "/data/0", "/data/zz", 1), data
		}),
	}

	for name, path := range cases {
		opt := NewOptions(filepath.Join(dir, "out.bin")).WithCheckpoint(path).WithLog(nil)
		if err := Run(context.Background(), opt); !errors.Is(err, ErrFormat) {
			t.Errorf("%s: %v, want ErrFormat", name, err)
		}
	}

	if _, err := OpenCheckpoint(filepath.Join(dir, "none.pt")); err == nil {
		t.Error("no file: no error")
	}

	c := must.Get(OpenCheckpoint(CkptPath("bias"))).Of(t)
	must.OK(t, c.Close())
	must.OK(t, c.Close())

	if err := c.Read(PrefixModel+"wte.weight", []int{11, 8}, make([]float32, 88)); err == nil {
		t.Error("Read after Close: no error")
	}
}

// CopyZip writes a copy of the test checkpoint with biases into dir, with each file changed
// by edit (its new name and content), and gives its path.
//
// No benchmark: a test helper.
//
// Revisions:
//   - 2026-12-30 14:46: initial creation
func CopyZip(tb testing.TB, dir string, edit func(string, []byte) (string, []byte)) string {
	tb.Helper()

	var (
		zr  = must.Get(zip.OpenReader(CkptPath("bias"))).Of(tb)
		buf bytes.Buffer
		zw  = zip.NewWriter(&buf)
	)

	defer func() {
		_ = zr.Close()
	}()

	for _, zf := range zr.File {
		var (
			rc   = must.Get(zf.Open()).Of(tb)
			data = must.Get(io.ReadAll(rc)).Of(tb)
		)

		_ = rc.Close()

		name, data := edit(zf.Name, data)
		w := must.Get(zw.Create(name)).Of(tb)
		must.Get(w.Write(data)).Of(tb)
	}

	must.OK(tb, zw.Close())

	f, err := os.CreateTemp(dir, "ckpt*.pt")
	if err != nil {
		tb.Fatal(err)
	}

	must.Get(f.Write(buf.Bytes())).Of(tb)
	must.OK(tb, f.Close())

	return f.Name()
}

// BenchmarkConvert measures the conversion of the test checkpoint with biases into a model
// file.
//
// Revisions:
//   - 2026-12-30 14:46: initial creation
func BenchmarkConvert(b *testing.B) {
	var (
		out = filepath.Join(b.TempDir(), "ckpt.bin")
		opt = NewOptions(out).WithCheckpoint(CkptPath("bias")).WithLog(nil)
	)

	for b.Loop() {
		if err := Run(context.Background(), opt); err != nil {
			b.Fatal(err)
		}
	}
}
