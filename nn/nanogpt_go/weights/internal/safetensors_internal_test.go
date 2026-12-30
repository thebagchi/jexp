package internal

import (
	"context"
	"encoding/binary"
	"encoding/json"
	"errors"
	"fmt"
	"math"
	"os"
	"path/filepath"
	"slices"
	"strconv"
	"strings"
	"testing"

	"github.com/thebagchi/jexp/nn/nanogpt_go/gpt"
	"github.com/thebagchi/jexp/nn/nanogpt_go/internal/must"
)

// The size of the small GPT-2 of the safetensors tests.
//
// Revisions:
//   - 2026-12-30 14:46: initial creation
const (
	TinyLayers = 2
	TinyHeads  = 2
	TinyEmbd   = 4
	TinyVocab  = 5
	TinyBlock  = 3
)

// SafeTensor is one tensor of WriteSafe: its name, shape and values.
//
// Revisions:
//   - 2026-12-30 14:46: initial creation
type SafeTensor struct {
	name   string
	shape  []int
	values []float32
}

// TinyConfig gives the size of the small GPT-2 of the tests, with the biases.
//
// Revisions:
//   - 2026-12-30 14:46: initial creation
func TinyConfig() gpt.Config {
	return gpt.NewConfig(TinyBlock, TinyVocab).WithLayers(TinyLayers, TinyHeads, TinyEmbd).
		WithBias(true)
}

// TinyTensors gives the tensors of a GPT-2 safetensors file of Hugging Face for TinyConfig:
// the names with prefix, the Conv1D weights as (in, out), the masks and lm_head; value j of
// tensor i is i + j/1000.
//
// No benchmark: a test helper.
//
// Revisions:
//   - 2026-12-30 14:46: initial creation
func TinyTensors(prefix string) []SafeTensor {
	var (
		cfg  = TinyConfig()
		out  []SafeTensor
		next = 0
	)

	add := func(name string, shape []int) {
		values := make([]float32, Numel(shape))
		for j := range values {
			values[j] = float32(next) + float32(j)/1000
		}

		next++

		out = append(out, SafeTensor{name: prefix + name, shape: shape, values: values})
	}

	for i := range gpt.NumTensors {
		var (
			name  = gpt.TensorName(i)
			shape = ShapeOf(name, cfg)
		)

		if IsConv1D("." + name) {
			shape = []int{shape[1], shape[0]}
		}

		if !InLayer(name) {
			add(strings.TrimPrefix(Key(name, 0), PrefixModel), shape)

			continue
		}

		for l := range TinyLayers {
			add("h."+strconv.Itoa(l)+"."+name, shape)
		}
	}

	add("h.0.attn.bias", []int{1, 1, TinyBlock, TinyBlock})
	add("lm_head.weight", []int{TinyVocab, TinyEmbd})

	return out
}

// WriteSafe writes a safetensors file of the tensors (float32) into dir, and gives its
// path.
//
// No benchmark: a test helper.
//
// Revisions:
//   - 2026-12-30 14:46: initial creation
func WriteSafe(tb testing.TB, dir string, tensors []SafeTensor) string {
	tb.Helper()

	var (
		header = map[string]any{KeyMetadata: map[string]string{"format": "pt"}}
		data   []byte
	)

	for _, ts := range tensors {
		start := len(data)
		for _, v := range ts.values {
			data = binary.LittleEndian.AppendUint32(data, math.Float32bits(v))
		}

		header[ts.name] = map[string]any{
			"dtype":        DTypeF32,
			"shape":        ts.shape,
			"data_offsets": []int{start, len(data)},
		}
	}

	var (
		raw  = must.Get(json.Marshal(header)).Of(tb)
		file = binary.LittleEndian.AppendUint64(nil, uint64(len(raw)))
	)

	file = append(append(file, raw...), data...)

	path := filepath.Join(dir, fmt.Sprintf("model%d.safetensors", len(tensors)))
	must.OK(tb, os.WriteFile(path, file, 0o600))

	return path
}

// TestGPT2Source checks the conversion of a small GPT-2 file: each tensor in the Go order,
// the Conv1D weights transposed, the masks and lm_head not used; names with and without
// "transformer.".
//
// Revisions:
//   - 2026-12-30 14:46: initial creation
func TestGPT2Source(t *testing.T) {
	t.Parallel()

	for _, prefix := range []string{"", PrefixModel} {
		var (
			dir     = t.TempDir()
			tensors = TinyTensors(prefix)
			path    = WriteSafe(t, dir, tensors)
			out     = filepath.Join(dir, "out.bin")
		)

		f := must.Get(OpenSafe(path)).Of(t)
		must.Close(t, f)

		job := Job{cfg: TinyConfig(), info: gpt.NewInfo("x"), out: out}
		must.Get(Convert(context.Background(), NewGPT2Source(f), job)).Of(t)

		m, _, err := gpt.Load(out)
		if err != nil {
			t.Fatal(err)
		}

		must.Close(t, m)
		CheckTiny(t, m, tensors, prefix)
	}
}

// CheckTiny checks each tensor of m against the tensors of TinyTensors: the layers one after
// the other, a Conv1D weight transposed.
//
// No benchmark: a test helper.
//
// Revisions:
//   - 2026-12-30 14:46: initial creation
func CheckTiny(t *testing.T, m *gpt.GPT, tensors []SafeTensor, prefix string) {
	t.Helper()

	byName := map[string]SafeTensor{}
	for _, ts := range tensors {
		byName[ts.name] = ts
	}

	for i := range gpt.NumTensors {
		var (
			name = gpt.TensorName(i)
			want []float32
		)

		for l := range TinyLayers {
			if !InLayer(name) && l > 0 {
				break
			}

			var (
				ts   = byName[prefix+strings.TrimPrefix(Key(name, l), PrefixModel)]
				part = slices.Clone(ts.values)
			)

			if IsConv1D("." + name) {
				Transpose(part, ts.values, ts.shape[0], ts.shape[1])
			}

			want = append(want, part...)
		}

		if !slices.Equal(m.Tensor(i), want) {
			t.Errorf("%s%s: %v, want %v", prefix, name, m.Tensor(i), want)
		}
	}
}

// TestGPT2SourceErrors checks ErrFormat for a tensor that the model does not have, a
// missing tensor and a wrong shape.
//
// Revisions:
//   - 2026-12-30 14:46: initial creation
func TestGPT2SourceErrors(t *testing.T) {
	t.Parallel()

	var (
		extra = append(TinyTensors(""), SafeTensor{
			name: "h.0.x", shape: []int{1},
			values: []float32{1},
		})
		missing = TinyTensors("")[1:]
		shape   = TinyTensors("")
	)

	shape[0].shape = []int{TinyEmbd, TinyVocab}

	for name, tensors := range map[string][]SafeTensor{
		"extra":   extra,
		"missing": missing,
		"shape":   shape,
	} {
		var (
			dir = t.TempDir()
			f   = must.Get(OpenSafe(WriteSafe(t, dir, tensors))).Of(t)
		)

		must.Close(t, f)

		job := Job{cfg: TinyConfig(), info: gpt.NewInfo("x"), out: filepath.Join(dir, "o")}
		if _, err := Convert(context.Background(), NewGPT2Source(f), job); !errors.Is(err,
			ErrFormat) {
			t.Errorf("%s: %v, want ErrFormat", name, err)
		}
	}
}

// TestParseSafeHeader checks ErrFormat for a header of bad JSON, a bad entry, offsets out
// of the data and a size that is not the one of the shape; an F16 entry is correct.
//
// Revisions:
//   - 2026-12-30 14:46: initial creation
func TestParseSafeHeader(t *testing.T) {
	t.Parallel()

	for name, header := range map[string]string{
		"json":    `{`,
		"entry":   `{"a": {"dtype": "F32", "shape": [1], "data_offsets": [0]}}`,
		"outside": `{"a": {"dtype": "F32", "shape": [2], "data_offsets": [0, 80]}}`,
		"size":    `{"a": {"dtype": "F32", "shape": [3], "data_offsets": [0, 8]}}`,
		"shape":   `{"a": {"dtype": "F32", "shape": [-2], "data_offsets": [0, 8]}}`,
		"reverse": `{"a": {"dtype": "F32", "shape": [0], "data_offsets": [8, 4]}}`,
	} {
		if _, err := ParseSafeHeader([]byte(header), 16); !errors.Is(err, ErrFormat) {
			t.Errorf("%s: %v, want ErrFormat", name, err)
		}
	}

	good := `{"__metadata__": {"format": "pt"}, "a": {"dtype": "F16", "shape": [2, 2], ` +
		`"data_offsets": [8, 16]}}`
	if e, err := ParseSafeHeader([]byte(good), 16); err != nil || e["a"].end != 16 {
		t.Errorf("good header: %v, %v", e, err)
	}

	bad := filepath.Join(t.TempDir(), "bad.safetensors")
	must.OK(t, os.WriteFile(bad, binary.LittleEndian.AppendUint64(nil, 1<<40), 0o600))

	if _, err := OpenSafe(bad); !errors.Is(err, ErrFormat) {
		t.Errorf("large header: %v, want ErrFormat", err)
	}
}

// BenchmarkParseSafeHeader measures ParseSafeHeader of the header of a small GPT-2 file.
//
// Revisions:
//   - 2026-12-30 14:46: initial creation
func BenchmarkParseSafeHeader(b *testing.B) {
	var (
		path = WriteSafe(b, b.TempDir(), TinyTensors(""))
		file = must.Get(os.ReadFile(path)).Of(b)
		n    = binary.LittleEndian.Uint64(file)
		raw  = file[HeaderSize : HeaderSize+n]
		size = int64(len(file)) - int64(HeaderSize+n) //nolint:gosec // a small file
	)

	b.SetBytes(int64(len(raw)))

	for b.Loop() {
		if _, err := ParseSafeHeader(raw, size); err != nil {
			b.Fatal(err)
		}
	}
}
