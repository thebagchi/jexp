package internal

import (
	"bytes"
	"errors"
	"os"
	"path/filepath"
	"slices"
	"sync/atomic"
	"testing"

	"github.com/thebagchi/jexp/nn/nanogpt_go/gpt"
	"github.com/thebagchi/jexp/nn/nanogpt_go/internal/must"
	"github.com/thebagchi/jexp/nn/nanogpt_go/simd/algo"
	"github.com/thebagchi/jexp/nn/nanogpt_go/tokenizer"
)

// TestRunParts checks RunParts for sizes near the size of a part.
//
// Revisions:
//   - 2026-12-21 21:09: initial creation
func TestRunParts(t *testing.T) {
	t.Parallel()

	for _, n := range []int{
		0,
		1,
		PartValues - 1,
		PartValues,
		PartValues + 1,
		5*PartValues + 7,
	} {
		for _, threads := range []int{1, 3, 8} {
			CheckParts(t, threads, n)
		}
	}
}

// CheckParts checks that RunParts gives each of n values to fn one time, with parts of
// PartValues values and not more goroutines than threads.
//
// Revisions:
//   - 2026-12-21 21:09: initial creation
func CheckParts(t *testing.T, threads, n int) {
	t.Helper()

	seen := make([]atomic.Int32, n)

	err := RunParts(threads, n, func(worker, start, end int) error {
		if worker < 0 || worker >= threads || start%PartValues != 0 ||
			end != min(start+PartValues, n) {
			t.Errorf("worker %d: part %d..%d of %d", worker, start, end, n)
		}

		for i := start; i < end; i++ {
			seen[i].Add(1)
		}

		return nil
	})
	if err != nil {
		t.Fatal(err)
	}

	for i := range seen {
		if got := seen[i].Load(); got != 1 {
			t.Fatalf("%d threads: value %d of %d: %d times", threads, i, n, got)
		}
	}
}

// TestPartError checks that RunParts gives the error of a part, and starts no new parts.
//
// Revisions:
//   - 2026-12-21 21:09: initial creation
func TestPartError(t *testing.T) {
	t.Parallel()

	const parts = 1000

	for _, threads := range []int{1, 4} {
		var calls atomic.Int32

		err := RunParts(threads, parts*PartValues, func(_, _, _ int) error {
			calls.Add(1)

			return ErrFormat
		})
		if !errors.Is(err, ErrFormat) || int(calls.Load()) > threads {
			t.Errorf("%d threads: %d calls, error %v", threads, calls.Load(), err)
		}
	}
}

// ModelTensors gives the values of all tensors of a model; the blocks and scales of the
// quantized ones as float32 values.
//
// Revisions:
//   - 2026-12-21 21:09: initial creation
func ModelTensors(m *gpt.GPT) [][]float32 {
	out := make([][]float32, gpt.NumTensors)

	for i := range out {
		q := m.QuantTensor(i)
		if q == nil {
			out[i] = m.Tensor(i)

			continue
		}

		out[i] = make([]float32, q.Rows()*q.Cols())
		for r := range q.Rows() {
			q.DecodeRow(out[i][r*q.Cols():(r+1)*q.Cols()], r, 0)
		}
	}

	return out
}

// TestThreads writes and reads a model with tensors of several parts: the file and the model
// must be the same for each number of goroutines.
//
// Revisions:
//   - 2026-12-21 21:09: initial creation
func TestThreads(t *testing.T) {
	t.Parallel()

	const context, embd = 16, 256

	var (
		vocab = SmallVocab(t)
		cfg   = gpt.NewConfig(context, vocab.Size()).WithLayers(2, 4, embd).WithBias(true)
		m     = must.Get(gpt.New(cfg)).Of(t)
	)

	must.Close(t, m)
	m.InitWeights(1)

	for _, typ := range ExportTypes() {
		var (
			out  = NewExportOptions(filepath.Join(t.TempDir(), "x.gguf")).WithType(typ)
			want = ExportLoad(t, m, vocab, out.WithThreads(1))
		)

		for _, threads := range []int{3, 8, 0} {
			got := ExportLoad(t, m, vocab, out.WithThreads(threads))

			if !bytes.Equal(got.file, want.file) {
				t.Errorf("%v, %d threads: other file", typ, threads)
			}

			if !slices.EqualFunc(got.quant, want.quant, slices.Equal) ||
				!slices.EqualFunc(got.float, want.float, slices.Equal) {
				t.Errorf("%v, %d threads: other model", typ, threads)
			}
		}
	}
}

// Loaded has the bytes of a GGUF file, and the tensors of its model with quantized and with
// float32 matrices.
//
// Revisions:
//   - 2026-12-21 21:09: initial creation
type Loaded struct {
	file         []byte
	quant, float [][]float32
}

// ExportLoad writes a model and reads it, with the number of goroutines of opt.
//
// Revisions:
//   - 2026-12-21 21:09: initial creation
func ExportLoad(t *testing.T, m *gpt.GPT, vocab *tokenizer.Vocab, opt ExportOptions) Loaded {
	t.Helper()

	if err := Export(m, vocab, opt); err != nil {
		t.Fatal(err)
	}

	raw, err := os.ReadFile(opt.out)
	if err != nil {
		t.Fatal(err)
	}

	load := NewLoadOptions(opt.out).WithThreads(opt.threads)

	return Loaded{
		file:  raw,
		quant: LoadTensors(t, load),
		float: LoadTensors(t, load.WithFloat()),
	}
}

// LoadTensors loads a model and gives its tensors.
//
// Revisions:
//   - 2026-12-21 21:09: initial creation
func LoadTensors(t *testing.T, opt LoadOptions) [][]float32 {
	t.Helper()

	m, _, err := LoadWith(opt)
	if err != nil {
		t.Fatal(err)
	}

	must.Close(t, m)

	return ModelTensors(m)
}

// TestReadInto gives ReadInto a slice with the wrong size, and a file that became shorter.
//
// Revisions:
//   - 2026-12-21 21:09: initial creation
func TestReadInto(t *testing.T) {
	t.Parallel()

	var (
		b = NewBuilder()
		x = make([]float32, 3*PartValues)
	)

	if err := b.AddTensor("x", []int{len(x)}, TypeF32, x); err != nil {
		t.Fatal(err)
	}

	g, err := OpenBytes(t, EncodeKeys(t, b))
	if err != nil {
		t.Fatal(err)
	}

	if err := g.ReadInto("x", x[1:]); !errors.Is(err, ErrFormat) {
		t.Errorf("wrong size: %v, want ErrFormat", err)
	}

	short := int64(g.dataAt) + PartValues //nolint:gosec // a small file
	if err := os.Truncate(g.f.Name(), short); err != nil {
		t.Fatal(err)
	}

	if err := g.ReadInto("x", x); err == nil {
		t.Error("short file: no error")
	}
}

// TestPut quantizes the values of a Q6_K tensor again in two parts: the blocks must be the
// blocks of the full tensor.
//
// Revisions:
//   - 2026-12-21 21:09: initial creation
func TestPut(t *testing.T) {
	t.Parallel()

	const values, cut = 8 * SuperLen, 3 * SuperLen

	raw := make([]byte, values/SuperLen*TypeInfos()[TypeQ6_K].blockBytes)
	for i := range raw {
		raw[i] = byte(i * i) //nolint:gosec // any bytes
	}

	for b := range values / SuperLen { // the scale d of each block is 1
		copy(raw[(b+1)*len(raw)*SuperLen/values-HalfBytes:], []byte{0x00, 0x3c})
	}

	x, err := Dequantize(TypeQ6_K, raw, values)
	if err != nil {
		t.Fatal(err)
	}

	for kind := range map[algo.QKind]bool{algo.QKindQ8: true, algo.QKindQ4: true} {
		want, err := algo.Quantize(kind, x, 1, values)
		if err != nil {
			t.Fatal(err)
		}

		var (
			q, scales = want.Parts()
			got       = QuantParts{
				kind:   kind,
				q:      make([]byte, len(q)),
				scales: make([]float32, len(scales)),
			}
			half = len(raw) * cut / values
		)

		if err := errors.Join(
			got.Put(TypeQ6_K, raw[half:], cut, values),
			got.Put(TypeQ6_K, raw[:half], 0, cut),
		); err != nil {
			t.Fatal(err)
		}

		if !bytes.Equal(got.q, q) || !slices.Equal(got.scales, scales) {
			t.Errorf("%v: the blocks are not the same", kind)
		}
	}
}

// TestPartValues writes and reads a tensor of several parts for each type.
//
// Revisions:
//   - 2026-12-21 21:09: initial creation
func TestPartValues(t *testing.T) {
	t.Parallel()

	const threads = 3

	x := make([]float32, 2*threads*WindowParts*PartValues+3*Q1Len)
	for i := range x {
		x[i] = float32(i%1009)/100 - 5
	}

	b := NewBuilder()
	b.SetThreads(threads)

	for _, typ := range ExportTypes() {
		if err := b.AddTensor(typ.String(), []int{len(x)}, typ, x); err != nil {
			t.Fatal(err)
		}
	}

	g, err := OpenBytes(t, EncodeKeys(t, b))
	if err != nil {
		t.Fatal(err)
	}

	g.SetThreads(threads)

	for _, typ := range ExportTypes() {
		CheckTensor(t, g, typ, x)
	}
}

// CheckTensor checks the tensor with the name of typ: its bytes must be the bytes of Quantize
// for all values x in one call, and its values those of Dequantize.
//
// Revisions:
//   - 2026-12-21 21:09: initial creation
func CheckTensor(t *testing.T, g *File, typ Type, x []float32) {
	t.Helper()

	want, err := Quantize(typ, x)
	if err != nil {
		t.Fatal(err)
	}

	_, raw, err := g.RawTensor(typ.String())
	if err != nil || !bytes.Equal(raw, want) {
		t.Errorf("%v: other bytes in the file, error %v", typ, err)
	}

	values, err := Dequantize(typ, want, len(x))
	if err != nil {
		t.Fatal(err)
	}

	y, err := g.ReadTensor(typ.String())
	if err != nil || !slices.Equal(y, values) {
		t.Errorf("%v: other values, error %v", typ, err)
	}
}

// TestRunPartsPanic checks that a panic of fn goes to the caller of RunParts as a
// *safe.PanicError.
//
// Revisions:
//   - 2026-12-28 11:00: initial creation
func TestRunPartsPanic(t *testing.T) {
	t.Parallel()

	for _, bad := range []int{0, 5 * PartValues, 9 * PartValues} {
		p := must.Panic(t, func() {
			_ = RunParts(4, 10*PartValues, func(_, start, _ int) error {
				if start == bad {
					panic(bad)
				}

				return nil
			})
		})
		if p.Value() != bad {
			t.Errorf("panic %v, want %d", p.Value(), bad)
		}
	}
}
