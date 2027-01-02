package internal

import (
	"bytes"
	"errors"
	"math"
	"path/filepath"
	"reflect"
	"slices"
	"strings"
	"testing"

	"github.com/thebagchi/jexp/nn/nanogpt_go/gpt"
	"github.com/thebagchi/jexp/nn/nanogpt_go/internal/must"
	"github.com/thebagchi/jexp/nn/nanogpt_go/internal/progress"
	"github.com/thebagchi/jexp/nn/nanogpt_go/simd/algo"
	"github.com/thebagchi/jexp/nn/nanogpt_go/tokenizer"
)

// RefFile is the file of gguf-py (tools/gguf_testdata.py).
//
// Revisions:
//   - 2026-12-19 00:19: initial creation
const (
	RefFile = "testdata/ref.gguf"
)

// RelTolerance is the difference that TestDequantize accepts, relative to the largest value
// of a block: the order of the float32 operations is not the same as in numpy.
//
// Revisions:
//   - 2026-12-19 00:19: initial creation
const (
	RelTolerance = 1e-6
)

// OpenRef opens the file of gguf-py.
//
// Revisions:
//   - 2026-12-19 00:19: initial creation
func OpenRef(t *testing.T) *File {
	t.Helper()

	g, err := Open(RefFile)
	if err != nil {
		t.Fatal(err)
	}

	t.Cleanup(func() {
		_ = g.Close()
	})

	return g
}

// TestReadKeys reads a key of each value type from the file of gguf-py.
//
// Revisions:
//   - 2026-12-19 00:19: initial creation
//   - 2026-12-19 10:31: quantized matrices, Q1_0, SWAR decoders, var blocks
func TestReadKeys(t *testing.T) {
	t.Parallel()

	var (
		g    = OpenRef(t)
		want = map[string]any{
			"test.string":   "GGUF ä",
			"test.uint8":    uint8(200),
			"test.int8":     int8(-100),
			"test.uint16":   uint16(60000),
			"test.int16":    int16(-30000),
			"test.uint32":   uint32(4000000000),
			"test.int32":    int32(-2000000000),
			"test.float32":  float32(1.5),
			"test.uint64":   uint64(1 << 40),
			"test.int64":    int64(-(1 << 40)),
			"test.float64":  0.1,
			"test.bool":     true,
			"test.strings":  []string{"a", "bc", ""},
			"test.int32s":   []int32{1, -2, 3},
			"test.float32s": []float32{0.5, 1.5},
		}
	)

	for key, w := range want {
		if v, ok := g.Value(key); !ok || !reflect.DeepEqual(v, w) {
			t.Errorf("%s = %#v, want %#v", key, v, w)
		}
	}

	if v, ok := g.Uint("test.int16"); ok {
		t.Errorf("Uint of a negative value: %d", v)
	}
}

// TestDequantize compares the values of each tensor type with the values of gguf-py.
//
// Revisions:
//   - 2026-12-19 00:19: initial creation
func TestDequantize(t *testing.T) {
	t.Parallel()

	g := OpenRef(t)

	for _, tensor := range g.Tensors() {
		name := tensor.Name()
		if !strings.HasPrefix(name, "blocks.") || strings.HasSuffix(name, ".f32") {
			continue
		}

		got, err := g.ReadTensor(name)
		if err != nil {
			t.Fatal(err)
		}

		want, err := g.ReadTensor(name + ".f32")
		if err != nil {
			t.Fatal(err)
		}

		CompareBlocks(t, name, got, want)
	}
}

// CompareBlocks compares the values of two tensors, block of 32 by block of 32.
//
// Revisions:
//   - 2026-12-19 00:19: initial creation
func CompareBlocks(t *testing.T, name string, got, want []float32) {
	t.Helper()

	if len(got) != len(want) {
		t.Fatalf("%s: %d values, want %d", name, len(got), len(want))
	}

	for start := 0; start < len(want); start += BlockLen {
		var top float64

		for _, v := range want[start:min(start+BlockLen, len(want))] {
			top = max(top, math.Abs(float64(v)))
		}

		for i := start; i < min(start+BlockLen, len(want)); i++ {
			if math.Abs(float64(got[i]-want[i])) > RelTolerance*top {
				t.Fatalf("%s: value %d is %g, want %g", name, i, got[i], want[i])
			}
		}
	}
}

// TestQuantize compares the bytes of Quantize with the quantization of gguf-py.
//
// Revisions:
//   - 2026-12-19 00:19: initial creation
//   - 2026-12-19 10:31: quantized matrices, Q1_0, SWAR decoders, var blocks
func TestQuantize(t *testing.T) {
	t.Parallel()

	g := OpenRef(t)

	src, err := g.ReadTensor("quant.src")
	if err != nil {
		t.Fatal(err)
	}

	for _, typ := range []Type{TypeF16, TypeQ8_0, TypeQ4_0, TypeQ1_0} {
		_, want, err := g.RawTensor("quant." + typ.String())
		if err != nil {
			t.Fatal(err)
		}

		got, err := Quantize(typ, src)
		if err != nil {
			t.Fatal(err)
		}

		if !bytes.Equal(got, want) {
			t.Errorf("%v: the bytes are not the bytes of gguf-py", typ)
		}
	}
}

// TestHalf changes each float16 that is not NaN into a float32 and back.
//
// Revisions:
//   - 2026-12-19 00:19: initial creation
func TestHalf(t *testing.T) {
	t.Parallel()

	for h := range 1 << 16 {
		f := HalfToFloat(uint16(h))
		if f != f { // NaN
			continue
		}

		if back := FloatToHalf(f); back != uint16(h) {
			t.Fatalf("%#04x -> %g -> %#04x", h, f, back)
		}
	}

	cases := map[float32]uint16{
		65504:            0x7bff,
		65520:            0x7c00, // rounds up to infinity
		1e-8:             0x0000,
		5.9604645e-8:     0x0001,
		-2.9802322e-8:    0x8000, // half of the smallest step: ties to even
		1.0009765625:     0x3c01,
		1.00048828125:    0x3c00, // tie: even
		1.00146484375:    0x3c02, // tie: even
		float32(math.Pi): 0x4248,
	}

	for f, want := range cases {
		if got := FloatToHalf(f); got != want {
			t.Errorf("FloatToHalf(%g) = %#04x, want %#04x", f, got, want)
		}
	}
}

// TestWriteRead writes keys and tensors with Builder and reads them with Open.
//
// Revisions:
//   - 2026-12-19 00:19: initial creation
//   - 2026-12-19 10:31: quantized matrices, Q1_0, SWAR decoders, var blocks
func TestWriteRead(t *testing.T) {
	t.Parallel()

	var (
		path = filepath.Join(t.TempDir(), "test.gguf")
		keys = map[string]any{
			"a.string":  "text",
			"a.uint32":  uint32(7),
			"a.int64":   int64(-3),
			"a.float32": float32(0.25),
			"a.bool":    true,
			"a.strings": []string{"x", "yz"},
			"a.bytes":   []uint8{1, 2, 3},
			"a.int32s":  []int32{-1, 5},
		}
	)

	b := NewBuilder()
	for k, v := range keys {
		b.Set(k, v)
	}

	x := make([]float32, 2*BlockLen)
	for i := range x {
		x[i] = float32(i)/10 - 3
	}

	for _, typ := range []Type{TypeF32, TypeF16, TypeQ8_0, TypeQ4_0} {
		if err := b.AddTensor("t."+typ.String(), []int{BlockLen, 2}, typ, x); err != nil {
			t.Fatal(err)
		}
	}

	if err := b.Write(path); err != nil {
		t.Fatal(err)
	}

	g, err := Open(path)
	if err != nil {
		t.Fatal(err)
	}

	defer func() {
		_ = g.Close()
	}()

	CheckKeys(t, g, keys)
	CheckWritten(t, g, x)
}

// CheckKeys compares the keys of a file with the keys that were written.
//
// Revisions:
//   - 2026-12-19 00:19: initial creation
func CheckKeys(t *testing.T, g *File, keys map[string]any) {
	t.Helper()

	for k, want := range keys {
		if v, ok := g.Value(k); !ok || !reflect.DeepEqual(v, want) {
			t.Errorf("%s = %#v, want %#v", k, v, want)
		}
	}
}

// CheckWritten compares the tensors of TestWriteRead with x after a quantization.
//
// Revisions:
//   - 2026-12-19 00:19: initial creation
func CheckWritten(t *testing.T, g *File, x []float32) {
	t.Helper()

	for _, typ := range []Type{TypeF32, TypeF16, TypeQ8_0, TypeQ4_0} {
		name := "t." + typ.String()

		got, err := g.ReadTensor(name)
		if err != nil {
			t.Fatal(err)
		}

		raw, _ := Quantize(typ, x)
		want, _ := Dequantize(typ, raw, len(x))

		if !reflect.DeepEqual(got, want) {
			t.Errorf("%s: %v, want %v", name, got[:4], want[:4])
		}

		if tensor, _ := g.Tensor(
			name,
		); !reflect.DeepEqual(
			tensor.Dims(),
			[]int{BlockLen, 2},
		) {
			t.Errorf("%s: sizes %v", name, tensor.Dims())
		}
	}
}

// TestModel writes a model with Export and reads it with Load, with and without biases.
//
// Revisions:
//   - 2026-12-19 00:19: initial creation
//   - 2026-12-19 10:31: quantized matrices, Q1_0, SWAR decoders, var blocks
func TestModel(t *testing.T) {
	t.Parallel()

	vocab := SmallVocab(t)

	for _, bias := range []bool{false, true} {
		var (
			cfg = gpt.NewConfig(16, vocab.Size()+3).
				WithLayers(2, 2, BlockLen).
				WithBias(bias)
			m = must.Get(gpt.New(cfg)).Of(t)
		)

		must.Close(t, m)
		m.InitWeights(1)

		for i := range m.Params() { // biases that are not zero
			m.Params()[i] += float32(i%7) / 100
		}

		path := filepath.Join(t.TempDir(), "model.gguf")
		if err := Export(m, vocab, NewExportOptions(path).WithName("test")); err != nil {
			t.Fatal(err)
		}

		got, gotVocab, err := Load(path)
		if err != nil {
			t.Fatal(err)
		}

		must.Close(t, got)

		if got.Config() != cfg || !reflect.DeepEqual(got.Params(), m.Params()) {
			t.Errorf("bias %v: the model is not the same: %+v", bias, got.Config())
		}

		if !bytes.Equal(gotVocab.Bytes(), vocab.Bytes()) {
			t.Errorf("bias %v: the vocabulary is not the same", bias)
		}
	}
}

// TestQuantModel writes a model with quantized matrices and reads it with Load (the
// matrices stay quantized) and with float (all float32): the decoded rows of each
// quantized matrix must be the float32 values.
//
// Revisions:
//   - 2026-12-19 10:31: initial creation
//   - 2026-12-22 21:28: wte in Q8_0 for Q4_0 and Q1_0, and an own Team for CropBlockSize
func TestQuantModel(t *testing.T) {
	t.Parallel()

	var (
		vocab = SmallVocab(t)
		cfg   = gpt.NewConfig(16, vocab.Size()+3).WithLayers(2, 2, Q1Len).WithBias(true)
		m     = must.Get(gpt.New(cfg)).Of(t)
	)

	must.Close(t, m)
	m.InitWeights(2)

	for _, typ := range []Type{TypeQ8_0, TypeQ4_0, TypeQ1_0} {
		path := filepath.Join(t.TempDir(), "model.gguf")
		if err := Export(m, vocab, NewExportOptions(path).WithType(typ)); err != nil {
			t.Fatal(err)
		}

		q, _, err := Load(path)
		if err != nil {
			t.Fatal(err)
		}

		must.Close(t, q)

		f, _, err := LoadFloat(path)
		if err != nil {
			t.Fatal(err)
		}

		must.Close(t, f)

		if !q.Quantized() || f.Quantized() {
			t.Fatalf("%v: quantized %v, float %v", typ, q.Quantized(), f.Quantized())
		}

		for _, i := range gpt.QuantTensors() {
			CompareDecoded(t, q.QuantTensor(i), f.Tensor(i))
		}

		CheckKinds(t, q, typ)
	}
}

// CheckKinds checks the kinds of the quantized tensors of q from a file of type typ:
// token_embd is Q8_0, the other matrices have the kind of typ.
//
// Revisions:
//   - 2026-12-22 21:28: initial creation
func CheckKinds(t *testing.T, q *gpt.GPT, typ Type) {
	t.Helper()

	for _, i := range gpt.QuantTensors() {
		want := DirectKinds()[typ]
		if i == gpt.TensorWte {
			want = algo.QKindQ8
		}

		if got := q.QuantTensor(i).Kind(); got != want {
			t.Errorf("%v: tensor %s is %v, want %v", typ, gpt.TensorName(i), got, want)
		}
	}
}

// CompareDecoded compares the decoded rows of a quantized matrix with float32 values.
//
// Revisions:
//   - 2026-12-19 10:31: initial creation
func CompareDecoded(t *testing.T, qm *algo.QMatrix, want []float32) {
	t.Helper()

	row := make([]float32, qm.Cols())

	for r := range qm.Rows() {
		qm.DecodeRow(row, r, 0)

		if !slices.Equal(row, want[r*qm.Cols():(r+1)*qm.Cols()]) {
			t.Fatalf("%v: row %d is not the float32 row", qm.Kind(), r)
		}
	}
}

// SmallVocab trains a small byte-level BPE vocabulary.
//
// Revisions:
//   - 2026-12-19 00:19: initial creation
//   - 2027-01-02 12:58: tb for the fuzz tests
func SmallVocab(tb testing.TB) *tokenizer.Vocab {
	tb.Helper()

	text := strings.Repeat("the cat sat on the mat. The rat ate the hat! 12 345\n\n", 20)

	vocab, err := tokenizer.Train(tokenizer.KindBytes, text+EndOfText, 300)
	if err != nil {
		tb.Fatal(err)
	}

	return vocab
}

// TestBPEVocab reads the vocabulary from the tokens and the merges, without the key
// nanogpt_go.vocab, and compares the token ids of a text.
//
// Revisions:
//   - 2026-12-19 00:19: initial creation
//   - 2026-12-19 10:31: quantized matrices, Q1_0, SWAR decoders, var blocks
func TestBPEVocab(t *testing.T) {
	t.Parallel()

	var (
		vocab = SmallVocab(t)
		b     = NewBuilder()
	)
	SetVocabKeys(b, vocab, vocab.Size()+2)

	b.keys = b.keys[1:] // the first key is nanogpt_go.vocab
	delete(b.index, KeyNanoVocab)

	path := filepath.Join(t.TempDir(), "vocab.gguf")
	if err := b.Write(path); err != nil {
		t.Fatal(err)
	}

	g, err := Open(path)
	if err != nil {
		t.Fatal(err)
	}

	defer func() {
		_ = g.Close()
	}()

	got, err := LoadVocab(g)
	if err != nil {
		t.Fatal(err)
	}

	text := "The cat ate 12 rats on the mat.\n\nthe end ü"
	want, _ := vocab.Encode(text)

	ids, err := got.Encode(text)
	if err != nil || !reflect.DeepEqual(ids, want) {
		t.Errorf("Encode: %v %v, want %v", ids, err, want)
	}

	if got.Decode(ids) != text {
		t.Errorf("Decode: %q", got.Decode(ids))
	}
}

// TestByteRunes checks the byte-to-unicode form: 256 different characters, and the
// characters of GPT-2 for the space and the line end.
//
// Revisions:
//   - 2026-12-19 00:19: initial creation
//   - 2026-12-19 10:31: quantized matrices, Q1_0, SWAR decoders, var blocks
func TestByteRunes(t *testing.T) {
	t.Parallel()

	var (
		runes = ByteRunes()
		seen  = map[rune]bool{}
	)

	for _, r := range runes {
		seen[r] = true
	}

	if len(seen) != ByteCount || runes[' '] != 'Ġ' || runes['\n'] != 'Ċ' || runes['a'] != 'a' {
		t.Errorf(
			"%d characters, space %q, line end %q",
			len(seen),
			runes[' '],
			runes['\n'],
		)
	}
}

// SmallModel writes a model file of one layer with random weights (ckpt.bin), and its
// vocabulary file (SmallVocab), in a temporary folder. It gives the paths of the two files.
//
// No benchmark: a test helper.
//
// Revisions:
//   - 2027-01-01 07:21: initial creation (from TestRunLog)
func SmallModel(t *testing.T) (string, string) {
	t.Helper()

	var (
		vocab     = SmallVocab(t)
		dir       = t.TempDir()
		vocabPath = filepath.Join(dir, "vocab.bin")
		model     = filepath.Join(dir, "ckpt.bin")
		cfg       = gpt.NewConfig(8, vocab.Size()).WithLayers(1, 1, 8)
		m         = must.Get(gpt.New(cfg)).Of(t)
	)

	must.Close(t, m)
	m.InitWeights(1)
	must.OK(t, vocab.Save(vocabPath))
	must.OK(t, m.Save(model, gpt.NewInfo("small")))

	return model, vocabPath
}

// TestRunLog writes the GGUF file of a small model file with a writer of the log: the log
// must name the GGUF file, and options without NewOptions must give ErrOption.
//
// Revisions:
//   - 2027-01-01 00:10: initial creation
//   - 2027-01-01 07:21: the files of SmallModel
func TestRunLog(t *testing.T) {
	t.Parallel()

	var (
		model, vocabPath = SmallModel(t)
		dir              = filepath.Dir(model)
		log              strings.Builder
	)

	must.OK(t, Run(t.Context(), NewOptions(model).WithVocab(vocabPath).WithLog(&log)))

	want := "wrote " + filepath.Join(dir, "ckpt.gguf")
	if !strings.HasPrefix(log.String(), want) {
		t.Errorf("log %q, want %q", log.String(), want)
	}

	var zero Options

	if err := Run(t.Context(), zero); !errors.Is(err, ErrOption) {
		t.Errorf("Run of the zero Options: %v, want ErrOption", err)
	}
}

// TestRunProgress writes the GGUF file of a small model file with a progress function: the
// values must be 1 and 2 of 2 steps. A function that panics must give ErrPanic.
//
// Revisions:
//   - 2027-01-01 07:21: initial creation
func TestRunProgress(t *testing.T) {
	t.Parallel()

	var (
		model, vocabPath = SmallModel(t)
		opt              = NewOptions(model).WithVocab(vocabPath).WithLog(nil)
		got              []string
	)

	must.OK(t, Run(t.Context(), opt.WithProgress(func(p progress.Progress) {
		got = append(got, p.String())
	})))

	want := []string{"gguf: 1 of 2 steps", "gguf: 2 of 2 steps"}
	if !slices.Equal(got, want) {
		t.Errorf("got %q, want %q", got, want)
	}

	err := Run(t.Context(), opt.WithProgress(func(progress.Progress) {
		panic("a bad progress function")
	}))
	if !errors.Is(err, progress.ErrPanic) {
		t.Errorf("panic: %v, want ErrPanic", err)
	}
}

// TestRunVocabSize checks that a vocabulary with more tokens than the model (as vocab/gpt2.bin
// for a model of train --vocab) gives ErrOption and a hint to --vocab.
//
// Revisions:
//   - 2027-01-01 08:01: initial creation
func TestRunVocabSize(t *testing.T) {
	t.Parallel()

	var (
		model, _ = SmallModel(t)
		text     = strings.Repeat("many words: abcdefghijklmnopqrstuvwxyz. ", 50)
		vocab    = must.Get(tokenizer.Train(tokenizer.KindBytes, text, 400)).Of(t)
		big      = filepath.Join(t.TempDir(), "big.bin")
	)

	must.OK(t, vocab.Save(big))

	err := Run(t.Context(), NewOptions(model).WithVocab(big).WithLog(nil))
	if !errors.Is(err, ErrOption) || !strings.Contains(err.Error(), "--vocab") {
		t.Errorf("%d tokens: %v, want ErrOption and --vocab", vocab.Size(), err)
	}
}
