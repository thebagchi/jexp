package internal

import (
	"bytes"
	"fmt"
	"io"
	"math"
	"math/rand/v2"
	"os"
	"path/filepath"
	"runtime"
	"slices"
	"testing"

	"github.com/thebagchi/jexp/nn/nanogpt_go/gpt"
	"github.com/thebagchi/jexp/nn/nanogpt_go/internal/must"
	"github.com/thebagchi/jexp/nn/nanogpt_go/tokenizer"
)

// F32Bytes is the size of a float32 value.
//
// Revisions:
//   - 2026-12-19 10:31: initial creation
const (
	F32Bytes = 4
)

// BlockValues is the number of values of BenchmarkBlocks: a 768 x 768 matrix of GPT-2.
//
// Revisions:
//   - 2026-12-19 21:41: initial creation
const (
	BlockValues = 768 * 768
)

// BenchContext, BenchLayers, BenchHeads and BenchEmbd are the size of the model of the
// file benchmarks: the GPT-2 vocabulary with 4 small layers. n_embd is a multiple of the
// block of Q1_0.
//
// Revisions:
//   - 2026-12-19 21:41: initial creation
const (
	BenchContext = 256
	BenchLayers  = 4
	BenchHeads   = 4
	BenchEmbd    = 128
)

// ExportTypes are the types of the matrices that Export writes.
//
// Revisions:
//   - 2026-12-19 21:41: initial creation
func ExportTypes() []Type {
	return []Type{TypeF32, TypeF16, TypeQ8_0, TypeQ4_0, TypeQ1_0}
}

// BenchmarkBlocks measures Dequantize of 768 x 768 values for each type that the reader
// knows, and Quantize for each type that Export writes; the bytes are the float32 values.
// The types that Quantize cannot write get random blocks.
//
// Revisions:
//   - 2026-12-19 10:31: initial creation
//   - 2026-12-19 21:41: a benchmark for each function, convention check
func BenchmarkBlocks(b *testing.B) {
	x := make([]float32, BlockValues)
	for i := range x {
		x[i] = float32(math.Sin(float64(i)))
	}

	types := make([]Type, 0, len(TypeInfos()))
	for t := range TypeInfos() {
		types = append(types, t)
	}

	slices.Sort(types)

	for _, typ := range types {
		raw := BlockData(b, typ, x)

		b.Run("decode/"+typ.String(), func(b *testing.B) {
			b.SetBytes(BlockValues * F32Bytes)

			for b.Loop() {
				if _, err := Dequantize(typ, raw, BlockValues); err != nil {
					b.Fatal(err)
				}
			}
		})

		if !slices.Contains(ExportTypes(), typ) {
			continue
		}

		b.Run("encode/"+typ.String(), func(b *testing.B) {
			b.SetBytes(BlockValues * F32Bytes)

			for b.Loop() {
				if _, err := Quantize(typ, x); err != nil {
					b.Fatal(err)
				}
			}
		})
	}
}

// BlockData gives the raw bytes of x as type typ: Quantize for the types that Export writes,
// else random bytes of the same size.
//
// Revisions:
//   - 2026-12-19 21:41: initial creation
func BlockData(b *testing.B, typ Type, x []float32) []byte {
	b.Helper()

	if slices.Contains(ExportTypes(), typ) {
		raw, err := Quantize(typ, x)
		if err != nil {
			b.Fatal(err)
		}

		return raw
	}

	n, err := RowBytes(typ, len(x))
	if err != nil {
		b.Fatal(err)
	}

	raw := make([]byte, n)
	_, _ = rand.NewChaCha8([32]byte{}).Read(raw)

	return raw
}

// BenchVocab gives the vocabulary of GPT-2, or skips the benchmark if vocab/gpt2.bin is not
// there.
//
// Revisions:
//   - 2026-12-19 21:41: initial creation
func BenchVocab(b *testing.B) *tokenizer.Vocab {
	b.Helper()

	v, err := tokenizer.LoadVocab(filepath.Join("..", "..", "vocab", "gpt2.bin"))
	if err != nil {
		b.Skip(err)
	}

	return v
}

// BenchModel gives a model with the vocabulary of GPT-2 and BenchLayers layers, with biases.
//
// Revisions:
//   - 2026-12-19 21:41: initial creation
//   - 2026-12-28 08:30: tb for the errors of the model
func BenchModel(tb testing.TB, v *tokenizer.Vocab) *gpt.GPT {
	tb.Helper()

	m := must.Get(gpt.New(gpt.NewConfig(BenchContext, v.Size()).
		WithLayers(BenchLayers, BenchHeads, BenchEmbd).
		WithBias(true))).Of(tb)
	must.Close(tb, m)
	m.InitWeights(1)

	return m
}

// FileSize gives the size of a file.
//
// Revisions:
//   - 2026-12-19 21:41: initial creation
func FileSize(b *testing.B, path string) int64 {
	b.Helper()

	st, err := os.Stat(path)
	if err != nil {
		b.Fatal(err)
	}

	return st.Size()
}

// BenchmarkExport measures Export of the model of BenchModel for each type of the matrices.
// The bytes are the bytes of the file.
//
// Revisions:
//   - 2026-12-19 21:41: initial creation
func BenchmarkExport(b *testing.B) {
	var (
		v = BenchVocab(b)
		m = BenchModel(b, v)
	)

	for _, typ := range ExportTypes() {
		b.Run(typ.String(), func(b *testing.B) {
			var (
				path = filepath.Join(b.TempDir(), "model.gguf")
				opt  = NewExportOptions(path).WithType(typ)
			)

			if err := Export(m, v, opt); err != nil {
				b.Fatal(err)
			}

			b.SetBytes(FileSize(b, path))

			for b.Loop() {
				if err := Export(m, v, opt); err != nil {
					b.Fatal(err)
				}
			}
		})
	}
}

// BenchmarkEncodeFile measures Builder.Encode of the model of BenchModel with Q8_0 matrices
// to memory, without the file system. The bytes are the bytes of the file.
//
// Revisions:
//   - 2026-12-19 21:41: initial creation
func BenchmarkEncodeFile(b *testing.B) {
	var (
		v   = BenchVocab(b)
		m   = BenchModel(b, v)
		out bytes.Buffer
		g   = NewBuilder()
	)

	SetModelKeys(g, m.Config(), NewExportOptions("").WithType(TypeQ8_0))
	SetVocabKeys(g, v, m.Config().VocabSize())

	if err := AddTensors(g, m, TypeQ8_0); err != nil {
		b.Fatal(err)
	}

	if err := g.Encode(&out); err != nil {
		b.Fatal(err)
	}

	b.SetBytes(int64(out.Len()))

	for b.Loop() {
		if err := g.Encode(io.Discard); err != nil {
			b.Fatal(err)
		}
	}
}

// LoadFunc is the type of Load and LoadFloat.
//
// Revisions:
//   - 2026-12-19 21:41: initial creation
type LoadFunc func(path string) (*gpt.GPT, *tokenizer.Vocab, error)

// BenchmarkLoad measures Load (the quantized matrices stay quantized) and LoadFloat (all
// float32) of the model of BenchModel for each type of the matrices. The bytes are the bytes
// of the file.
//
// Revisions:
//   - 2026-12-19 21:41: initial creation
func BenchmarkLoad(b *testing.B) {
	var (
		v   = BenchVocab(b)
		m   = BenchModel(b, v)
		dir = b.TempDir()
	)

	for _, typ := range ExportTypes() {
		path := filepath.Join(dir, typ.String()+".gguf")
		if err := Export(m, v, NewExportOptions(path).WithType(typ)); err != nil {
			b.Fatal(err)
		}

		size := FileSize(b, path)

		for name, load := range map[string]LoadFunc{
			"quant": Load,
			"float": LoadFloat,
		} {
			b.Run(name+"/"+typ.String(), func(b *testing.B) {
				b.SetBytes(size)

				for b.Loop() {
					m, _, err := load(path)
					if err != nil {
						b.Fatal(err)
					}

					must.OK(b, m.Close())
				}
			})
		}
	}
}

// ThreadsLayers and ThreadsEmbd are the size of the model of BenchmarkThreads: the vocabulary
// of GPT-2 and 32 million values.
//
// Revisions:
//   - 2026-12-21 21:09: initial creation
const (
	ThreadsLayers = 4
	ThreadsEmbd   = 512
)

// BenchmarkThreads measures Export and Load of a larger model with 1 goroutine, 2 and one for
// each CPU. The bytes are the bytes of the file.
//
// Revisions:
//   - 2026-12-21 21:09: initial creation
func BenchmarkThreads(b *testing.B) {
	var (
		v = BenchVocab(b)
		m = must.Get(gpt.New(gpt.NewConfig(BenchContext, v.Size()).
			WithLayers(ThreadsLayers, BenchHeads, ThreadsEmbd).
			WithBias(true))).Of(b)
		dir = b.TempDir()
	)

	must.Close(b, m)
	m.InitWeights(1)

	for _, typ := range []Type{TypeF16, TypeQ8_0} {
		for _, threads := range []int{1, 2, runtime.NumCPU()} {
			var (
				path = filepath.Join(dir, typ.String()+".gguf")
				name = fmt.Sprintf("%v/threads=%d", typ, threads)
				opt  = NewExportOptions(path).WithType(typ).WithThreads(threads)
				load = NewLoadOptions(path).WithThreads(threads)
			)

			if err := Export(m, v, opt); err != nil {
				b.Fatal(err)
			}

			size := FileSize(b, path)

			b.Run("export/"+name, func(b *testing.B) {
				b.SetBytes(size)

				for b.Loop() {
					if err := Export(m, v, opt); err != nil {
						b.Fatal(err)
					}
				}
			})

			b.Run("load/"+name, func(b *testing.B) {
				b.SetBytes(size)

				for b.Loop() {
					m, _, err := LoadWith(load)
					if err != nil {
						b.Fatal(err)
					}

					must.OK(b, m.Close())
				}
			})
		}
	}
}

// BenchmarkVocab measures the vocabulary keys of GPT-2: SetVocabKeys ("keys"), and
// BPEVocab, which makes the vocabulary from the tokens and the merge rules of a file
// without the key nanogpt_go.vocab ("bpe"), as a file of llama.cpp. The bytes are the bytes
// of the vocabulary file of package tokenizer.
//
// Revisions:
//   - 2026-12-19 21:41: initial creation
func BenchmarkVocab(b *testing.B) {
	var (
		v    = BenchVocab(b)
		size = int64(len(v.Bytes()))
		g    = NewBuilder()
	)

	b.Run("keys", func(b *testing.B) {
		b.SetBytes(size)

		for b.Loop() {
			SetVocabKeys(NewBuilder(), v, v.Size())
		}
	})

	SetVocabKeys(g, v, v.Size())

	g.keys = g.keys[1:] // the first key is nanogpt_go.vocab
	delete(g.index, KeyNanoVocab)

	path := filepath.Join(b.TempDir(), "vocab.gguf")
	if err := g.Write(path); err != nil {
		b.Fatal(err)
	}

	f, err := Open(path)
	if err != nil {
		b.Fatal(err)
	}

	b.Cleanup(func() {
		_ = f.Close()
	})

	b.Run("bpe", func(b *testing.B) {
		b.SetBytes(size)

		for b.Loop() {
			if _, err := BPEVocab(f); err != nil {
				b.Fatal(err)
			}
		}
	})
}

// BenchmarkOpen measures Open of the file of BenchmarkLoad with Q8_0 matrices: the header,
// the keys (with the vocabulary) and the tensor list. The bytes are the bytes before the
// tensor data.
//
// Revisions:
//   - 2026-12-19 21:41: initial creation
func BenchmarkOpen(b *testing.B) {
	var (
		v    = BenchVocab(b)
		path = filepath.Join(b.TempDir(), "model.gguf")
	)

	if err := Export(
		BenchModel(b, v),
		v,
		NewExportOptions(path).WithType(TypeQ8_0),
	); err != nil {
		b.Fatal(err)
	}

	g, err := Open(path)
	if err != nil {
		b.Fatal(err)
	}

	b.SetBytes(int64(g.dataAt)) //nolint:gosec // a small file
	_ = g.Close()

	for b.Loop() {
		g, err := Open(path)
		if err != nil {
			b.Fatal(err)
		}

		_ = g.Close()
	}
}
