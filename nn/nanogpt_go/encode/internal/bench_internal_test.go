package internal

import (
	"io"
	"os"
	"path/filepath"
	"runtime"
	"strconv"
	"strings"
	"testing"

	"github.com/thebagchi/jexp/nn/nanogpt_go/tokenizer"
)

// BenchCopies is the number of copies of readme.txt in the text of BenchmarkEncode;
// BenchChunk is the size of a part.
//
// Revisions:
//   - 2026-12-19 21:41: initial creation
//   - 2026-12-22 09:57: a fixed text for the tokenizer benchmarks
const (
	BenchCopies = 128
	BenchChunk  = 256 << 10
)

// BenchmarkEncode measures Encode of copies of readme.txt with the GPT-2 vocabulary, with 1
// goroutine and with one for each CPU. The bytes are the bytes of the text. It needs
// vocab/gpt2.bin.
//
// Revisions:
//   - 2026-12-19 21:41: initial creation
//   - 2026-12-22 09:57: a fixed text for the tokenizer benchmarks
func BenchmarkEncode(b *testing.B) {
	vocab, err := tokenizer.LoadVocab(filepath.Join("..", "..", "vocab", "gpt2.bin"))
	if err != nil {
		b.Skip(err)
	}

	text := strings.Repeat(ReadmeText(b)+"\n\n", BenchCopies)

	for _, workers := range []int{1, runtime.NumCPU()} {
		b.Run("workers="+strconv.Itoa(workers), func(b *testing.B) {
			opt := NewOptions("", "", "").WithWorkers(workers).WithChunk(BenchChunk)

			b.SetBytes(int64(len(text)))

			for b.Loop() {
				j := Job{
					vocab: vocab,
					in:    strings.NewReader(text),
					out:   io.Discard,
					log:   io.Discard,
					opt:   opt,
				}

				if _, err := Encode(b.Context(), j); err != nil {
					b.Fatal(err)
				}
			}
		})
	}
}

// ReadmeText gives the text of testdata/readme.txt: a copy of README.md that does not change.
// The results of the benchmark depend on this text, thus an edit needs a new baseline.
//
// Revisions:
//   - 2026-12-19 21:41: initial creation
//   - 2026-12-22 09:57: a fixed text for the tokenizer benchmarks
func ReadmeText(tb testing.TB) string {
	tb.Helper()

	raw, err := os.ReadFile(filepath.Join("..", "..", "testdata", "readme.txt"))
	if err != nil {
		tb.Fatal(err)
	}

	return string(raw)
}
