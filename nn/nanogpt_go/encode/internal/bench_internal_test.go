package internal

import (
	"io"
	"os"
	"path/filepath"
	"runtime"
	"strconv"
	"strings"
	"testing"

	"github.com/thebagchi/jexp/nn/nanogpt_go/data"
	"github.com/thebagchi/jexp/nn/nanogpt_go/internal/must"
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
					docs:  nil,
					bos:   0,
					out:   io.Discard,
					log:   io.Discard,
					total: 0,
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

// BenchDocBytes is the size of a document of BenchmarkEncodeDocs: about the mean document of
// OpenWebText (38 GB of text in 8 million documents).
//
// Revisions:
//   - 2026-12-31 22:27: initial creation
const (
	BenchDocBytes = 4500
)

// BenchDocs gives the documents of a text: whole paragraphs, at least BenchDocBytes bytes in
// each document, but the last one.
//
// No benchmark: benchmark setup.
//
// Revisions:
//   - 2026-12-31 22:27: initial creation
func BenchDocs(text string) []string {
	var (
		docs []string
		doc  strings.Builder
	)

	for para := range strings.SplitSeq(text, "\n\n") {
		if doc.Len() > 0 {
			doc.WriteString("\n\n")
		}

		if doc.WriteString(para); doc.Len() >= BenchDocBytes {
			docs = append(docs, doc.String())
			doc.Reset()
		}
	}

	return append(docs, doc.String())
}

// BenchmarkEncodeDocs measures Encode of the documents of a token file (BenchDocs of
// BenchCopies copies of readme.txt with GPT-2, <|endoftext|> after each one) into GPT-2
// tokens again, with 1 goroutine and with one for each CPU. The bytes are the bytes of the
// text. It needs vocab/gpt2.bin.
//
// Revisions:
//   - 2026-12-31 22:25: initial creation
//   - 2026-12-31 22:27: documents of the size of OpenWebText (BenchDocs)
func BenchmarkEncodeDocs(b *testing.B) {
	vocab, err := tokenizer.LoadVocab(filepath.Join("..", "..", "vocab", "gpt2.bin"))
	if err != nil {
		b.Skip(err)
	}

	var (
		text   = strings.Repeat(ReadmeText(b)+"\n\n", BenchCopies)
		docs   = BenchDocs(text)
		eot, _ = vocab.DocumentStart()
		raw    []byte
		path   = filepath.Join(b.TempDir(), "train.bin")
	)

	for _, doc := range docs {
		raw = AppendIDs(raw, append(must.Get(vocab.EncodeOrdinary(doc)).Of(b), eot))
	}

	must.OK(b, os.WriteFile(path, raw, 0o600))

	tokens := must.Get(data.OpenTokens(path)).Of(b)
	b.Cleanup(func() {
		_ = tokens.Close()
	})

	for _, workers := range []int{1, runtime.NumCPU()} {
		b.Run("workers="+strconv.Itoa(workers), func(b *testing.B) {
			opt := NewDocOptions("", "", "").WithWorkers(workers).WithChunk(BenchChunk)

			b.SetBytes(int64(len(strings.Join(docs, ""))))

			for b.Loop() {
				var (
					r = must.Get(NewDocReader(tokens, vocab, 0)).Of(b)
					j = Job{
						vocab: vocab,
						in:    nil,
						docs:  r,
						bos:   eot,
						out:   io.Discard,
						log:   io.Discard,
						total: 0,
						opt:   opt,
					}
				)

				must.Get(Encode(b.Context(), j)).Of(b)
			}
		})
	}
}

// BenchSep is the separator of the documents of BenchmarkEncodeText: a line that is not in
// readme.txt.
//
// Revisions:
//   - 2026-12-31 23:48: initial creation
const (
	BenchSep = "\n<doc>\n"
)

// BenchmarkEncodeText measures Encode of a text of documents (BenchDocs of BenchCopies copies
// of readme.txt, BenchSep between them) with the GPT-2 vocabulary, with 1 goroutine and with
// one for each CPU: DocCut, EncodeText. The bytes are the bytes of the text. It needs
// vocab/gpt2.bin.
//
// Revisions:
//   - 2026-12-31 23:48: initial creation
func BenchmarkEncodeText(b *testing.B) {
	vocab, err := tokenizer.LoadVocab(filepath.Join("..", "..", "vocab", "gpt2.bin"))
	if err != nil {
		b.Skip(err)
	}

	var (
		copies = strings.Repeat(ReadmeText(b)+"\n\n", BenchCopies)
		text   = strings.Join(BenchDocs(copies), BenchSep)
		eot, _ = vocab.DocumentStart()
	)

	for _, workers := range []int{1, runtime.NumCPU()} {
		b.Run("workers="+strconv.Itoa(workers), func(b *testing.B) {
			opt := NewOptions("", "", "").WithWorkers(workers).WithChunk(BenchChunk).
				WithDocSep(BenchSep)

			b.SetBytes(int64(len(text)))

			for b.Loop() {
				j := Job{
					vocab: vocab,
					in:    strings.NewReader(text),
					docs:  nil,
					bos:   eot,
					out:   io.Discard,
					log:   io.Discard,
					total: 0,
					opt:   opt,
				}

				if _, err := Encode(b.Context(), j); err != nil {
					b.Fatal(err)
				}
			}
		})
	}
}
