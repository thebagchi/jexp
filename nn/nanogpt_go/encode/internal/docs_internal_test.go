package internal

import (
	"bytes"
	"encoding/binary"
	"errors"
	"io"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"testing"

	"github.com/thebagchi/jexp/nn/nanogpt_go/data"
	"github.com/thebagchi/jexp/nn/nanogpt_go/internal/must"
	"github.com/thebagchi/jexp/nn/nanogpt_go/tokenizer"
)

// DocVocabs trains the source and the target vocabulary of the tests of the documents on
// README.md, both with the special tokens of nanogpt_go; it also gives the documents: the
// paragraphs of README.md, and one empty document.
//
// Revisions:
//   - 2026-12-31 22:24: initial creation
func DocVocabs(t *testing.T) (*tokenizer.Vocab, *tokenizer.Vocab, []string) {
	t.Helper()

	var (
		text = string(must.Get(os.ReadFile(filepath.Join("..", "..", "README.md"))).Of(t))
		ours = tokenizer.FamilyNanogptGo
	)

	var (
		src = tokenizer.NewOptions(tokenizer.KindBytes, 400).WithSpecials(ours)
		dst = tokenizer.NewOptions(tokenizer.KindUnigram, 500).WithSpecials(ours)
	)

	return must.Get(tokenizer.TrainWith(text, src)).Of(t),
		must.Get(tokenizer.TrainWith(text, dst)).Of(t),
		append(strings.Split(text, "\n\n"), "")
}

// DocRaw gives the token file of the documents with the vocabulary: each one followed by the
// start token of the vocabulary (as <|endoftext|> in openwebtext).
//
// Revisions:
//   - 2026-12-31 22:24: initial creation
func DocRaw(t *testing.T, vocab *tokenizer.Vocab, docs []string) []byte {
	t.Helper()

	var (
		sep, _ = vocab.DocumentStart()
		raw    []byte
	)

	for _, doc := range docs {
		raw = AppendIDs(raw, append(must.Get(vocab.EncodeOrdinary(doc)).Of(t), sep))
	}

	return raw
}

// AppendIDs adds the token ids of a test vocabulary to raw as uint16 values.
//
// No benchmark: test setup.
//
// Revisions:
//   - 2026-12-31 22:30: initial creation
func AppendIDs(raw []byte, ids []int32) []byte {
	for _, id := range ids {
		raw = binary.LittleEndian.AppendUint16(raw, uint16(id)) //nolint:gosec // < 65536
	}

	return raw
}

// WriteDocs writes the token file of DocRaw and opens it.
//
// Revisions:
//   - 2026-12-31 22:24: initial creation
func WriteDocs(t *testing.T, vocab *tokenizer.Vocab, docs []string) *data.Tokens {
	t.Helper()

	path := filepath.Join(t.TempDir(), "train.bin")
	must.OK(t, os.WriteFile(path, DocRaw(t, vocab, docs), 0o600))

	tokens := must.Get(data.OpenTokens(path)).Of(t)
	t.Cleanup(func() {
		_ = tokens.Close()
	})

	return tokens
}

// WantDocs gives the tokens of the documents that are not empty with the target vocabulary,
// the start token before each one, up to the document that reaches maxBytes (0: all).
//
// Revisions:
//   - 2026-12-31 22:24: initial creation
func WantDocs(t *testing.T, vocab *tokenizer.Vocab, docs []string, maxBytes int) []int32 {
	t.Helper()

	var (
		bos, _ = vocab.DocumentStart()
		ids    []int32
		n      = 0
	)

	for _, doc := range docs {
		if doc == "" || (maxBytes > 0 && n >= maxBytes) {
			continue
		}

		n += len(doc)
		ids = append(append(ids, bos), must.Get(vocab.EncodeOrdinary(doc)).Of(t)...)
	}

	return ids
}

// TestEncodeDocs encodes the documents of a token file again with several part sizes,
// goroutines and limits, and checks the tokens: the start token, then the tokens of each
// document.
//
// Revisions:
//   - 2026-12-31 22:24: initial creation
func TestEncodeDocs(t *testing.T) {
	t.Parallel()

	var (
		src, dst, docs = DocVocabs(t)
		tokens         = WriteDocs(t, src, docs)
	)

	cases := [][3]int{
		{1, MinChunk, 0},
		{1, MinChunk, 3000},
		{1, 1 << 20, 0},
		{3, MinChunk, 0},
		{3, MinChunk, 3000},
		{3, 1 << 20, 3000},
	}

	for _, c := range cases {
		workers, chunk, limit := c[0], c[1], c[2]

		var (
			opt = NewDocOptions("", "", "").WithWorkers(workers).WithChunk(chunk)
			r   = must.Get(NewDocReader(tokens, src, int64(limit))).Of(t)
		)

		got := EncodeWith(t, r, dst, opt)
		if !slices.Equal(got, WantDocs(t, dst, docs, limit)) {
			t.Errorf("workers %d, chunk %d, limit %d: other tokens", workers, chunk,
				limit)
		}
	}
}

// EncodeWith runs Encode on the documents of r with the vocabulary dst and the options opt,
// and gives the token ids.
//
// Revisions:
//   - 2026-12-31 22:30: initial creation
func EncodeWith(t *testing.T, r *DocReader, dst *tokenizer.Vocab, opt Options) []int32 {
	t.Helper()

	var (
		out    bytes.Buffer
		bos, _ = dst.DocumentStart()
		j      = Job{
			vocab: dst,
			in:    nil,
			docs:  r,
			bos:   bos,
			out:   &out,
			log:   io.Discard,
			total: 0,
			opt:   opt,
		}
	)

	must.Get(Encode(t.Context(), j)).Of(t)

	return ReadIDs(out.Bytes())
}

// ReadIDs gives the uint16 token ids of raw.
//
// Revisions:
//   - 2026-12-31 22:24: initial creation
func ReadIDs(raw []byte) []int32 {
	ids := make([]int32, len(raw)/TokenBytes)
	for i := range ids {
		ids[i] = int32(binary.LittleEndian.Uint16(raw[TokenBytes*i:]))
	}

	return ids
}

// TestRunDocs runs the command with --input_tokens on files, and checks the token file and
// the errors (ErrOption): a vocabulary without a start token, two inputs, and max_bytes for
// a text.
//
// Revisions:
//   - 2026-12-31 22:24: initial creation
func TestRunDocs(t *testing.T) {
	t.Parallel()

	var (
		src, dst, docs = DocVocabs(t)
		dir            = t.TempDir()
		srcPath        = filepath.Join(dir, "src.bin")
		dstPath        = filepath.Join(dir, "dst.bin")
		plainPath      = filepath.Join(dir, "plain.bin")
		in             = filepath.Join(dir, "in.bin")
		out            = filepath.Join(dir, "out.bin")
	)

	plain := must.Get(tokenizer.Train(tokenizer.KindBytes, docs[0], 300)).Of(t)

	must.OK(t, src.Save(srcPath))
	must.OK(t, dst.Save(dstPath))
	must.OK(t, plain.Save(plainPath))
	must.OK(t, os.WriteFile(in, DocRaw(t, src, docs), 0o600))

	args := []string{
		"--vocab=" + dstPath, "--input_tokens=" + in, "--input_vocab=" + srcPath,
		"--out=" + out, "--max_bytes=2000",
	}
	must.OK(t, RunArgs(t.Context(), args))

	if got := ReadIDs(must.Get(os.ReadFile(out)).Of(t)); !slices.Equal(got,
		WantDocs(t, dst, docs, 2000)) {
		t.Error("the token file has other tokens")
	}

	for _, bad := range [][]string{
		{"--vocab=" + plainPath, "--input_tokens=" + in, "--out=" + out},
		{"--vocab=" + dstPath, "--input=x", "--input_tokens=" + in, "--out=" + out},
		{"--vocab=" + dstPath, "--input=x", "--max_bytes=10", "--out=" + out},
	} {
		if err := RunArgs(t.Context(), bad); !errors.Is(err, ErrOption) {
			t.Errorf("%v: %v, want ErrOption", bad, err)
		}
	}
}
