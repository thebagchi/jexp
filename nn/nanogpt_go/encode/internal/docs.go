package internal

// The documents of a token file (--input_tokens): a token file of another vocabulary, as
// train.bin of openwebtext (GPT-2), has its start or end token between the documents. The
// reader decodes each document with that vocabulary; the encoding puts the start token of
// the new vocabulary before each document.

import (
	"context"
	"fmt"
	"math"
	"slices"

	"github.com/thebagchi/jexp/nn/nanogpt_go/data"
	"github.com/thebagchi/jexp/nn/nanogpt_go/internal/safe"
	"github.com/thebagchi/jexp/nn/nanogpt_go/simd/algo"
	"github.com/thebagchi/jexp/nn/nanogpt_go/tokenizer"
)

// Span is a document of a token file: the positions of its first token and after its last.
//
// Revisions:
//   - 2026-12-31 22:23: initial creation
type Span struct {
	start, end int
}

// DocReader reads the documents of a token file in order: the tokens between two sep tokens.
// The goroutines decode them with vocab (DecodeDocs). pos is the next token; left is the
// number of text bytes that it can still give (the limit max_bytes), counted with lens, the
// bytes of each token; ids is the buffer of TextBytes.
//
// Revisions:
//   - 2026-12-31 22:23: initial creation
type DocReader struct {
	tokens *data.Tokens
	vocab  *tokenizer.Vocab
	lens   []int
	sep    uint16
	pos    int
	left   int64
	ids    []int32
}

// NewDocReader gives a reader of the documents of tokens: sep is the start token of vocab
// (DocumentStart), and maxBytes the limit of text (0: no limit). It gives ErrOption for a
// vocabulary without a start token, or one that is not a uint16.
//
// No benchmark: it runs one time.
//
// Revisions:
//   - 2026-12-31 22:23: initial creation
func NewDocReader(tokens *data.Tokens, vocab *tokenizer.Vocab, maxBytes int64) (
	*DocReader, error,
) {
	sep, ok := vocab.DocumentStart()
	if !ok || sep >= MaxTokens {
		return nil, fmt.Errorf("%w: the vocabulary of the token file has no start token "+
			"below %d", ErrOption, MaxTokens)
	}

	r := &DocReader{
		tokens: tokens,
		vocab:  vocab,
		lens:   nil,
		sep:    uint16(sep), //nolint:gosec // below MaxTokens
		pos:    0,
		left:   math.MaxInt64,
		ids:    nil,
	}

	if maxBytes > 0 {
		r.lens, r.left = vocab.TokenBytes(), maxBytes
	}

	return r, nil
}

// NextDoc gives the next document that is not empty, and false after the last one or after
// the limit of text.
//
// Benchmark: BenchmarkEncodeDocs.
//
// Revisions:
//   - 2026-12-31 22:23: initial creation
func (r *DocReader) NextDoc() (Span, bool, error) {
	for r.left > 0 && r.pos < r.tokens.Len() {
		end := r.tokens.IndexToken(r.sep, r.pos)
		if end < 0 {
			end = r.tokens.Len()
		}

		doc := Span{start: r.pos, end: end}
		r.pos = end + 1

		if doc.end == doc.start {
			continue
		}

		if r.lens != nil {
			n, err := r.TextBytes(doc)
			if err != nil {
				return doc, false, err
			}

			r.left -= n
		}

		return doc, true, nil
	}

	return Span{start: 0, end: 0}, false, nil
}

// TextBytes gives the number of text bytes of a document (lens); a token outside the
// vocabulary is ErrRange.
//
// Benchmark: BenchmarkEncodeDocs.
//
// Revisions:
//   - 2026-12-31 22:23: initial creation
func (r *DocReader) TextBytes(doc Span) (int64, error) {
	r.ids = slices.Grow(r.ids[:0], doc.end-doc.start)[:doc.end-doc.start]
	if err := r.tokens.Copy(r.ids, doc.start); err != nil {
		return 0, fmt.Errorf("read the tokens: %w", err)
	}

	var n int64

	for _, id := range r.ids {
		if int(id) >= len(r.lens) {
			return 0, fmt.Errorf("%w: token %d of the token file", ErrRange, id)
		}

		n += int64(r.lens[id])
	}

	return n, nil
}

// NextPart gives a part of whole documents with at least size bytes of tokens (size/2
// tokens), and false with the last part (or with an error in the part).
//
// Benchmark: BenchmarkEncodeDocs.
//
// Revisions:
//   - 2026-12-31 22:23: initial creation
func (r *DocReader) NextPart(size int) (Piece, bool) {
	var (
		p = Piece{text: "", docs: nil, cont: false, raw: nil, size: 0, tokens: 0, err: nil}
		n = 0
	)

	for n*TokenBytes < size {
		doc, ok, err := r.NextDoc()
		if err != nil {
			p.err = err

			return p, false
		}

		if !ok {
			return p, false
		}

		p.docs = append(p.docs, doc)
		n += doc.end - doc.start
	}

	return p, true
}

// DecodeDocs gives the text of the documents of a part, decoded with the vocabulary of the
// token file.
//
// Benchmark: BenchmarkEncodeDocs.
//
// Revisions:
//   - 2026-12-31 22:23: initial creation
func (r *DocReader) DecodeDocs(docs []Span) ([]string, error) {
	var (
		texts = make([]string, len(docs))
		ids   []int32
	)

	for i, doc := range docs {
		ids = slices.Grow(ids[:0], doc.end-doc.start)[:doc.end-doc.start]
		if err := r.tokens.Copy(ids, doc.start); err != nil {
			return nil, fmt.Errorf("read the tokens: %w", err)
		}

		texts[i] = r.vocab.Decode(ids)
	}

	return texts, nil
}

// SplitDocs gives the parts of the documents of j.docs, part i to goroutine i mod workers,
// as Split. slot gets a panic before the channels end.
//
// Benchmark: BenchmarkEncodeDocs.
//
// Revisions:
//   - 2026-12-31 22:23: initial creation
func (j Job) SplitDocs(ctx context.Context, ins []chan Piece, slot *safe.Slot) {
	defer func() {
		for _, in := range ins {
			close(in)
		}
	}()
	defer slot.Catch()

	for i := 0; ; i++ {
		p, more := j.docs.NextPart(j.opt.chunk)

		if len(p.docs) > 0 || p.err != nil {
			select {
			case ins[i%len(ins)] <- p:
			case <-ctx.Done():
				return
			}
		}

		if !more {
			return
		}
	}
}

// EncodeDocs decodes the documents of a part and gives their token ids as uint16 values:
// before each one the start token j.bos, then its tokens (EncodeOrdinary: the text of a
// special token stays text, as in the token file). It also gives the number of tokens and
// of text bytes.
//
// Benchmark: BenchmarkEncodeDocs.
//
// Revisions:
//   - 2026-12-31 22:23: initial creation
func (j Job) EncodeDocs(k *algo.Kernels, docs []Span) ([]byte, int, int, error) {
	texts, err := j.docs.DecodeDocs(docs)
	if err != nil {
		return nil, 0, 0, err
	}

	var (
		ids  = make([]int32, 0, docs[len(docs)-1].end-docs[0].start+len(docs))
		size = 0
	)

	for _, doc := range texts {
		size += len(doc)

		if ids, err = j.vocab.AppendOrdinary(append(ids, j.bos), doc); err != nil {
			return nil, 0, 0, fmt.Errorf("encode: %w", err)
		}
	}

	raw, err := NarrowIDs(k, ids)

	return raw, len(ids), size, err
}
