package internal

// The batches of whole documents (BOS best-fit), as the dataloader of nanochat: each document
// starts with a start token (BOS); each row of a batch starts with a document and is full of
// whole documents; when no document of the buffer fits, the shortest one is cut to fill the
// row. Every token of a row is trained on (no padding); the cut tokens are lost.

import (
	"bytes"
	"encoding/binary"
	"fmt"
	"math"
	"slices"
	"sort"
)

// PackBuffer is the number of documents from which the Packer chooses, as buffer_size of
// nanochat.
//
// Revisions:
//   - 2026-12-31 17:53: initial creation
const (
	PackBuffer = 1000
)

// Doc is a document of a token file: its first token (the start token) and its length.
//
// Revisions:
//   - 2026-12-31 17:53: initial creation
type Doc struct {
	start, n int
}

// Packer makes batches of whole documents from a token file. A document is a start token and
// the tokens up to the next start token, or the end of the file; after the end the Packer goes
// on at the start of the file. docs is the buffer, in the order of the length (and of the
// reading for the same length); size is Len of the file at NewPacker. used and cut count
// the tokens that the rows took and the tokens of cut documents that they did not take.
//
// Revisions:
//   - 2026-12-31 17:53: initial creation
type Packer struct {
	tokens    *Tokens
	bos       uint16
	next      int
	size      int
	docs      []Doc
	row       []int32
	used, cut int
}

// NewPacker gives a Packer that reads the documents from the first start token bos at or
// after token start. It gives ErrInput for a bos that is not a token id (0 to 65535), a start
// outside the file, or a file without bos.
//
// Example:
//
//	packer, err := tokens.NewPacker(50256, 0) // <|endoftext|> of GPT-2
//	if err != nil {
//		return err
//	}
//
// Benchmark: BenchmarkPack.
//
// Revisions:
//   - 2026-12-31 17:53: initial creation
func (t *Tokens) NewPacker(bos int32, start int) (*Packer, error) {
	if bos < 0 || bos > math.MaxUint16 || start < 0 || start >= t.Len() {
		return nil, fmt.Errorf("%w: start token %d from token %d of %d", ErrInput, bos,
			start, t.Len())
	}

	p := &Packer{
		tokens: t,
		bos:    uint16(bos),
		next:   start,
		size:   t.Len(),
		docs:   make([]Doc, 0, PackBuffer),
		row:    nil,
		used:   0,
		cut:    0,
	}

	first := t.IndexToken(p.bos, start)
	if first < 0 {
		first = t.IndexToken(p.bos, 0)
	}

	if first < 0 {
		return nil, fmt.Errorf("%w: no start token %d in %d tokens", ErrInput, bos,
			t.Len())
	}

	p.next = first

	return p, nil
}

// IndexToken gives the position of the first token id at or after position from, or -1.
//
// Benchmark: BenchmarkIndexToken.
//
// Revisions:
//   - 2026-12-31 17:53: initial creation
func (t *Tokens) IndexToken(id uint16, from int) int {
	var (
		pattern = binary.LittleEndian.AppendUint16(nil, id)
		raw     = t.raw[from*TokenBytes:]
		at      = 0
	)

	for {
		i := bytes.Index(raw[at:], pattern)
		if i < 0 {
			return -1
		}

		if at += i; at%TokenBytes == 0 {
			return from + at/TokenBytes
		}

		at++ // the two bytes are in two tokens
	}
}

// NextDoc gives the document at p.next and moves p.next to the next one: after the end of
// the file, the first one of the file (NewPacker found one).
//
// Benchmark: BenchmarkPack.
//
// Revisions:
//   - 2026-12-31 17:53: initial creation
func (p *Packer) NextDoc() Doc {
	var (
		t   = p.tokens
		end = t.IndexToken(p.bos, p.next+1)
		doc = Doc{start: p.next, n: 0}
	)

	if end < 0 {
		end = t.Len()
		p.next = t.IndexToken(p.bos, 0)
	} else {
		p.next = end
	}

	doc.n = end - doc.start

	return doc
}

// Fill reads documents until the buffer has PackBuffer documents.
//
// Benchmark: BenchmarkPack.
//
// Revisions:
//   - 2026-12-31 17:53: initial creation
func (p *Packer) Fill() {
	for len(p.docs) < PackBuffer {
		var (
			doc = p.NextDoc()
			at  = sort.Search(len(p.docs), func(i int) bool {
				return p.docs[i].n > doc.n
			})
		)

		p.docs = slices.Insert(p.docs, at, doc)
	}
}

// Take removes from the buffer the document for room tokens, as nanochat: the largest one
// that fits (the first one read of that length), else the shortest one, cut to room tokens.
// It gives the document and the number of its tokens that the row takes.
//
// Benchmark: BenchmarkPack.
//
// Revisions:
//   - 2026-12-31 17:53: initial creation
func (p *Packer) Take(room int) (Doc, int) {
	fits := sort.Search(len(p.docs), func(i int) bool {
		return p.docs[i].n > room
	})

	at := 0

	if fits > 0 {
		n := p.docs[fits-1].n
		at = sort.Search(fits, func(i int) bool {
			return p.docs[i].n >= n
		})
	}

	doc := p.docs[at]
	p.docs = slices.Delete(p.docs, at, at+1)

	return doc, min(doc.n, room)
}

// Batch fills x and y with len(x)/seqLen rows of whole documents: each row has seqLen+1
// tokens, x the first seqLen and y the last seqLen. It gives ErrInput for a seqLen less than
// 1, a y shorter than x, or a token file that changed (Close) after NewPacker.
//
// Example:
//
//	x, y := make([]int32, 12*1024), make([]int32, 12*1024)
//	if err := packer.Batch(x, y, 1024); err != nil {
//		return err
//	}
//
// Benchmark: BenchmarkPack.
//
// Revisions:
//   - 2026-12-31 17:53: initial creation
func (p *Packer) Batch(x, y []int32, seqLen int) error {
	if seqLen < 1 || len(y) < len(x) || p.tokens.Len() != p.size {
		return fmt.Errorf("%w: %d inputs, %d targets, rows of %d tokens, %d of %d tokens",
			ErrInput, len(x), len(y), seqLen, p.tokens.Len(), p.size)
	}

	if len(p.row) != seqLen+1 {
		p.row = make([]int32, seqLen+1)
	}

	for r := range len(x) / seqLen {
		p.FillRow()
		copy(x[r*seqLen:(r+1)*seqLen], p.row[:seqLen])
		copy(y[r*seqLen:(r+1)*seqLen], p.row[1:])
	}

	return nil
}

// FillRow fills p.row with documents from the buffer.
//
// Benchmark: BenchmarkPack.
//
// Revisions:
//   - 2026-12-31 17:53: initial creation
func (p *Packer) FillRow() {
	for pos := 0; pos < len(p.row); {
		p.Fill()

		var (
			doc, n = p.Take(len(p.row) - pos)
			src    = p.tokens.raw[doc.start*TokenBytes : (doc.start+n)*TokenBytes]
		)

		for i := range n {
			p.row[pos+i] = int32(binary.LittleEndian.Uint16(src[i*TokenBytes:]))
		}

		pos += n
		p.used += n
		p.cut += doc.n - n
	}
}

// Lost gives the part of the tokens of the documents that the rows did not take (the ends of
// the cut documents): about 35% for documents of the web and rows of 2048 tokens (nanochat).
//
// No benchmark: one division.
//
// Revisions:
//   - 2026-12-31 17:53: initial creation
func (p *Packer) Lost() float64 {
	if p.used+p.cut == 0 {
		return 0
	}

	return float64(p.cut) / float64(p.used+p.cut)
}
