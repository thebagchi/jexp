package internal

// The documents of a text file (--doc_sep): a separator, for example an empty line, ends each
// document. The encoding puts the start token of the vocabulary before each document and
// leaves out the separators. A part of the text ends after a separator, so that a document
// stays in one part; only a document that is longer than a part continues in the next part,
// without a new start token.

import (
	"bytes"
	"errors"
	"fmt"
	"io"
	"strings"

	"github.com/thebagchi/jexp/nn/nanogpt_go/simd/algo"
)

// BytesPerID is the bytes of text for each token id of the start capacity of EncodeText:
// GPT-2 has about 4.4 bytes a token; smaller vocabularies have more tokens.
//
// Revisions:
//   - 2026-12-31 23:48: initial creation
const (
	BytesPerID = 2
)

// ReadPart reads up to size bytes after the carry from the last part. It gives io.EOF at the
// end of the input, with all the remaining text.
//
// No benchmark: one read; BenchmarkEncode measures the parts.
//
// Revisions:
//   - 2026-12-31 23:48: initial creation (from NextPart)
func ReadPart(r io.Reader, carry []byte, size int) ([]byte, error) {
	buf := make([]byte, len(carry)+size)
	copy(buf, carry)

	n, err := io.ReadFull(r, buf[len(carry):])
	buf = buf[:len(carry)+n]

	if errors.Is(err, io.EOF) || errors.Is(err, io.ErrUnexpectedEOF) {
		return buf, io.EOF
	}

	if err != nil {
		return nil, fmt.Errorf("read: %w", err)
	}

	return buf, nil
}

// NextDocPart reads a part as NextPart, but cuts it after the last separator sep (DocCut). It
// also gives true if the part ends a document: false if the next part continues it.
//
// Benchmark: BenchmarkEncodeText.
//
// Revisions:
//   - 2026-12-31 23:48: initial creation
func NextDocPart(r io.Reader, carry []byte, size int, sep string) (string, []byte, bool, error) {
	buf, err := ReadPart(r, carry, size)
	if err != nil {
		return string(buf), nil, true, err
	}

	cut, ends := DocCut(buf, sep)

	return string(buf[:cut]), bytes.Clone(buf[cut:]), ends, nil
}

// DocCut gives the end of a part in b: after the last separator sep (SepEnd), and true.
// Without a separator (a document longer than the part) it cuts as CutPoint, but at least
// len(sep)-1 bytes before the end, so that no separator is cut in two; then it gives false.
//
// Benchmark: BenchmarkEncodeText.
//
// Revisions:
//   - 2026-12-31 23:48: initial creation
func DocCut(b []byte, sep string) (int, bool) {
	if end := SepEnd(b, sep); end > 0 {
		return end, true
	}

	if n := len(b) - len(sep) + 1; n > 1 {
		return CutPoint(b[:n]), false
	}

	return CutPoint(b), false
}

// SepEnd gives the end of the last separator sep in b, found from the start as strings.Split
// finds them (in "x\n\n\n" the separator "\n\n" ends at 3, not at 4: the last \n starts the
// next document), or 0.
//
// Benchmark: BenchmarkEncodeText.
//
// Revisions:
//   - 2026-12-31 23:48: initial creation
func SepEnd(b []byte, sep string) int {
	end := 0

	for {
		i := bytes.Index(b[end:], []byte(sep))
		if i < 0 {
			return end
		}

		end += i + len(sep)
	}
}

// EncodeText gives the token ids of the documents of the text of a part as uint16 values, and
// their number: before each document the start token j.bos (not before the first one if
// p.cont: it continues the document of the last part), then its tokens (EncodeOrdinary: the
// text of a special token stays text). An empty document gives no tokens.
//
// Benchmark: BenchmarkEncodeText.
//
// Revisions:
//   - 2026-12-31 23:48: initial creation
func (j Job) EncodeText(k *algo.Kernels, p Piece) ([]byte, int, error) {
	var (
		ids = make([]int32, 0, len(p.text)/BytesPerID)
		err error
	)

	for i, doc := range strings.Split(p.text, j.opt.sep) {
		if doc == "" {
			continue
		}

		if i > 0 || !p.cont {
			ids = append(ids, j.bos)
		}

		if ids, err = j.vocab.AppendOrdinary(ids, doc); err != nil {
			return nil, 0, fmt.Errorf("encode: %w", err)
		}
	}

	raw, err := NarrowIDs(k, ids)

	return raw, len(ids), err
}
