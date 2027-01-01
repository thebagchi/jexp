package internal

// The text of each token when it is ready (TokenWriter): Generate calls Token for each new
// token, and the writer gets the bytes at once.

import (
	"fmt"
	"io"
	"unicode/utf8"

	"github.com/thebagchi/jexp/nn/nanogpt_go/tokenizer"
)

// TokenWriter writes the text of tokens to w when they are ready. A token can end inside a
// UTF-8 character (byte BPE): held keeps these bytes until the next token completes the
// character, so a terminal never shows half a character. All bytes together are the bytes
// of vocab.Decode of all tokens.
//
// Revisions:
//   - 2027-01-01 09:13: initial creation
type TokenWriter struct {
	w     io.Writer
	vocab *tokenizer.Vocab
	held  []byte
}

// NewTokenWriter gives a TokenWriter of the text of the tokens of vocab to w.
//
// Revisions:
//   - 2027-01-01 09:13: initial creation
func NewTokenWriter(w io.Writer, vocab *tokenizer.Vocab) *TokenWriter {
	return &TokenWriter{w: w, vocab: vocab, held: nil}
}

// Token writes the text of the token id (the function of gpt WithToken). An id that is not
// in the vocabulary has no text, as in Decode.
//
// Benchmark: BenchmarkTokenWriter.
//
// Revisions:
//   - 2027-01-01 09:13: initial creation
func (tw *TokenWriter) Token(id int32) error {
	tw.held, _ = tw.vocab.AppendToken(tw.held, int(id))

	return tw.Send(CompleteUTF8(tw.held))
}

// Tokens writes the text of the tokens ids with one write (the prompt).
//
// Benchmark: BenchmarkTokenWriter.
//
// Revisions:
//   - 2027-01-01 09:13: initial creation
func (tw *TokenWriter) Tokens(ids []int32) error {
	for _, id := range ids {
		tw.held, _ = tw.vocab.AppendToken(tw.held, int(id))
	}

	return tw.Send(CompleteUTF8(tw.held))
}

// Flush writes the bytes that wait for the end of a character (the end of a sample): they
// are not UTF-8.
//
// Revisions:
//   - 2027-01-01 09:13: initial creation
func (tw *TokenWriter) Flush() error {
	return tw.Send(len(tw.held))
}

// Send writes the first n bytes of held and keeps the others.
//
// Revisions:
//   - 2027-01-01 09:13: initial creation
func (tw *TokenWriter) Send(n int) error {
	if n == 0 {
		return nil
	}

	_, err := tw.w.Write(tw.held[:n])
	tw.held = append(tw.held[:0], tw.held[n:]...)

	if err != nil {
		return fmt.Errorf("write: %w", err)
	}

	return nil
}

// CompleteUTF8 gives the length of the longest start of b that does not end inside a UTF-8
// character: the last character is held only if its first bytes are UTF-8 and the next
// bytes can complete it. Bytes that are not UTF-8 are not held.
//
// No benchmark: at most utf8.UTFMax-1 bytes.
//
// Revisions:
//   - 2027-01-01 09:13: initial creation
func CompleteUTF8(b []byte) int {
	for i := len(b) - 1; i >= 0 && i > len(b)-utf8.UTFMax; i-- {
		if utf8.RuneStart(b[i]) {
			if utf8.FullRune(b[i:]) {
				return len(b)
			}

			return i
		}
	}

	return len(b)
}
