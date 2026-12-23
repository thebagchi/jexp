package internal

import (
	"github.com/thebagchi/jexp/nn/nanogpt_go/simd/algo"
)

// Inside is the value of a WordPiece token that is only for the inside of a word. The other
// tokens have the value 0.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
const (
	Inside = 1
)

// WordPiece is the encoder of KindWordPiece, as in BERT: it takes the longest token at the
// start of a word, then the longest token for the inside of a word, until the word is empty.
// There are 2 differences from BERT. The words come from the split pattern of GPT-2, with
// the space before the word, so that Decode gives the same text. A character that is not a
// token becomes its bytes; BERT changes the full word into [UNK].
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
//   - 2026-12-20 21:44: split text with wide characters faster
type WordPiece struct {
	bytes   [ByteValues]int32
	start   *Trie
	inside  *Trie
	kernels *algo.Kernels
	classes func() *RuneClasses
}

// NewWordPiece makes the encoder of a vocabulary. The tokens of one character are for all
// positions of a word.
//
// Benchmark: BenchmarkNewVocab.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
//   - 2026-12-19 21:41: a benchmark for each function, convention check
//   - 2026-12-20 21:44: split text with wide characters faster
func NewWordPiece(v *Vocab) (*WordPiece, error) {
	start, inside := Texts(v.tokens), Texts(v.tokens)

	for id, tok := range start {
		switch {
		case v.values[id] == Inside:
			start[id] = ""
		case FirstChar(tok) != tok:
			inside[id] = ""
		}
	}

	w := &WordPiece{
		bytes:   ByteTokens(v),
		start:   nil,
		inside:  nil,
		kernels: algo.AllKernels()[0],
		classes: LazyClasses(),
	}

	var err error
	if w.start, err = NewTrie(start); err != nil {
		return nil, err
	}

	if w.inside, err = NewTrie(inside); err != nil {
		return nil, err
	}

	return w, nil
}

// Append adds the token ids of a text to ids.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
//   - 2026-12-20 21:44: split text with wide characters faster
//   - 2026-12-22 11:19: split the text into pieces faster
func (w *WordPiece) Append(ids []int32, text string) ([]int32, error) {
	split := NewSplitter(w.kernels, RuleGPT2, w.classes)
	split.Reset(text)

	for at, end := range split.Pieces() {
		ids = w.AppendWord(ids, text[at:end])
	}

	return ids, nil
}

// AppendWord adds the token ids of one piece to ids. A loop body of this size in Append would
// be a call of a closure for each piece, with ids in memory.
//
// Benchmark: BenchmarkEncodeKind.
//
// Revisions:
//   - 2026-12-22 11:19: initial creation
func (w *WordPiece) AppendWord(ids []int32, word string) []int32 {
	for at, trie := 0, w.start; at < len(word); trie = w.inside {
		id, n := trie.Longest(word[at:])
		if n > 0 {
			ids = append(ids, id)
		} else {
			char := FirstChar(word[at:])
			ids = AppendBytes(ids, &w.bytes, char)
			n = len(char)
		}

		at += n
	}

	return ids
}
