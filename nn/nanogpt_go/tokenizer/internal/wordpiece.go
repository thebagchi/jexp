package internal

import (
	"github.com/thebagchi/jexp/nn/nanogpt_go/simd/algo"
)

// Inside is the value of a WordPiece token that is only for the inside of a word. The other
// tokens have the value 0.
const (
	Inside = 1
)

// WordPiece is the encoder of KindWordPiece, as in BERT: it takes the longest token at the
// start of a word, then the longest token for the inside of a word, until the word is empty.
// There are 2 differences from BERT. The words come from the split pattern of GPT-2, with
// the space before the word, so that Decode gives the same text. A character that is not a
// token becomes its bytes; BERT changes the full word into [UNK].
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
func (w *WordPiece) Append(ids []int32, text string) ([]int32, error) {
	split := NewSplitter(w.kernels, RuleGPT2, w.classes)
	split.Reset(text)

	for at := 0; at < len(text); {
		end := split.Next(at)

		for trie := w.start; at < end; trie = w.inside {
			id, n := trie.Longest(text[at:end])
			if n > 0 {
				ids = append(ids, id)
			} else {
				char := FirstChar(text[at:end])
				ids = AppendBytes(ids, &w.bytes, char)
				n = len(char)
			}

			at += n
		}
	}

	return ids, nil
}
