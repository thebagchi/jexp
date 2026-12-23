package internal

import (
	"slices"
	"unicode/utf8"

	"github.com/thebagchi/jexp/nn/nanogpt_go/simd/algo"
)

// Unigram is the encoder of KindUnigram, as the Unigram model of SentencePiece. Each token
// has a probability, and a word gets the split with the highest product of the
// probabilities. A word starts at each white space character.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
type Unigram struct {
	bytes   [ByteValues]int32
	trie    *Trie
	values  []float32
	unknown float32
	kernels *algo.Kernels
}

// NewUnigram makes the encoder of a vocabulary. The lowest value is the value of the bytes
// that the training text did not have (Finish); it is also the value of an unknown
// character.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func NewUnigram(v *Vocab) (*Unigram, error) {
	trie, err := NewTrie(Texts(v.tokens))
	if err != nil {
		return nil, err
	}

	u := &Unigram{
		bytes:   ByteTokens(v),
		trie:    trie,
		values:  v.values,
		unknown: 0,
		kernels: algo.AllKernels()[0],
	}

	if len(v.values) > 0 {
		u.unknown = slices.Min(v.values)
	}

	return u, nil
}

// Texts gives the tokens as strings. They are parts of one string, thus there is not one heap
// object for each token.
//
// Benchmark: BenchmarkNewVocab.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
//   - 2026-12-20 20:39: build the vocabulary faster
func Texts(tokens [][]byte) []string {
	var (
		all   = string(slices.Concat(tokens...))
		texts = make([]string, len(tokens))
	)

	for i, tok := range tokens {
		texts[i], all = all[:len(tok)], all[len(tok):]
	}

	return texts
}

// Append adds the token ids of a text to ids.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
//   - 2026-12-19 10:31: quantized matrices, Q1_0, SWAR decoders, var blocks
//   - 2026-12-20 21:44: split text with wide characters faster
//   - 2026-12-22 11:19: split the text into pieces faster
func (u *Unigram) Append(ids []int32, text string) ([]int32, error) {
	var (
		lattice = NewLattice(u.trie, u.values, u.unknown)
		split   = NewSplitter(u.kernels, RuleWords, nil)
	)
	split.Reset(text)

	// A loop over Pieces made the encoder 7 % slower on the Jetson Orin Nano, also with the
	// body in a method of its own; the cause is not known.
	for at := 0; at < len(text); {
		end := split.Next(at)

		for _, tok := range lattice.Split(text[at:end]) {
			if tok.id != NoToken {
				ids = append(ids, tok.id)
			} else {
				ids = AppendBytes(ids, &u.bytes, FirstChar(text[at+tok.start:end]))
			}
		}

		at = end
	}

	return ids, nil
}

// AppendBytes adds the tokens of the bytes of text to ids.
//
// Benchmark: BenchmarkEncodeKind.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
//   - 2026-12-19 21:41: a benchmark for each function, convention check
func AppendBytes(ids []int32, bytes *[ByteValues]int32, text string) []int32 {
	for i := range len(text) {
		ids = append(ids, bytes[text[i]])
	}

	return ids
}

// FirstChar gives the first character of a text, or its first byte if it is not UTF-8.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func FirstChar(text string) string {
	_, n := utf8.DecodeRuneInString(text)

	return text[:n]
}
