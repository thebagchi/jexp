package internal

// The trainer of SuperBPE. Stage 1 is the trainer of KindBytes (train_bpe.go) up to the
// transition, a number of tokens. Stage 2 encodes the full text with these tokens, and then
// joins the most frequent pair again and again, also over the end of a word.
//
// Stage 2 cannot work on a list of different words as stage 1. It has one word: the full text,
// cut at the start and the end of each number.
//
// As in the program of the authors, a token of stage 2 has at most MaxWords words, and it has
// no colon with a space after it. Such a token would be bad for a prompt that ends with a
// colon.

import (
	"bytes"
	"fmt"
	"strings"
)

// The limits of a token of stage 2.
//
// Revisions:
//   - 2026-12-18 00:17: initial creation
const (
	MaxWords      = 4
	MaxSuperBytes = 1024
)

// ColonSpace is a text that no token of stage 2 has.
//
// Revisions:
//   - 2026-12-18 00:17: initial creation
const (
	ColonSpace = ": "
)

// The default transition is SuperPart of SuperWhole of the vocabulary: 90%, as 180,000 of
// 200,000 in the paper.
//
// Revisions:
//   - 2026-12-18 00:17: initial creation
const (
	SuperPart  = 9
	SuperWhole = 10
)

// SuperRule tells if a pair can become a token of stage 2. ids has the tokens; those before
// first are from stage 1.
//
// Revisions:
//   - 2026-12-21 22:15: initial creation
type SuperRule struct {
	ids   map[Token]int32
	first int
}

// DefaultTransition gives the number of tokens of stage 1 for a size of the vocabulary.
//
// Revisions:
//   - 2026-12-18 00:17: initial creation
func DefaultTransition(size int) int {
	return max(ByteValues, size*SuperPart/SuperWhole)
}

// TrainSuper makes a vocabulary of at most size tokens from a text; transition is the number
// of tokens of stage 1.
//
// Benchmark: BenchmarkTrain.
//
// Revisions:
//   - 2026-12-18 00:17: initial creation
//   - 2026-12-19 21:41: a benchmark for each function, convention check
//   - 2026-12-21 22:15: train SuperBPE and the other pair tokenizers faster
func TrainSuper(text string, words []Word, o Options) (*Vocab, error) {
	if o.transition < ByteValues || o.transition > o.size {
		return nil, fmt.Errorf("%w: the transition must be %d to %d", ErrTrain,
			ByteValues, o.size)
	}

	part, err := TrainJoins(KindBytes, words, BaseTokens(nil, o.size), o.transition)
	if err != nil {
		return nil, err
	}

	j := NewJoiner(Texts(part.tokens))
	j.valid = SuperRule{ids: j.ids, first: part.Size()}.Valid

	if err := j.AddText(part, text); err != nil {
		return nil, err
	}

	j.Run(o.size)

	return j.SuperVocab(part.Size())
}

// AddText puts the tokens of a text in the list: the tokens of part, the vocabulary of stage 1.
//
// Benchmark: BenchmarkTrain.
//
// Revisions:
//   - 2026-12-21 22:15: initial creation
func (j *Joiner) AddText(part *Vocab, text string) error {
	words, err := NewBPE(part)
	if err != nil {
		return err
	}

	// Stage 1 of the encoder uses only the tables of the words.
	e := (&SuperBPE{words: words, super: words, near: NewPairTable(nil)}).NewEncoder(nil)
	if err := e.AddWords(text); err != nil {
		return err
	}

	return j.Link(e.words.out, e.cuts)
}

// SuperVocab gives the vocabulary; the tokens from first are those of stage 2.
//
// Benchmark: BenchmarkTrain.
//
// Revisions:
//   - 2026-12-21 22:15: initial creation
func (j *Joiner) SuperVocab(first int) (*Vocab, error) {
	var (
		tokens = make([][]byte, len(j.tokens))
		values = make([]float32, len(j.tokens))
	)

	for i, tok := range j.tokens {
		tokens[i] = []byte(tok.text)
		if i >= first {
			values[i] = Superword
		}
	}

	return NewVocab(KindSuperBPE, tokens, values)
}

// Valid tells if a text can become a token of stage 2. A pair that makes a token of stage 1 is
// over the end of a piece: stage 1 did not join it, thus stage 2 does not.
//
// Revisions:
//   - 2026-12-21 22:15: initial creation
func (r SuperRule) Valid(_ Pair, text []byte) bool {
	if id, ok := r.ids[Token{text: string(text), inside: false}]; ok && int(id) < r.first {
		return false
	}

	return len(text) <= MaxSuperBytes && !bytes.Contains(text, []byte(ColonSpace)) &&
		CountSpaced(string(text)) <= MaxWords
}

// CountSpaced gives the number of words of a text: the parts between spaces.
//
// Benchmark: BenchmarkTrain.
//
// Revisions:
//   - 2026-12-18 00:17: initial creation
//   - 2026-12-19 21:41: a benchmark for each function, convention check
func CountSpaced(text string) int {
	n := 0

	for part := range strings.SplitSeq(text, " ") {
		if part != "" {
			n++
		}
	}

	return n
}
