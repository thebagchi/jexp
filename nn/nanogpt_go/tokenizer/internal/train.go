package internal

// The training of a vocabulary from a text (Train). The first tokens are the 256 bytes, then
// the characters of the text that have more than one byte (not for KindBytes), then the
// tokens that the trainer finds: trainbpe.go and trainunigram.go.

import (
	"cmp"
	"errors"
	"fmt"
	"slices"
	"strings"
	"unicode"
	"unicode/utf8"

	"github.com/thebagchi/jexp/nn/nanogpt_go/simd/algo"
)

// ErrTrain is the error for a vocabulary that Train cannot make.
var (
	ErrTrain = errors.New("cannot train the vocabulary")
)

// The limits of a token, as in SentencePiece: MaxChars characters, at least MinCount times in
// the text. CharCoverage is the part of the characters of the text that the vocabulary must
// have as tokens.
const (
	MaxChars     = 16
	MinCount     = 2
	CharCoverage = 0.9995
)

// Word is a piece of the training text, and how often the text has it.
type Word struct {
	text  string
	count int
}

// Train makes a vocabulary of at most size tokens from a text. KindChars ignores the size.
func Train(kind Kind, text string, size int) (*Vocab, error) {
	if kind == KindChars {
		return TrainChars(text)
	}

	if size < ByteValues || size > IDMask {
		return nil, fmt.Errorf("%w: the size must be %d to %d", ErrTrain,
			ByteValues, IDMask)
	}

	words := CountWords(NewSplitter(algo.AllKernels()[0], RuleOf(kind)), text)

	switch kind {
	case KindBytes:
		return TrainJoins(kind, words, BaseTokens(nil, size), size)
	case KindSentenceBPE, KindWordPiece:
		return TrainJoins(kind, words, BaseTokens(words, size), size)
	case KindUnigram:
		return TrainUnigram(words, BaseTokens(words, size), size)
	case KindChars:
	}

	return nil, fmt.Errorf("%w: kind %d", ErrTrain, kind)
}

// TrainChars makes a vocabulary of the characters of a text, in the order of their codes, as
// prepare.py of shakespeare_char.
func TrainChars(text string) (*Vocab, error) {
	chars := strings.Split(text, "")
	slices.Sort(chars)

	chars = slices.Compact(chars)
	tokens := make([][]byte, len(chars))

	for i, c := range chars {
		tokens[i] = []byte(c)
	}

	return NewVocab(KindChars, tokens, nil)
}

// CountWords counts the pieces of a text, in the order of the count and then of the text.
func CountWords(split *Splitter, text string) []Word {
	counts := map[string]int{}

	split.Reset(text)

	for at := 0; at < len(text); {
		end := split.Next(at)
		counts[text[at:end]]++
		at = end
	}

	return SortedWords(counts)
}

// SortedWords gives the content of a map in the order of the count and then of the text.
func SortedWords(counts map[string]int) []Word {
	words := make([]Word, 0, len(counts))
	for w, n := range counts {
		words = append(words, Word{text: w, count: n})
	}

	slices.SortFunc(words, func(a, b Word) int {
		return cmp.Or(b.count-a.count, strings.Compare(a.text, b.text))
	})

	return words
}

// BaseTokens gives the first tokens of a vocabulary: the bytes, and the most frequent
// characters of the words that have more than one byte, up to CharCoverage. The characters
// use at most half of the places after the bytes.
func BaseTokens(words []Word, size int) []string {
	tokens := make([]string, 0, size)
	for c := range ByteValues {
		tokens = append(tokens, string([]byte{byte(c)}))
	}

	counts := map[string]int{}
	total := 0

	for _, w := range words {
		for _, r := range w.text {
			total += w.count

			if r >= utf8.RuneSelf && r != utf8.RuneError {
				counts[string(r)] += w.count
			}
		}
	}

	chars := SortedWords(counts)
	rest := 0

	for _, c := range chars {
		rest += c.count
	}

	places := (size - ByteValues) / 2 //nolint:mnd // half of the places

	for _, c := range chars[:min(len(chars), places)] {
		if float64(rest) <= (1-CharCoverage)*float64(total) {
			break
		}

		tokens = append(tokens, c.text)
		rest -= c.count
	}

	return tokens
}

// Scripts tells if a token is valid by the rules of SentencePiece: characters of one script
// only. It keeps the script of each character that it saw.
type Scripts struct {
	names []string
	seen  map[rune]int
}

// NewScripts gives the rules with no characters seen.
func NewScripts() *Scripts {
	names := make([]string, 0, len(unicode.Scripts))
	for name := range unicode.Scripts {
		names = append(names, name)
	}

	slices.Sort(names)

	return &Scripts{names: names, seen: map[rune]int{}}
}

// ScriptOf gives the number of the script of a character. The Japanese scripts are Han, as
// in SentencePiece.
func (s *Scripts) ScriptOf(r rune) int {
	if n, ok := s.seen[r]; ok {
		return n
	}

	name := "Common"

	for _, n := range s.names {
		if unicode.Is(unicode.Scripts[n], r) {
			name = n

			break
		}
	}

	if name == "Hiragana" || name == "Katakana" || r == 'ー' {
		name = "Han"
	}

	n, _ := slices.BinarySearch(s.names, name)
	s.seen[r] = n

	return n
}

// Valid tells if a token has at most MaxChars characters, of one script. A white space
// character at the start goes with all scripts.
func (s *Scripts) Valid(text string) bool {
	if !utf8.ValidString(text) || utf8.RuneCountInString(text) > MaxChars {
		return false
	}

	script := -1

	for i, r := range text {
		if i == 0 && r < utf8.RuneSelf && unicode.IsSpace(r) {
			continue
		}

		n := s.ScriptOf(r)
		if script >= 0 && n != script {
			return false
		}

		script = n
	}

	return true
}
