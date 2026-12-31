package internal

// The training of a vocabulary from a text (Train). The first tokens are the 256 bytes, then
// the characters of the text that have more than one byte (not for a byte-level BPE), then the
// tokens that the trainer finds: train_bpe.go, train_unigram.go and train_sbpe.go.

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
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
var (
	ErrTrain = errors.New("cannot train the vocabulary")
)

// The limits of a token, as in SentencePiece: MaxChars characters, at least MinCount times in
// the text. CharCoverage is the part of the characters of the text that the vocabulary must
// have as tokens.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
const (
	MaxChars     = 16
	MinCount     = 2
	CharCoverage = 0.9995
)

// Word is a piece of the training text, and how often the text has it.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
type Word struct {
	text  string
	count int
}

// Options are the settings of TrainWith. transition 0 stands for DefaultTransition.
//
// Revisions:
//   - 2026-12-18 00:17: initial creation
//   - 2026-12-21 22:50: train the unigram tokenizer on several cores
//   - 2026-12-31 17:36: the special tokens of a family (WithSpecials)
type Options struct {
	kind             Kind
	size, transition int
	threads          int
	specials         Family
}

// NewOptions gives the options for a vocabulary of at most size tokens.
//
// Revisions:
//   - 2026-12-18 00:17: initial creation
//   - 2026-12-21 22:50: train the unigram tokenizer on several cores
//   - 2026-12-31 17:36: the special tokens of a family (WithSpecials)
func NewOptions(kind Kind, size int) Options {
	return Options{
		kind:       kind,
		size:       size,
		transition: 0,
		threads:    0,
		specials:   "",
	}
}

// WithTransition gives o with the number of tokens of stage 1 of KindSuperBPE: the tokens that
// are in one word. The other tokens can have more than one word. The value is 256 to the
// number of learned tokens; 0 stands for the default, 90% of the learned tokens. The other
// kinds do not use it.
//
// Revisions:
//   - 2026-12-18 00:17: initial creation
//   - 2026-12-31 17:36: 0 for the default
func (o Options) WithTransition(tokens int) Options {
	o.transition = tokens

	return o
}

// WithThreads gives o with n goroutines; less than 1 gives one for each CPU, as the default.
// Only the training of KindUnigram uses more than one. The vocabulary is the same for each
// number.
//
// Revisions:
//   - 2026-12-21 22:50: initial creation
func (o Options) WithThreads(n int) Options {
	o.threads = n

	return o
}

// WithSpecials gives o with the special tokens of family f as the last ids of the vocabulary,
// in the order of specials.txt; the trainer learns the other tokens of the size. The tokens
// of f must have no fixed id (as FamilyNanogptGo, FamilyNanochat, FamilyLlama3, FamilyQwen).
// The default "" gives no special token.
//
// Revisions:
//   - 2026-12-31 17:36: initial creation
func (o Options) WithSpecials(f Family) Options {
	o.specials = f

	return o
}

// Train makes a vocabulary of at most size tokens from a text. KindChars ignores the size.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
//   - 2026-12-18 00:17: Add SuperBPE and the GPT-4 and Qwen split rules
func Train(kind Kind, text string, size int) (*Vocab, error) {
	return TrainWith(text, NewOptions(kind, size))
}

// TrainWith makes a vocabulary from a text with the options: the learned tokens
// (TrainTokens), then the special tokens of the option specials (AddSpecials).
//
// Revisions:
//   - 2026-12-18 00:17: initial creation
//   - 2026-12-20 21:44: split text with wide characters faster
//   - 2026-12-21 22:50: train the unigram tokenizer on several cores
//   - 2026-12-31 17:36: the special tokens of a family (WithSpecials)
func TrainWith(text string, o Options) (*Vocab, error) {
	specials, err := TrainSpecials(o.specials)
	if err != nil {
		return nil, err
	}

	if o.kind != KindChars && (o.size < ByteValues+len(specials) || o.size > IDMask) {
		return nil, fmt.Errorf("%w: the size must be %d to %d", ErrTrain,
			ByteValues+len(specials), IDMask)
	}

	o.size -= len(specials)
	if o.transition == 0 {
		o.transition = DefaultTransition(o.size)
	}

	vocab, err := TrainTokens(text, o)
	if err != nil {
		return nil, err
	}

	return AddSpecials(vocab, specials)
}

// TrainSpecials gives the texts of the special tokens of family f for WithSpecials, or none
// for "". It gives ErrTrain for a family without tokens, or with a fixed id.
//
// No benchmark: Specials.
//
// Revisions:
//   - 2026-12-31 17:36: initial creation
func TrainSpecials(f Family) ([]string, error) {
	if f == "" {
		return nil, nil
	}

	var (
		list  = FamilySpecials(f)
		texts = make([]string, len(list))
	)

	if len(list) == 0 {
		return nil, fmt.Errorf("%w: no special tokens of the family %q", ErrTrain, f)
	}

	for i, s := range list {
		if _, fixed := s.ID(); fixed {
			return nil, fmt.Errorf("%w: the family %q has fixed ids", ErrTrain, f)
		}

		texts[i] = s.text
	}

	return texts, nil
}

// AddSpecials gives v with the special tokens texts as the last ids, with the value 0 if the
// kind has values. It gives ErrTrain if v has a token with the text of one of them. Without
// texts it gives v.
//
// Benchmark: BenchmarkTrain.
//
// Revisions:
//   - 2026-12-31 17:36: initial creation
func AddSpecials(v *Vocab, texts []string) (*Vocab, error) {
	if len(texts) == 0 {
		return v, nil
	}

	var (
		n      = len(v.tokens)
		tokens = slices.Grow(slices.Clone(v.tokens), len(texts))
		values = v.values
		ids    = make([]int32, len(texts))
	)

	for _, text := range Texts(v.tokens) {
		if slices.Contains(texts, text) {
			return nil, fmt.Errorf("%w: a learned token is %q", ErrTrain, text)
		}
	}

	if values != nil {
		values = append(slices.Clone(values), make([]float32, len(texts))...)
	}

	for i, text := range texts {
		tokens = append(tokens, []byte(text))
		ids[i] = int32(n + i) //nolint:gosec // at most IDMask tokens
	}

	return NewVocabSpecials(v.kind, tokens, values, ids)
}

// TrainTokens makes the learned tokens of TrainWith: a vocabulary of at most o.size tokens, or
// for KindChars the characters of the text.
//
// Revisions:
//   - 2026-12-31 17:36: initial creation (from TrainWith)
func TrainTokens(text string, o Options) (*Vocab, error) {
	kind, size := o.kind, o.size
	if kind == KindChars {
		return TrainChars(text)
	}

	var (
		split = NewSplitter(algo.AllKernels()[0], RuleOf(kind), LazyClasses())
		words = CountWords(split, text)
	)

	switch kind {
	case KindBytes, KindGPT4, KindQwen2, KindQwen35:
		return TrainJoins(kind, words, BaseTokens(nil, size), size)
	case KindSentenceBPE, KindWordPiece:
		return TrainJoins(kind, words, BaseTokens(words, size), size)
	case KindUnigram:
		return TrainUnigram(words, BaseTokens(words, size), o)
	case KindSuperBPE:
		return TrainSuper(text, words, o)
	case KindChars:
	}

	return nil, fmt.Errorf("%w: kind %d", ErrTrain, kind)
}

// TrainChars makes a vocabulary of the characters of a text, in the order of their codes, as
// prepare.py of shakespeare_char.
//
// Benchmark: BenchmarkTrain.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
//   - 2026-12-19 21:41: a benchmark for each function, convention check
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
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
//   - 2026-12-22 11:19: split the text into pieces faster
func CountWords(split *Splitter, text string) []Word {
	counts := map[string]int{}

	split.Reset(text)

	for at, end := range split.Pieces() {
		counts[text[at:end]]++
	}

	return SortedWords(counts)
}

// SortedWords gives the content of a map in the order of the count and then of the text.
//
// Benchmark: BenchmarkCountWords.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
//   - 2026-12-19 21:41: a benchmark for each function, convention check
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
//
// Benchmark: BenchmarkTrain.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
//   - 2026-12-19 10:31: quantized matrices, Q1_0, SWAR decoders, var blocks
//   - 2026-12-19 21:41: a benchmark for each function, convention check
func BaseTokens(words []Word, size int) []string {
	tokens := make([]string, 0, size)
	for c := range ByteValues {
		tokens = append(tokens, string([]byte{byte(c)}))
	}

	var (
		counts = map[string]int{}
		total  = 0
	)

	for _, w := range words {
		for _, r := range w.text {
			total += w.count

			if r >= utf8.RuneSelf && r != utf8.RuneError {
				counts[string(r)] += w.count
			}
		}
	}

	var (
		chars = SortedWords(counts)
		rest  = 0
	)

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
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
type Scripts struct {
	names []string
	seen  map[rune]int
}

// NewScripts gives the rules with no characters seen.
//
// Benchmark: BenchmarkTrain.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
//   - 2026-12-19 21:41: a benchmark for each function, convention check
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
//
// Benchmark: BenchmarkTrain.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
//   - 2026-12-19 21:41: a benchmark for each function, convention check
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
//
// Benchmark: BenchmarkTrain.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
//   - 2026-12-19 21:41: a benchmark for each function, convention check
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
