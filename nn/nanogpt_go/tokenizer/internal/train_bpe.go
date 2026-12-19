package internal

// The trainer of the kinds that join pairs: KindBytes, KindSentenceBPE and KindWordPiece. It
// starts with each word as a list of bytes or characters. Then it finds the pair of tokens
// that is most frequent, makes a token of it, and joins the pair in all words, until the
// vocabulary is full.
//
// If some pairs are equally frequent, it takes the shortest text, then the first text in the
// order of the bytes, as SentencePiece.

import (
	"cmp"
	"container/heap"
	"slices"
	"strings"
	"unicode/utf8"
)

// Token is a token during the training: inside is true for a WordPiece token that is only for
// the inside of a word.
type Token struct {
	text   string
	inside bool
}

// Pair is a pair of tokens that are next to each other. For WordPiece, inside tells if the
// pair is not at the start of a word.
type Pair struct {
	a, b   int32
	inside bool
}

// PairCount tells how often the text has a pair, and the words that have it (or had it).
// changed is true if the pair is in the list of changed pairs.
type PairCount struct {
	count          int
	words          []int
	valid, changed bool
}

// PairItem is a pair in the queue, with its count when it came in. It is out of date if the
// pair has a different count now.
type PairItem struct {
	pair  Pair
	count int
	text  string
}

// PairQueue gives the best pair first (container/heap).
type PairQueue []PairItem

// Joiner is the state of the trainer.
type Joiner struct {
	kind    Kind
	scripts *Scripts
	tokens  []Token
	ids     map[Token]int32
	words   [][]int32
	counts  []int
	pairs   map[Pair]*PairCount
	changed []Pair
	queue   PairQueue
}

// Len gives the number of pairs in the queue.
func (q *PairQueue) Len() int {
	return len(*q)
}

// Less tells if pair i is better than pair j.
func (q *PairQueue) Less(i, j int) bool {
	a, b := (*q)[i], (*q)[j]

	return cmp.Or(
		b.count-a.count,
		utf8.RuneCountInString(a.text)-utf8.RuneCountInString(b.text),
		strings.Compare(a.text, b.text),
		cmp.Compare(a.pair.a, b.pair.a),
		cmp.Compare(a.pair.b, b.pair.b),
	) < 0
}

// Swap exchanges the pairs i and j.
func (q *PairQueue) Swap(i, j int) {
	(*q)[i], (*q)[j] = (*q)[j], (*q)[i]
}

// Push adds a pair at the end.
func (q *PairQueue) Push(x any) {
	if item, ok := x.(PairItem); ok {
		*q = append(*q, item)
	}
}

// Pop removes the pair at the end.
func (q *PairQueue) Pop() any {
	var (
		last = len(*q) - 1
		item = (*q)[last]
	)

	*q = (*q)[:last]

	return item
}

// TrainJoins makes a vocabulary of at most size tokens from the words. base has the first
// tokens.
//
// Benchmark: BenchmarkTrain.
func TrainJoins(kind Kind, words []Word, base []string, size int) (*Vocab, error) {
	j := NewJoiner(kind, words, base)

	for len(j.tokens) < size && j.queue.Len() > 0 {
		item, ok := heap.Pop(&j.queue).(PairItem)
		if !ok || j.pairs[item.pair].count != item.count {
			continue
		}

		j.JoinAll(item)
	}

	tokens := make([][]byte, len(j.tokens))

	var values []float32
	if kind.HasValues() {
		values = make([]float32, len(j.tokens))
	}

	for i, tok := range j.tokens {
		tokens[i] = []byte(tok.text)
		if tok.inside {
			values[i] = Inside
		}
	}

	return NewVocab(kind, tokens, values)
}

// NewJoiner counts the pairs of the words.
//
// Benchmark: BenchmarkTrain.
func NewJoiner(kind Kind, words []Word, base []string) *Joiner {
	j := &Joiner{
		kind:    kind,
		scripts: NewScripts(),
		tokens:  nil,
		ids:     map[Token]int32{},
		words:   make([][]int32, len(words)),
		counts:  make([]int, len(words)),
		pairs:   map[Pair]*PairCount{},
		changed: nil,
		queue:   nil,
	}

	for _, text := range base {
		j.TokenID(Token{text: text, inside: false})
	}

	for w, word := range words {
		j.words[w], j.counts[w] = j.FirstTokens(word.text), word.count
		for i := range len(j.words[w]) - 1 {
			j.Count(w, i, word.count)
		}
	}

	j.Queue()

	return j
}

// TokenID gives the id of a token; it adds the token if it is new.
func (j *Joiner) TokenID(tok Token) int32 {
	id, ok := j.ids[tok]
	if !ok {
		id = int32(len(j.tokens)) //nolint:gosec // at most IDMask
		j.ids[tok] = id
		j.tokens = append(j.tokens, tok)
	}

	return id
}

// FirstTokens gives the characters of a word as tokens. A character that is not in the
// vocabulary (with KindBytes, each one that is not ASCII) becomes its bytes.
//
// Benchmark: BenchmarkTrain.
func (j *Joiner) FirstTokens(word string) []int32 {
	ids := make([]int32, 0, len(word))

	for word != "" {
		char := FirstChar(word)
		word = word[len(char):]

		if id, ok := j.ids[Token{text: char, inside: false}]; ok {
			ids = append(ids, id)

			continue
		}

		for i := range len(char) {
			ids = append(ids, int32(char[i]))
		}
	}

	return ids
}

// Count adds n to the count of the pair at position i of word w.
func (j *Joiner) Count(w, i, n int) {
	var (
		word = j.words[w]
		pair = Pair{a: word[i], b: word[i+1], inside: j.kind == KindWordPiece && i > 0}
	)

	c, ok := j.pairs[pair]
	if !ok {
		c = &PairCount{count: 0, words: nil, valid: j.Valid(pair), changed: false}
		j.pairs[pair] = c
	}

	c.count += n

	if !c.changed {
		c.changed = true
		j.changed = append(j.changed, pair)
	}

	if n > 0 && (len(c.words) == 0 || c.words[len(c.words)-1] != w) {
		c.words = append(c.words, w)
	}
}

// Text gives the text of the token that a pair makes.
func (j *Joiner) Text(p Pair) string {
	return j.tokens[p.a].text + j.tokens[p.b].text
}

// Valid tells if a pair can become a token of the kind. With the kinds that start with
// characters, a byte that is not a full character never joins.
//
// Benchmark: BenchmarkTrain.
func (j *Joiner) Valid(p Pair) bool {
	if j.kind.IsBytes() {
		return true
	}

	for _, id := range []int32{p.a, p.b} {
		if !utf8.ValidString(j.tokens[id].text) {
			return false
		}
	}

	return j.kind != KindSentenceBPE || j.scripts.Valid(j.Text(p))
}

// Queue puts the pairs with a new count in the queue.
//
// Benchmark: BenchmarkTrain.
func (j *Joiner) Queue() {
	for _, pair := range j.changed {
		c := j.pairs[pair]
		c.changed = false

		if c.valid && c.count >= MinCount {
			item := PairItem{pair: pair, count: c.count, text: j.Text(pair)}
			heap.Push(&j.queue, item)
		}
	}

	j.changed = j.changed[:0]
}

// JoinAll makes a token of a pair and joins the pair in all words.
//
// Benchmark: BenchmarkTrain.
func (j *Joiner) JoinAll(item PairItem) {
	id := j.TokenID(Token{text: item.text, inside: item.pair.inside})

	for _, w := range j.pairs[item.pair].words {
		j.JoinWord(w, item.pair, id)
	}

	j.Queue()
}

// JoinWord joins a pair in word w. It corrects the counts of the pairs beside it.
//
// Benchmark: BenchmarkTrain.
func (j *Joiner) JoinWord(w int, pair Pair, id int32) {
	n := j.counts[w]

	for i := 0; i+1 < len(j.words[w]); i++ {
		word := j.words[w]
		if word[i] != pair.a || word[i+1] != pair.b ||
			(j.kind == KindWordPiece && pair.inside != (i > 0)) {
			continue
		}

		var (
			next = i + 1
			last = next+1 == len(word)
		)

		j.Count(w, i, -n)

		if i > 0 {
			j.Count(w, i-1, -n)
		}

		if !last {
			j.Count(w, i+1, -n)
		}

		word[i] = id
		j.words[w] = slices.Delete(word, next, next+1)

		if i > 0 {
			j.Count(w, i-1, n)
		}

		if !last {
			j.Count(w, i, n)
		}
	}
}
