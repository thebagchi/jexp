package internal

// The trainer of SuperBPE. Stage 1 is the trainer of KindBytes (train_bpe.go) up to the
// transition, a number of tokens. Stage 2 encodes the full text with these tokens, and then
// joins the most frequent pair again and again, also over the end of a word.
//
// Stage 2 cannot work on a list of different words as stage 1. It has one long list of tokens
// with links to the token before and the token after, and the positions of each pair.
//
// As in the program of the authors, a token of stage 2 has at most MaxWords words, and it has
// no colon with a space after it. Such a token would be bad for a prompt that ends with a
// colon.

import (
	"container/heap"
	"fmt"
	"slices"
	"strings"
)

// The limits of a token of stage 2.
const (
	MaxWords      = 4
	MaxSuperBytes = 1024
)

// ColonSpace is a text that no token of stage 2 has.
const (
	ColonSpace = ": "
)

// The default transition is SuperPart of SuperWhole of the vocabulary: 90%, as 180,000 of
// 200,000 in the paper.
const (
	SuperPart  = 9
	SuperWhole = 10
)

// NoLink is the link before the first token and after the last token of a part, and the token
// at a position that a join made empty.
const (
	NoLink = -1
)

// Spots are the positions of a pair: the position of its first token. A position stays in the
// list after a join changed the tokens there; count has only the true ones. changed is true
// if the pair is in the list of changed pairs.
type Spots struct {
	count          int
	at             []int
	valid, changed bool
}

// SuperTrainer is the state of stage 2.
type SuperTrainer struct {
	tokens     []string
	ids        map[string]int32
	first      int
	seq        []int32
	prev, next []int
	pairs      map[Pair]*Spots
	changed    []Pair
	queue      PairQueue
}

// DefaultTransition gives the number of tokens of stage 1 for a size of the vocabulary.
func DefaultTransition(size int) int {
	return max(ByteValues, size*SuperPart/SuperWhole)
}

// TrainSuper makes a vocabulary of at most size tokens from a text; transition is the number
// of tokens of stage 1.
//
// Benchmark: BenchmarkTrain.
func TrainSuper(text string, words []Word, o Options) (*Vocab, error) {
	if o.transition < ByteValues || o.transition > o.size {
		return nil, fmt.Errorf("%w: the transition must be %d to %d", ErrTrain,
			ByteValues, o.size)
	}

	part, err := TrainJoins(KindBytes, words, BaseTokens(nil, o.size), o.transition)
	if err != nil {
		return nil, err
	}

	// A vocabulary without tokens of stage 2 does stage 1.
	stage1, err := NewVocab(KindSuperBPE, part.tokens, make([]float32, part.Size()))
	if err != nil {
		return nil, err
	}

	t, err := NewSuperTrainer(stage1, text)
	if err != nil {
		return nil, err
	}

	for len(t.tokens) < o.size && t.queue.Len() > 0 {
		item, ok := heap.Pop(&t.queue).(PairItem)
		if ok && t.pairs[item.pair].count == item.count {
			t.JoinAll(item)
		}
	}

	return t.Vocab()
}

// NewSuperTrainer encodes the text with the tokens of stage 1 and counts the pairs.
//
// Benchmark: BenchmarkTrain.
func NewSuperTrainer(stage1 *Vocab, text string) (*SuperTrainer, error) {
	p, err := NewSuperBPE(stage1)
	if err != nil {
		return nil, err
	}

	e := p.NewEncoder(nil)
	if err := e.AddWords(text); err != nil {
		return nil, err
	}

	var (
		n = len(e.words.out)
		t = &SuperTrainer{
			tokens:  make([]string, stage1.Size()),
			ids:     make(map[string]int32, stage1.Size()),
			first:   stage1.Size(),
			seq:     e.words.out,
			prev:    make([]int, n),
			next:    make([]int, n),
			pairs:   map[Pair]*Spots{},
			changed: nil,
			queue:   nil,
		}
	)

	for id, tok := range stage1.tokens {
		t.tokens[id] = string(tok)
		t.ids[string(tok)] = int32(id)
	}

	t.Link(e.cuts)

	for i := range n {
		t.Count(i, 1)
	}

	t.Queue()

	return t, nil
}

// Vocab gives the vocabulary with the tokens up to now.
//
// Benchmark: BenchmarkTrain.
func (t *SuperTrainer) Vocab() (*Vocab, error) {
	var (
		tokens = make([][]byte, len(t.tokens))
		values = make([]float32, len(t.tokens))
	)

	for i, tok := range t.tokens {
		tokens[i] = []byte(tok)
		if i >= t.first {
			values[i] = Superword
		}
	}

	return NewVocab(KindSuperBPE, tokens, values)
}

// Link links each token to the tokens beside it, but not over a cut.
//
// Benchmark: BenchmarkTrain.
func (t *SuperTrainer) Link(cuts []int) {
	n := len(t.seq)

	for i := range n {
		t.prev[i], t.next[i] = i-1, i+1
	}

	for _, cut := range append([]int{0, n}, cuts...) {
		if cut < n {
			t.prev[cut] = NoLink
		}

		if cut > 0 {
			t.next[cut-1] = NoLink
		}
	}
}

// Count adds n to the count of the pair that starts at position i. If there is no pair, it
// does nothing.
func (t *SuperTrainer) Count(i, n int) {
	if i == NoLink || t.next[i] == NoLink {
		return
	}

	pair := Pair{a: t.seq[i], b: t.seq[t.next[i]], inside: false}

	s, ok := t.pairs[pair]
	if !ok {
		s = &Spots{count: 0, at: nil, valid: t.Valid(pair), changed: false}
		t.pairs[pair] = s
	}

	s.count += n

	if !s.valid {
		return
	}

	if !s.changed {
		s.changed = true
		t.changed = append(t.changed, pair)
	}

	if n > 0 {
		s.at = append(s.at, i)
	}
}

// Valid tells if a pair can become a token of stage 2. A pair that makes a token of stage 1 is
// over the end of a piece: stage 1 did not join it, thus stage 2 does not.
func (t *SuperTrainer) Valid(p Pair) bool {
	text := t.tokens[p.a] + t.tokens[p.b]
	if id, ok := t.ids[text]; ok && int(id) < t.first {
		return false
	}

	return len(text) <= MaxSuperBytes && !strings.Contains(text, ColonSpace) &&
		CountSpaced(text) <= MaxWords
}

// CountSpaced gives the number of words of a text: the parts between spaces.
//
// Benchmark: BenchmarkTrain.
func CountSpaced(text string) int {
	n := 0

	for part := range strings.SplitSeq(text, " ") {
		if part != "" {
			n++
		}
	}

	return n
}

// Queue puts the pairs with a new count in the queue.
//
// Benchmark: BenchmarkTrain.
func (t *SuperTrainer) Queue() {
	for _, pair := range t.changed {
		s := t.pairs[pair]
		s.changed = false

		if s.count >= MinCount {
			text := t.tokens[pair.a] + t.tokens[pair.b]
			heap.Push(&t.queue, PairItem{pair: pair, count: s.count, text: text})
		}
	}

	t.changed = t.changed[:0]
}

// JoinAll makes a token of a pair and joins the pair at all its positions, from the start of
// the text.
//
// Benchmark: BenchmarkTrain.
func (t *SuperTrainer) JoinAll(item PairItem) {
	id, ok := t.ids[item.text]
	if !ok {
		id = int32(len(t.tokens)) //nolint:gosec // at most IDMask
		t.ids[item.text] = id
		t.tokens = append(t.tokens, item.text)
	}

	var (
		spots = t.pairs[item.pair]
		at    = spots.at
	)

	spots.at = nil

	slices.Sort(at)

	for _, i := range slices.Compact(at) {
		n := t.next[i]
		if n != NoLink && t.seq[i] == item.pair.a && t.seq[n] == item.pair.b {
			t.Join(i, id)
		}
	}

	t.Queue()
}

// Join joins the token at position i and the next one. It corrects the counts of the pairs
// beside them.
func (t *SuperTrainer) Join(i int, id int32) {
	n := t.next[i]

	t.Count(t.prev[i], -1)
	t.Count(i, -1)
	t.Count(n, -1)

	t.seq[i], t.seq[n] = id, NoLink
	t.next[i] = t.next[n]

	if t.next[i] != NoLink {
		t.prev[t.next[i]] = i
	}

	t.next[n] = NoLink

	t.Count(t.prev[i], 1)
	t.Count(i, 1)
}
