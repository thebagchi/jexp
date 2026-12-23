package internal

// The trainer of the kinds that join pairs: KindBytes, KindSentenceBPE and KindWordPiece, and
// the two stages of KindSuperBPE. It starts with each word as a list of bytes or characters.
// Then it finds the pair of tokens that is most frequent, makes a token of it, and joins the
// pair in all words, until the vocabulary is full.
//
// If some pairs are equally frequent, it takes the shortest text, then the first text in the
// order of the bytes, as SentencePiece.
//
// All words are in one long list of tokens, with links to the token before and the token
// after. A word is there one time, with the number of times that the text has it.

import (
	"cmp"
	"fmt"
	"math"
	"math/bits"
	"slices"
	"unicode/utf8"
)

// Token is a token during the training: inside is true for a WordPiece token that is only for
// the inside of a word.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
type Token struct {
	text   string
	inside bool
}

// NoLink is the link before the first token and after the last token of a word. It is also the
// pair at a position where no pair starts.
//
// Revisions:
//   - 2026-12-18 00:17: initial creation
//   - 2026-12-21 22:15: train SuperBPE and the other pair tokenizers faster
const (
	NoLink = -1
)

// Spot is a position in the list: a token, the positions of the tokens beside it, and the
// number of the pair that starts here.
//
// Revisions:
//   - 2026-12-21 22:15: initial creation
type Spot struct {
	id, prev, next, pair int32
}

// PairState is a pair during the training. Its positions are size values of Joiner.places,
// from start. A position stays there after a join changed the tokens; count has only the true
// ones. queued is the count of its best item in the queue, or 0.
//
// Revisions:
//   - 2026-12-21 22:15: initial creation
type PairState struct {
	pair          Pair
	known, valid  bool
	fresh, size   int32
	start         int
	count, queued int
}

// Joiner is the state of the trainer. valid tells if a pair with a text can become a token.
// counts has the count of the word at each position; nil means 1 for each. added has the
// positions with a new pair, and changed the pairs that have such a position.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
//   - 2026-12-18 00:17: Add SuperBPE and the GPT-4 and Qwen split rules
//   - 2026-12-21 22:15: train SuperBPE and the other pair tokenizers faster
type Joiner struct {
	tokens         []Token
	ids            map[Token]int32
	valid          func(p Pair, text []byte) bool
	insides        bool
	spots          []Spot
	counts         []int
	numbers        PairNumbers
	pairs          []PairState
	places         []int32
	added, changed []int32
	queue          PairQueue
	text, other    []byte
}

// TrainJoins makes a vocabulary of at most size tokens from the words. base has the first
// tokens.
//
// Benchmark: BenchmarkTrain.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
//   - 2026-12-19 21:41: a benchmark for each function, convention check
//   - 2026-12-21 22:15: train SuperBPE and the other pair tokenizers faster
func TrainJoins(kind Kind, words []Word, base []string, size int) (*Vocab, error) {
	j := NewJoiner(base)
	j.insides = kind == KindWordPiece

	if !kind.IsBytes() {
		j.valid = j.CharRule(kind)
	}

	if err := j.AddWords(words); err != nil {
		return nil, err
	}

	j.Run(size)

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

// NewJoiner makes a trainer with its first tokens and no words. All pairs are valid.
//
// Benchmark: BenchmarkTrain.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
//   - 2026-12-18 00:17: Add SuperBPE and the GPT-4 and Qwen split rules
//   - 2026-12-19 21:41: a benchmark for each function, convention check
//   - 2026-12-21 22:15: train SuperBPE and the other pair tokenizers faster
func NewJoiner(base []string) *Joiner {
	j := &Joiner{
		tokens:  make([]Token, 0, len(base)),
		ids:     make(map[Token]int32, len(base)),
		valid:   AnyPair,
		insides: false,
		spots:   nil,
		counts:  nil,
		numbers: PairNumbers{entries: nil, used: 0, shift: 0},
		pairs:   nil,
		places:  nil,
		added:   nil,
		changed: nil,
		queue:   PairQueue{items: nil, compare: nil},
		text:    nil,
		other:   nil,
	}
	j.queue.compare = j.Compare

	for _, text := range base {
		j.TokenID(Token{text: text, inside: false})
	}

	return j
}

// AnyPair is the rule of a byte-level BPE: each pair can become a token.
//
// Revisions:
//   - 2026-12-21 22:15: initial creation
func AnyPair(Pair, []byte) bool {
	return true
}

// CharRule gives the rule of the kinds that start with characters: a byte that is not a full
// character never joins. A token of KindSentenceBPE has characters of one script only.
//
// Revisions:
//   - 2026-12-21 22:15: initial creation
func (j *Joiner) CharRule(kind Kind) func(p Pair, text []byte) bool {
	scripts := NewScripts()

	return func(p Pair, text []byte) bool {
		return utf8.ValidString(j.tokens[p.a].text) &&
			utf8.ValidString(j.tokens[p.b].text) &&
			(kind != KindSentenceBPE || scripts.Valid(string(text)))
	}
}

// AddWords puts the words in the list.
//
// Benchmark: BenchmarkTrain.
//
// Revisions:
//   - 2026-12-21 22:15: initial creation
func (j *Joiner) AddWords(words []Word) error {
	size := 0
	for _, w := range words {
		size += len(w.text)
	}

	var (
		ids  = make([]int32, 0, size)
		cuts = make([]int, 0, len(words))
	)

	j.counts = make([]int, 0, size)

	for _, w := range words {
		ids = j.FirstTokens(ids, w.text)
		for len(j.counts) < len(ids) {
			j.counts = append(j.counts, w.count)
		}

		cuts = append(cuts, len(ids))
	}

	return j.Link(ids, cuts)
}

// TokenID gives the id of a token; it adds the token if it is new.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func (j *Joiner) TokenID(tok Token) int32 {
	id, ok := j.ids[tok]
	if !ok {
		id = int32(len(j.tokens)) //nolint:gosec // at most IDMask
		j.ids[tok] = id
		j.tokens = append(j.tokens, tok)
	}

	return id
}

// FirstTokens adds the characters of a word to ids. A character that is not in the vocabulary
// (with KindBytes, each one that is not ASCII) becomes its bytes.
//
// Benchmark: BenchmarkTrain.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
//   - 2026-12-19 21:41: a benchmark for each function, convention check
//   - 2026-12-21 22:15: train SuperBPE and the other pair tokenizers faster
func (j *Joiner) FirstTokens(ids []int32, word string) []int32 {
	for word != "" {
		char := FirstChar(word)
		word = word[len(char):]

		if len(char) > 1 {
			if id, ok := j.ids[Token{text: char, inside: false}]; ok {
				ids = append(ids, id)

				continue
			}
		}

		for i := range len(char) {
			ids = append(ids, int32(char[i]))
		}
	}

	return ids
}

// Link makes the list of the tokens ids and counts their pairs. No pair is over a cut.
//
// Benchmark: BenchmarkTrain.
//
// Revisions:
//   - 2026-12-21 22:15: initial creation
func (j *Joiner) Link(ids []int32, cuts []int) error {
	if len(ids) > math.MaxInt32 {
		return fmt.Errorf("%w: the text has %d tokens", ErrTrain, len(ids))
	}

	// Most lists have less than half as many different pairs as tokens.
	j.numbers = NewPairNumbers(max(NumberBits, bits.Len(uint(len(ids)))-1))
	j.pairs = make([]PairState, 0, j.numbers.Limit())
	j.added = make([]int32, 0, len(ids))
	j.spots = make([]Spot, len(ids))

	for i, id := range ids {
		at := int32(i)
		j.spots[i] = Spot{id: id, prev: at - 1, next: at + 1, pair: NoLink}
	}

	for _, cut := range append([]int{0, len(ids)}, cuts...) {
		if cut < len(ids) {
			j.spots[cut].prev = NoLink
		}

		if cut > 0 {
			j.spots[cut-1].next = NoLink
		}
	}

	for i := range j.spots {
		j.Add(int32(i))
	}

	j.Store()

	return nil
}

// Run joins the best pair until there are size tokens, or no pair is left. The count of an
// item in the queue can be too high: joins of other pairs make it lower. Then the item goes
// back with the true count.
//
// Benchmark: BenchmarkTrain.
//
// Revisions:
//   - 2026-12-21 22:15: initial creation
func (j *Joiner) Run(size int) {
	for len(j.tokens) < size && len(j.queue.items) > 0 {
		var (
			item = j.queue.Pop()
			p    = &j.pairs[item.pair]
		)

		if item.Count() != p.queued {
			continue // the pair has a better item, or it is a token
		}

		p.queued = 0

		switch {
		case p.count == item.Count():
			j.JoinAll(item.pair)
		case p.count >= MinCount:
			p.queued = p.count
			j.queue.Push(item.WithCount(p.count))
		}
	}
}

// WordCount gives the number of times that the text has the word at position i.
//
// Revisions:
//   - 2026-12-21 22:15: initial creation
func (j *Joiner) WordCount(i int32) int {
	if j.counts == nil {
		return 1
	}

	return j.counts[i]
}

// Add counts the pair that starts at position i, if there is one.
//
// Revisions:
//   - 2026-12-21 22:15: initial creation
func (j *Joiner) Add(i int32) {
	if i == NoLink || j.spots[i].next == NoLink {
		return
	}

	var (
		s      = &j.spots[i]
		inside = j.insides && s.prev != NoLink
		pair   = Pair{a: s.id, b: j.spots[s.next].id, inside: inside}
		number = j.numbers.Number(pair.Key())
	)

	if int(number) == len(j.pairs) {
		if len(j.pairs) == cap(j.pairs) {
			j.pairs = slices.Grow(j.pairs, j.numbers.Limit()-len(j.pairs))
		}

		j.pairs = append(j.pairs, PairState{
			pair:   pair,
			fresh:  0,
			size:   0,
			start:  0,
			count:  0,
			queued: 0,
			known:  false,
			valid:  false,
		})
	}

	s.pair = number
	j.pairs[number].count += j.WordCount(i)
	j.added = append(j.added, i)
}

// Remove takes the pair that starts at position i out of the counts, if there is one.
//
// Revisions:
//   - 2026-12-21 22:15: initial creation
func (j *Joiner) Remove(i int32) {
	if i == NoLink || j.spots[i].pair == NoLink {
		return
	}

	j.pairs[j.spots[i].pair].count -= j.WordCount(i)
	j.spots[i].pair = NoLink
}

// Store puts the positions in added into the lists of their pairs, and the pairs in the queue.
//
// Benchmark: BenchmarkTrain.
//
// Revisions:
//   - 2026-12-21 22:15: initial creation
func (j *Joiner) Store() {
	for _, i := range j.added {
		if number := j.spots[i].pair; number != NoLink {
			p := &j.pairs[number]
			if p.fresh == 0 {
				j.changed = append(j.changed, number)
			}

			p.fresh++
		}
	}

	for _, number := range j.changed {
		j.Reserve(&j.pairs[number])
		j.Queue(number)
	}

	for _, i := range j.added {
		if number := j.spots[i].pair; number != NoLink {
			p := &j.pairs[number]
			j.places[p.start+int(p.size)] = i
			p.size++
		}
	}

	j.added, j.changed = j.added[:0], j.changed[:0]
}

// Reserve makes space in places for the new positions of a pair, after its other positions.
//
// Revisions:
//   - 2026-12-21 22:15: initial creation
func (j *Joiner) Reserve(p *PairState) {
	start := len(j.places)
	j.places = append(j.places, j.places[p.start:p.start+int(p.size)]...)
	j.places = slices.Grow(j.places, int(p.fresh))[:len(j.places)+int(p.fresh)]
	p.start, p.fresh = start, 0
}

// Queue puts a pair in the queue if it is valid, and if the queue does not have it with the
// same or a higher count.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
//   - 2026-12-18 00:17: Add SuperBPE and the GPT-4 and Qwen split rules
//   - 2026-12-19 21:41: a benchmark for each function, convention check
//   - 2026-12-21 22:15: train SuperBPE and the other pair tokenizers faster
func (j *Joiner) Queue(number int32) {
	p := &j.pairs[number]
	if p.count < MinCount || p.count <= p.queued {
		return
	}

	j.text = j.AppendText(j.text[:0], p.pair)

	if !p.known {
		p.known, p.valid = true, j.valid(p.pair, j.text)
	}

	if p.valid {
		p.queued = p.count
		j.queue.Push(NewQueueItem(number, p.count, j.text))
	}
}

// AppendText adds the text of the token that a pair makes to buf.
//
// Revisions:
//   - 2026-12-21 22:15: initial creation
func (j *Joiner) AppendText(buf []byte, p Pair) []byte {
	return append(append(buf, j.tokens[p.a].text...), j.tokens[p.b].text...)
}

// Compare gives the order of two pairs with the same count.
//
// Revisions:
//   - 2026-12-21 22:15: initial creation
func (j *Joiner) Compare(x, y int32) int {
	p, q := j.pairs[x].pair, j.pairs[y].pair
	j.text, j.other = j.AppendText(j.text[:0], p), j.AppendText(j.other[:0], q)

	return cmp.Or(CompareTexts(j.text, j.other), cmp.Compare(p.a, q.a), cmp.Compare(p.b, q.b),
		cmp.Compare(p.Key(), q.Key()))
}

// JoinAll makes a token of a pair and joins the pair at all its positions, from the start of
// the list.
//
// Benchmark: BenchmarkTrain.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
//   - 2026-12-19 21:41: a benchmark for each function, convention check
//   - 2026-12-21 22:15: train SuperBPE and the other pair tokenizers faster
func (j *Joiner) JoinAll(number int32) {
	var (
		p  = &j.pairs[number]
		id = j.TokenID(Token{
			text:   j.tokens[p.pair.a].text + j.tokens[p.pair.b].text,
			inside: p.pair.inside,
		})
		places = j.places[p.start : p.start+int(p.size)]
	)

	p.size = 0

	slices.Sort(places)

	for _, i := range places {
		if j.spots[i].pair == number {
			j.Join(i, id)
		}
	}

	j.Store()
}

// Join joins the token at position i and the next one. It corrects the counts of the pairs
// beside them.
//
// Revisions:
//   - 2026-12-21 22:15: initial creation
func (j *Joiner) Join(i, id int32) {
	var (
		s    = &j.spots[i]
		next = &j.spots[s.next]
	)

	j.Remove(s.prev)
	j.Remove(i)
	j.Remove(s.next)

	s.id, s.next = id, next.next
	if s.next != NoLink {
		j.spots[s.next].prev = i
	}

	j.Add(s.prev)
	j.Add(i)
}
