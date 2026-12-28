package internal

// The trainer of KindUnigram, after the Unigram trainer of SentencePiece:
//
//  1. The first tokens are all texts in the words that are valid and occur MinCount times.
//  2. EM steps: find how often each split of the words uses each token (forward-backward), and
//     make the probabilities from these counts.
//  3. Remove the tokens that the text needs least, at most 25% of them, and do step 2 again,
//     until there are 10% more tokens than the size.
//  4. Keep the most probable tokens, the bytes and the characters.
//
// Unlike SentencePiece, steps 2 and 3 never remove a token of one character. Thus each longer
// token has a different split, and step 3 can always remove it.

import (
	"cmp"
	"math"
	"slices"
	"strings"
	"sync"

	"github.com/thebagchi/jexp/nn/nanogpt_go/internal/safe"
)

// The settings of the trainer, as in SentencePiece.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
const (
	EMSteps      = 2
	ShrinkFactor = 0.75
	SizeMargin   = 1.1
	MinExpected  = 0.5
	UnknownCost  = 10
)

// Piece is a token with its value: the logarithm of its probability. rank is its position in
// the order of the texts of all first pieces.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
//   - 2026-12-21 22:50: train the unigram tokenizer on several cores
type Piece struct {
	text  string
	value float64
	rank  int32
}

// UnigramTrainer is the state of the trainer. unknown is the value of a character that is not
// a piece. There is one worker for each goroutine.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
//   - 2026-12-21 22:50: train the unigram tokenizer on several cores
type UnigramTrainer struct {
	words   []Word
	pieces  []Piece
	first   int
	trie    *Trie
	unknown float64
	workers []UnigramWorker
}

// UnigramWorker has the buffers of a goroutine.
//
// Revisions:
//   - 2026-12-21 22:50: initial creation
type UnigramWorker struct {
	lattice           *Lattice
	edges             []Edge
	forward, backward []float64
}

// TrainUnigram makes a vocabulary of at most size tokens from the words. base has the first
// tokens. The options give the size and the number of goroutines.
//
// Benchmark: BenchmarkTrain, BenchmarkTrainThreads.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
//   - 2026-12-19 10:31: quantized matrices, Q1_0, SWAR decoders, var blocks
//   - 2026-12-19 21:41: a benchmark for each function, convention check
//   - 2026-12-21 22:50: train the unigram tokenizer on several cores
func TrainUnigram(words []Word, base []string, o Options) (*Vocab, error) {
	var (
		threads = ThreadCount(o.threads)
		size    = o.size
		pieces  = SeedPieces(words, base, threads)
		t       = &UnigramTrainer{
			words:   words,
			pieces:  pieces,
			first:   len(pieces),
			trie:    nil,
			unknown: 0,
			workers: make([]UnigramWorker, threads),
		}
		want = int(float64(size) * SizeMargin)
	)

	for {
		for range EMSteps {
			if err := t.Build(); err != nil {
				return nil, err
			}

			t.Maximize(t.Expect())
		}

		if len(t.pieces) <= want {
			break
		}

		if err := t.Build(); err != nil {
			return nil, err
		}

		t.Prune(max(want, int(ShrinkFactor*float64(len(t.pieces)))))
	}

	return t.Finish(base, size)
}

// IsChar tells if a text is one character.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func IsChar(text string) bool {
	return len(FirstChar(text)) == len(text)
}

// SeedPieces gives the characters of the words that are in base, and the valid texts of
// these characters. The first value is the count times the length. Each goroutine counts the
// texts with other first characters.
//
// Benchmark: BenchmarkTrain, BenchmarkTrainThreads.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
//   - 2026-12-19 10:31: quantized matrices, Q1_0, SWAR decoders, var blocks
//   - 2026-12-19 21:41: a benchmark for each function, convention check
//   - 2026-12-20 22:14: count the texts of the unigram trainer faster
//   - 2026-12-21 22:50: train the unigram tokenizer on several cores
//   - 2026-12-28 11:00: a panic of a goroutine goes to the caller
func SeedPieces(words []Word, base []string, threads int) []Piece {
	var (
		parts = make([][]Piece, threads)
		wg    sync.WaitGroup
		slot  safe.Slot
	)

	for i := range parts {
		wg.Go(func() {
			defer slot.Catch()

			counts := NewTextCounts(base, i, threads)
			for _, w := range words {
				counts.Add(w)
			}

			parts[i] = counts.Pieces()
		})
	}

	wg.Wait()
	slot.Raise()

	pieces := slices.Concat(parts...)
	RankPieces(pieces)
	SortPieces(pieces)

	sum := 0.0

	for _, p := range pieces {
		sum += p.value
	}

	for i := range pieces {
		pieces[i].value = math.Log(pieces[i].value) - math.Log(sum)
	}

	return pieces
}

// RankPieces sets the ranks of the pieces: it puts them in the order of the texts.
//
// Benchmark: BenchmarkTrain.
//
// Revisions:
//   - 2026-12-21 22:50: initial creation
func RankPieces(pieces []Piece) {
	slices.SortFunc(pieces, func(a, b Piece) int {
		return strings.Compare(a.text, b.text)
	})

	for i := range pieces {
		pieces[i].rank = int32(i)
	}
}

// SortPieces puts the pieces in the order of the value, highest first, and then of the text.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
//   - 2026-12-21 22:50: train the unigram tokenizer on several cores
func SortPieces(pieces []Piece) {
	slices.SortFunc(pieces, func(a, b Piece) int {
		return cmp.Or(cmp.Compare(b.value, a.value), cmp.Compare(a.rank, b.rank))
	})
}

// Lowest gives the lowest value of the pieces.
//
// Benchmark: BenchmarkTrain.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
//   - 2026-12-19 21:41: a benchmark for each function, convention check
func Lowest(pieces []Piece) float64 {
	low := 0.0
	for _, p := range pieces {
		low = min(low, p.value)
	}

	return low
}

// Order gives the ids of the pieces in the order of their texts.
//
// Benchmark: BenchmarkTrain.
//
// Revisions:
//   - 2026-12-21 22:50: initial creation
func (t *UnigramTrainer) Order() []int32 {
	places := make([]int32, t.first)
	for id, p := range t.pieces {
		places[p.rank] = int32(id) + 1
	}

	ids := make([]int32, 0, len(t.pieces))

	for _, place := range places {
		if place > 0 {
			ids = append(ids, place-1)
		}
	}

	return ids
}

// Build makes the trie of the pieces, and the lattice of each goroutine.
//
// Benchmark: BenchmarkTrain.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
//   - 2026-12-19 10:31: quantized matrices, Q1_0, SWAR decoders, var blocks
//   - 2026-12-19 21:41: a benchmark for each function, convention check
//   - 2026-12-21 22:50: train the unigram tokenizer on several cores
func (t *UnigramTrainer) Build() error {
	var (
		texts  = make([]string, len(t.pieces))
		values = make([]float32, len(t.pieces))
	)

	for i, p := range t.pieces {
		texts[i], values[i] = p.text, float32(p.value)
	}

	var err error
	if t.trie, err = NewSortedTrie(texts, t.Order()); err != nil {
		return err
	}

	unknown := float32(Lowest(t.pieces) - UnknownCost)
	t.unknown = float64(unknown)

	for i := range t.workers {
		t.workers[i].lattice = NewLattice(t.trie, values, unknown)
	}

	return nil
}

// Edge is a token of a lattice, from byte start to byte end of a word. The id is NoToken for
// a character that is not a piece.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
type Edge struct {
	start, end int
	id         int32
	value      float64
}

// Edges adds all tokens of a word to edges, in the order of their starts.
//
// Benchmark: BenchmarkTrain.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
//   - 2026-12-19 10:31: quantized matrices, Q1_0, SWAR decoders, var blocks
//   - 2026-12-19 21:41: a benchmark for each function, convention check
//   - 2026-12-20 21:21: double-array trie for unigram and WordPiece
//   - 2026-12-21 22:50: train the unigram tokenizer on several cores
func (t *UnigramTrainer) Edges(edges []Edge, word string) []Edge {
	for at := 0; at < len(word); {
		var (
			next  = at + len(FirstChar(word[at:]))
			known = false
		)

		for i, node := at, t.trie.Root(); i < len(word); i++ {
			child, ok := t.trie.Step(node, word[i])
			if !ok {
				break
			}

			node = child
			if id := node.Token(); id != NoToken {
				end, value := i+1, t.pieces[id].value
				edge := Edge{start: at, end: end, id: id, value: value}
				edges = append(edges, edge)
				known = known || end == next
			}
		}

		if !known {
			edges = append(edges, Edge{
				start: at,
				end:   next,
				id:    NoToken,
				value: t.unknown,
			})
		}

		at = next
	}

	return edges
}

// LogAdd gives log(e^a + e^b).
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func LogAdd(a, b float64) float64 {
	if a < b {
		a, b = b, a
	}

	if math.IsInf(b, -1) {
		return a
	}

	return a + math.Log1p(math.Exp(b-a))
}

// Expect gives how often the splits of all words use each piece, weighted with the
// probability of each split (the forward-backward algorithm).
//
// Benchmark: BenchmarkTrain, BenchmarkTrainThreads.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
//   - 2026-12-19 21:41: a benchmark for each function, convention check
//   - 2026-12-21 22:50: train the unigram tokenizer on several cores
func (t *UnigramTrainer) Expect() []float64 {
	var (
		expected = make([]float64, len(t.pieces))
		order    = NewInOrder(func(shares []Share) {
			for _, s := range shares {
				n := float64(t.words[s.word].count)
				// Not in Shares: arm64 rounds the product and the sum in one step.
				expected[s.id] += n * s.part
			}
		})
	)

	RunBlocks(len(t.workers), len(t.words), func(worker, start, end int) {
		shares := order.Buffer()
		for i := start; i < end; i++ {
			shares = t.Shares(&t.workers[worker], shares, i)
		}

		order.Put(start/BlockItems, shares)
	})

	return expected
}

// Shares adds the share of each piece in the splits of word i to shares.
//
// Benchmark: BenchmarkTrain, BenchmarkTrainThreads.
//
// Revisions:
//   - 2026-12-21 22:50: initial creation
func (t *UnigramTrainer) Shares(w *UnigramWorker, shares []Share, i int) []Share {
	var (
		word              = t.words[i].text
		number            = int32(i) //nolint:gosec // the text has less words
		forward, backward = w.forward[:0], w.backward[:0]
	)

	w.edges = t.Edges(w.edges[:0], word)

	for range len(word) + 1 {
		forward = append(forward, math.Inf(-1))
		backward = append(backward, math.Inf(-1))
	}

	forward[0], backward[len(word)] = 0, 0

	for _, e := range w.edges {
		forward[e.end] = LogAdd(forward[e.end], forward[e.start]+e.value)
	}

	for _, e := range slices.Backward(w.edges) {
		backward[e.start] = LogAdd(backward[e.start], backward[e.end]+e.value)
	}

	for _, e := range w.edges {
		if e.id != NoToken {
			p := forward[e.start] + e.value + backward[e.end] - backward[0]
			shares = append(shares, Share{id: e.id, word: number, part: math.Exp(p)})
		}
	}

	w.forward, w.backward = forward, backward

	return shares
}

// The constants of Digamma: the series is good for x from DigammaMin.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
const (
	DigammaMin = 7
	DigammaMid = 0.5
	DigammaC2  = 1.0 / 24
	DigammaC4  = 7.0 / 960
	DigammaC6  = 31.0 / 8064
	DigammaC8  = 127.0 / 30720
)

// Digamma gives the derivative of log(gamma(x)) for x > 0.
//
// Benchmark: BenchmarkTrain.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
//   - 2026-12-19 21:41: a benchmark for each function, convention check
func Digamma(x float64) float64 {
	result := 0.0
	for ; x < DigammaMin; x++ {
		result -= 1 / x
	}

	x -= DigammaMid
	x2 := 1 / (x * x)

	return result + math.Log(x) +
		x2*(DigammaC2-x2*(DigammaC4-x2*(DigammaC6-x2*DigammaC8)))
}

// Maximize makes the values of the pieces from the expected counts. It removes the pieces
// with a count less than MinExpected, but not the characters. The digamma function makes
// rare pieces less probable (the Bayesian EM of SentencePiece).
//
// Benchmark: BenchmarkTrain.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
//   - 2026-12-19 10:31: quantized matrices, Q1_0, SWAR decoders, var blocks
//   - 2026-12-19 21:41: a benchmark for each function, convention check
//   - 2026-12-21 22:50: train the unigram tokenizer on several cores
func (t *UnigramTrainer) Maximize(expected []float64) {
	var (
		pieces = t.pieces[:0]
		sum    = 0.0
	)

	for i, p := range t.pieces {
		n := expected[i]
		if IsChar(p.text) {
			n = max(n, MinExpected)
		}

		if n >= MinExpected {
			p.value = Digamma(n)
			pieces = append(pieces, p)
			sum += n
		}
	}

	for i := range pieces {
		pieces[i].value -= Digamma(sum)
	}

	t.pieces = pieces
}

// Usage tells how the best splits of the words use a piece: the count, and the number of
// words (with their counts) that have it.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
type Usage struct {
	count, words float64
	last         int
}

// Usages has the usage of each piece, the sum of their counts, and the sum of the counts of all
// words.
//
// Revisions:
//   - 2026-12-21 22:50: initial creation
type Usages struct {
	pieces     []Usage
	sum, total float64
}

// Usages gives the usage of each piece.
//
// Benchmark: BenchmarkTrain, BenchmarkTrainThreads.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
//   - 2026-12-19 10:31: quantized matrices, Q1_0, SWAR decoders, var blocks
//   - 2026-12-19 21:41: a benchmark for each function, convention check
//   - 2026-12-21 22:50: train the unigram tokenizer on several cores
func (t *UnigramTrainer) Usages() *Usages {
	var (
		usages = &Usages{pieces: make([]Usage, len(t.pieces)), sum: 0, total: 0}
		order  = NewInOrder(func(shares []Share) {
			for _, s := range shares {
				n := float64(t.words[s.word].count)
				usages.pieces[s.id].Add(n, int(s.word)+1)
			}
		})
	)

	for _, w := range t.words {
		usages.total += float64(w.count)
	}

	RunBlocks(len(t.workers), len(t.words), func(worker, start, end int) {
		shares := order.Buffer()
		for i := start; i < end; i++ {
			shares = t.workers[worker].lattice.Shares(shares, t.words[i].text, i)
		}

		order.Put(start/BlockItems, shares)
	})

	for _, u := range usages.pieces {
		usages.sum += u.count
	}

	return usages
}

// Shares adds the tokens of the best split of word i, with a text, to shares.
//
// Benchmark: BenchmarkTrain, BenchmarkTrainThreads.
//
// Revisions:
//   - 2026-12-21 22:50: initial creation
func (l *Lattice) Shares(shares []Share, text string, i int) []Share {
	number := int32(i) //nolint:gosec // the text has less words

	for _, tok := range l.Split(text) {
		if tok.id != NoToken {
			shares = append(shares, Share{id: tok.id, word: number, part: 1})
		}
	}

	return shares
}

// Add adds one use of the piece in a word with the count n. word is the number of the word,
// from 1.
//
// Revisions:
//   - 2026-12-21 22:50: initial creation
func (u *Usage) Add(n float64, word int) {
	u.count += n

	if u.last != word {
		u.words += n
		u.last = word
	}
}

// Prune keeps the size pieces whose removal makes the text least probable. It removes a
// piece that no best split uses. It keeps all characters.
//
// Benchmark: BenchmarkTrain, BenchmarkTrainThreads.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
//   - 2026-12-19 10:31: quantized matrices, Q1_0, SWAR decoders, var blocks
//   - 2026-12-19 21:41: a benchmark for each function, convention check
//   - 2026-12-21 22:50: train the unigram tokenizer on several cores
func (t *UnigramTrainer) Prune(size int) {
	var (
		usages = t.Usages()
		losses = make([]float64, len(t.pieces))
	)

	RunBlocks(len(t.workers), len(t.pieces), func(worker, start, end int) {
		lattice := t.workers[worker].lattice
		for i := start; i < end; i++ {
			losses[i] = usages.Loss(t.pieces[i].text, i, lattice)
		}
	})

	var (
		keep []Piece
		rest []int
	)

	for i, p := range t.pieces {
		if IsChar(p.text) {
			keep = append(keep, p)
		} else if losses[i] != NoLoss() {
			rest = append(rest, i)
		}
	}

	slices.SortFunc(rest, func(a, b int) int {
		return cmp.Or(
			cmp.Compare(losses[b], losses[a]),
			cmp.Compare(t.pieces[a].rank, t.pieces[b].rank),
		)
	})

	for _, i := range rest[:min(len(rest), max(0, size-len(keep)))] {
		keep = append(keep, t.pieces[i])
	}

	t.pieces = keep
}

// Loss gives how much less probable the text is without piece i, which has a text. It gives
// NoLoss for a character, and for a piece that no best split uses.
//
// Benchmark: BenchmarkTrain, BenchmarkTrainThreads.
//
// Revisions:
//   - 2026-12-21 22:50: initial creation
func (u *Usages) Loss(text string, i int, lattice *Lattice) float64 {
	use := u.pieces[i]
	if IsChar(text) || use.count == 0 || !lattice.IsBest(text, i) {
		return NoLoss()
	}

	other := lattice.Others(text, i)

	// Without the piece, its count goes to the pieces of its second best split.
	var (
		logSum  = math.Log(u.sum + use.count*float64(len(other)-1))
		without = 0.0
	)

	for _, tok := range other {
		without += math.Log(u.pieces[tok.id].count+use.count) - logSum
	}

	with := math.Log(use.count) - math.Log(u.sum)

	return use.words / u.total * (with - without)
}

// NoLoss is the loss of a piece that is not in the list to compare.
//
// Revisions:
//   - 2026-12-21 22:50: initial creation
func NoLoss() float64 {
	return math.Inf(-1)
}

// IsBest tells if the best split of the text of token i is the token itself.
//
// Revisions:
//   - 2026-12-21 22:50: initial creation
func (l *Lattice) IsBest(text string, i int) bool {
	path := l.Split(text)

	return len(path) == 1 && int(path[0].id) == i
}

// Others gives the best split of the text of token i that does not use the token. For a piece
// there is always one: the characters.
//
// Benchmark: BenchmarkTrain, BenchmarkTrainThreads.
//
// Revisions:
//   - 2026-12-21 22:50: initial creation
func (l *Lattice) Others(text string, i int) []LatticeEnd {
	l.skip = int32(i) //nolint:gosec // less than IDMask
	path := l.Split(text)
	l.skip = NoToken

	return path
}

// Finish makes the vocabulary: the base tokens with their values, then the most probable
// pieces. A byte that is not in the text gets the value of an unknown character.
//
// Benchmark: BenchmarkTrain.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
//   - 2026-12-19 10:31: quantized matrices, Q1_0, SWAR decoders, var blocks
//   - 2026-12-19 21:41: a benchmark for each function, convention check
func (t *UnigramTrainer) Finish(base []string, size int) (*Vocab, error) {
	SortPieces(t.pieces)

	known := map[string]float64{}
	for _, p := range t.pieces {
		known[p.text] = p.value
	}

	var (
		low    = Lowest(t.pieces) - UnknownCost
		tokens = make([][]byte, 0, size)
		values = make([]float32, 0, size)
	)

	for _, text := range base {
		value, ok := known[text]
		if !ok {
			value = low
		}

		tokens = append(tokens, []byte(text))
		values = append(values, float32(value))
	}

	for _, p := range t.pieces {
		if len(tokens) < size && !IsChar(p.text) {
			tokens = append(tokens, []byte(p.text))
			values = append(values, float32(p.value))
		}
	}

	return NewVocab(KindUnigram, tokens, values)
}
