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
	"unicode/utf8"
)

// The settings of the trainer, as in SentencePiece.
const (
	EMSteps      = 2
	ShrinkFactor = 0.75
	SizeMargin   = 1.1
	MinExpected  = 0.5
	UnknownCost  = 10
)

// Piece is a token with its value: the logarithm of its probability.
type Piece struct {
	text  string
	value float64
}

// UnigramTrainer is the state of the trainer.
type UnigramTrainer struct {
	words   []Word
	pieces  []Piece
	trie    *Trie
	lattice *Lattice
}

// TrainUnigram makes a vocabulary of at most size tokens from the words. base has the first
// tokens.
//
// Benchmark: BenchmarkTrain.
func TrainUnigram(words []Word, base []string, size int) (*Vocab, error) {
	var (
		t = &UnigramTrainer{
			words:   words,
			pieces:  SeedPieces(words, base),
			trie:    nil,
			lattice: nil,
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
func IsChar(text string) bool {
	return len(FirstChar(text)) == len(text)
}

// SeedPieces gives the characters of the words that are in base, and the valid texts of
// these characters. The first value is the count times the length.
//
// Benchmark: BenchmarkTrain.
func SeedPieces(words []Word, base []string) []Piece {
	var (
		counts  = map[string]int{}
		scripts = NewScripts()
	)

	known := map[string]bool{}
	for _, text := range base {
		known[text] = true
	}

	for _, w := range words {
		for at := range w.text {
			CountStarts(counts, w.text[at:], w.count, known)
		}
	}

	pieces := make([]Piece, 0, len(counts))

	for text, n := range counts {
		chars := utf8.RuneCountInString(text)
		if (IsChar(text) || n >= MinCount) && scripts.Valid(text) {
			pieces = append(pieces, Piece{text: text, value: float64(n * chars)})
		}
	}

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

// CountStarts adds n to the count of each text of at most MaxChars known characters at the
// start of word.
//
// Benchmark: BenchmarkTrain.
func CountStarts(counts map[string]int, word string, n int, known map[string]bool) {
	end := 0

	for chars := 0; chars < MaxChars && end < len(word); chars++ {
		char := FirstChar(word[end:])
		if !known[char] {
			return
		}

		end += len(char)
		counts[word[:end]] += n
	}
}

// SortPieces puts the pieces in the order of the value, highest first, and then of the text.
func SortPieces(pieces []Piece) {
	slices.SortFunc(pieces, func(a, b Piece) int {
		return cmp.Or(cmp.Compare(b.value, a.value), strings.Compare(a.text, b.text))
	})
}

// Lowest gives the lowest value of the pieces.
//
// Benchmark: BenchmarkTrain.
func Lowest(pieces []Piece) float64 {
	low := 0.0
	for _, p := range pieces {
		low = min(low, p.value)
	}

	return low
}

// Build makes the trie and the lattice of the pieces.
//
// Benchmark: BenchmarkTrain.
func (t *UnigramTrainer) Build() error {
	var (
		texts  = make([]string, len(t.pieces))
		values = make([]float32, len(t.pieces))
	)

	for i, p := range t.pieces {
		texts[i], values[i] = p.text, float32(p.value)
	}

	var err error
	if t.trie, err = NewTrie(texts); err != nil {
		return err
	}

	t.lattice = NewLattice(t.trie, values, float32(Lowest(t.pieces)-UnknownCost))

	return nil
}

// Edge is a token of a lattice, from byte start to byte end of a word. The id is NoToken for
// a character that is not a piece.
type Edge struct {
	start, end int
	id         int32
	value      float64
}

// Edges adds all tokens of a word to edges, in the order of their starts.
//
// Benchmark: BenchmarkTrain.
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
				value: float64(t.lattice.unknown),
			})
		}

		at = next
	}

	return edges
}

// LogAdd gives log(e^a + e^b).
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
// Benchmark: BenchmarkTrain.
func (t *UnigramTrainer) Expect() []float64 {
	expected := make([]float64, len(t.pieces))

	var (
		edges             []Edge
		forward, backward []float64
	)

	for _, w := range t.words {
		edges = t.Edges(edges[:0], w.text)
		forward, backward = forward[:0], backward[:0]

		for range len(w.text) + 1 {
			forward = append(forward, math.Inf(-1))
			backward = append(backward, math.Inf(-1))
		}

		forward[0], backward[len(w.text)] = 0, 0

		for _, e := range edges {
			forward[e.end] = LogAdd(forward[e.end], forward[e.start]+e.value)
		}

		for _, e := range slices.Backward(edges) {
			backward[e.start] = LogAdd(backward[e.start], backward[e.end]+e.value)
		}

		for _, e := range edges {
			if e.id != NoToken {
				p := forward[e.start] + e.value + backward[e.end] - backward[0]
				expected[e.id] += float64(w.count) * math.Exp(p)
			}
		}
	}

	return expected
}

// The constants of Digamma: the series is good for x from DigammaMin.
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
			pieces = append(pieces, Piece{text: p.text, value: Digamma(n)})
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
type Usage struct {
	count, words float64
	last         int
}

// Usages gives the usage of each piece, and the sum of the counts of all words.
//
// Benchmark: BenchmarkTrain.
func (t *UnigramTrainer) Usages() ([]Usage, float64) {
	var (
		usages = make([]Usage, len(t.pieces))
		total  = 0.0
	)

	for i, w := range t.words {
		n := float64(w.count)
		total += n

		for _, tok := range t.lattice.Split(w.text) {
			if tok.id == NoToken {
				continue
			}

			u := &usages[tok.id]
			u.count += n

			if u.last != i+1 {
				u.words += n
				u.last = i + 1
			}
		}
	}

	return usages, total
}

// Prune keeps the size pieces whose removal makes the text least probable. It removes a
// piece that no best split uses. It keeps all characters.
//
// Benchmark: BenchmarkTrain.
func (t *UnigramTrainer) Prune(size int) {
	usages, total := t.Usages()
	sum := 0.0

	for _, u := range usages {
		sum += u.count
	}

	var keep, rest []Piece

	losses := map[string]float64{}

	for i, p := range t.pieces {
		if IsChar(p.text) {
			keep = append(keep, p)

			continue
		}

		u := usages[i]
		if u.count == 0 || !t.IsBest(p.text, i) {
			continue
		}

		other := t.Others(p.text, i)

		// Without the piece, its count goes to the pieces of its second best split.
		var (
			logSum  = math.Log(sum + u.count*float64(len(other)-1))
			without = 0.0
		)

		for _, id := range other {
			without += math.Log(usages[id].count+u.count) - logSum
		}

		with := math.Log(u.count) - math.Log(sum)
		losses[p.text] = u.words / total * (with - without)
		rest = append(rest, p)
	}

	slices.SortFunc(rest, func(a, b Piece) int {
		return cmp.Or(
			cmp.Compare(losses[b.text], losses[a.text]),
			strings.Compare(a.text, b.text),
		)
	})

	rest = rest[:min(len(rest), max(0, size-len(keep)))]
	t.pieces = slices.Concat(keep, rest)
}

// IsBest tells if the best split of the text of piece i is the piece itself.
func (t *UnigramTrainer) IsBest(text string, i int) bool {
	path := t.lattice.Split(text)

	return len(path) == 1 && int(path[0].id) == i
}

// Others gives the pieces of the best split of the text of piece i that does not use the
// piece. There is always one: the characters.
//
// Benchmark: BenchmarkTrain.
func (t *UnigramTrainer) Others(text string, i int) []int32 {
	t.lattice.skip = int32(i) //nolint:gosec // less than IDMask
	path := t.lattice.Split(text)
	t.lattice.skip = NoToken

	ids := make([]int32, 0, len(path))

	for _, tok := range path {
		ids = append(ids, tok.id)
	}

	return ids
}

// Finish makes the vocabulary: the base tokens with their values, then the most probable
// pieces. A byte that is not in the text gets the value of an unknown character.
//
// Benchmark: BenchmarkTrain.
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
