package internal

import (
	"bytes"
	"math"
	"math/rand/v2"
	"slices"
	"strings"
	"sync/atomic"
	"testing"

	"github.com/thebagchi/jexp/nn/nanogpt_go/internal/must"
	"github.com/thebagchi/jexp/nn/nanogpt_go/simd/algo"
)

// TestRunBlocks checks that the blocks have each item one time, and that no two calls with the
// same worker run at the same time.
//
// Revisions:
//   - 2026-12-21 22:50: initial creation
func TestRunBlocks(t *testing.T) {
	t.Parallel()

	for _, threads := range []int{1, 2, 7} {
		for _, n := range []int{0, 1, BlockItems, BlockItems + 1, 50 * BlockItems} {
			var (
				seen = make([]atomic.Int32, n)
				busy = make([]atomic.Bool, threads)
			)

			RunBlocks(threads, n, func(worker, start, end int) {
				if busy[worker].Swap(true) {
					t.Errorf("worker %d runs two times", worker)
				}

				for i := start; i < end; i++ {
					seen[i].Add(1)
				}

				busy[worker].Store(false)
			})

			for i := range seen {
				if seen[i].Load() != 1 {
					t.Fatalf("%d threads: item %d of %d has %d calls",
						threads, i, n, seen[i].Load())
				}
			}
		}
	}
}

// TestInOrder puts the blocks in a random order, from more goroutines: the shares must come in
// the order of the blocks.
//
// Revisions:
//   - 2026-12-21 22:50: initial creation
func TestInOrder(t *testing.T) {
	t.Parallel()

	const blocks = 200

	var (
		got  []int32
		perm = rand.New(rand.NewPCG(1, 2)).Perm(blocks)
		o    = NewInOrder(func(shares []Share) {
			for _, s := range shares {
				got = append(got, s.word)
			}
		})
	)

	RunBlocks(5, blocks*BlockItems, func(_, start, _ int) {
		var (
			block = perm[start/BlockItems]
			word  = int32(2 * block) //nolint:gosec // a small number
			buf   = o.Buffer()
		)

		buf = append(buf, Share{id: 0, word: word, part: 0})
		o.Put(block, append(buf, Share{id: 0, word: word + 1, part: 0}))
	})

	if len(got) != 2*blocks || !slices.IsSorted(got) {
		t.Errorf("got %d shares, sorted: %v", len(got), slices.IsSorted(got))
	}
}

// TestUnigramThreads trains with different numbers of goroutines: the vocabulary must have the
// same bytes.
//
// Revisions:
//   - 2026-12-21 22:50: initial creation
func TestUnigramThreads(t *testing.T) {
	t.Parallel()

	texts := append(RandomTexts(), ReadReadme(t), strings.Repeat("aab ab b ", 50))

	for _, text := range texts {
		opt := NewOptions(KindUnigram, 700)

		want, err := TrainWith(text, opt.WithThreads(1))
		if err != nil {
			t.Fatal(err)
		}

		for _, threads := range []int{0, 2, 3, 8} {
			got, err := TrainWith(text, opt.WithThreads(threads))
			if err != nil {
				t.Fatal(err)
			}

			if !bytes.Equal(got.Bytes(), want.Bytes()) {
				t.Errorf("%.30q: %d threads: a different vocabulary",
					text, threads)
			}
		}
	}
}

// NewTestTrainer gives a trainer of the words of readme.txt that have only ASCII characters.
//
// Revisions:
//   - 2026-12-21 22:50: initial creation
//   - 2026-12-22 09:57: a fixed text for the tokenizer benchmarks
func NewTestTrainer(t *testing.T) *UnigramTrainer {
	t.Helper()

	var (
		split = NewSplitter(algo.AllKernels()[0], RuleOf(KindUnigram), LazyClasses())
		words = slices.DeleteFunc(CountWords(split, ReadReadme(t)), func(w Word) bool {
			return strings.ContainsFunc(w.text, func(r rune) bool {
				return r > '~'
			})
		})
		pieces  = SeedPieces(words, BaseTokens(nil, ByteValues), 3)
		trainer = &UnigramTrainer{
			words: words, pieces: pieces, first: len(pieces),
			trie: nil, unknown: 0, workers: make([]UnigramWorker, 3),
		}
	)

	return trainer
}

// MustBuild makes the trie of the pieces.
//
// Revisions:
//   - 2026-12-21 22:50: initial creation
func MustBuild(t *testing.T, trainer *UnigramTrainer) {
	t.Helper()

	if err := trainer.Build(); err != nil {
		t.Fatal(err)
	}
}

// TestExpect checks that the expected uses of the pieces and the uses in the best splits cover
// each byte of the text one time.
//
// Revisions:
//   - 2026-12-21 22:50: initial creation
func TestExpect(t *testing.T) {
	t.Parallel()

	const tolerance = 1e-6

	trainer := NewTestTrainer(t)
	MustBuild(t, trainer)

	var (
		usages          = trainer.Usages()
		expected        = trainer.Expect()
		want, all, best float64
	)

	for _, w := range trainer.words {
		want += float64(w.count * len(w.text))
	}

	for i, p := range trainer.pieces {
		all += expected[i] * float64(len(p.text))
		best += usages.pieces[i].count * float64(len(p.text))
	}

	if math.Abs(all-want) > tolerance*want || math.Abs(best-want) > tolerance*want {
		t.Errorf("got %v and %v bytes, want %v", all, best, want)
	}
}

// TestOrder checks the order of the pieces by their texts, also after a step that removes some.
//
// Revisions:
//   - 2026-12-21 22:50: initial creation
func TestOrder(t *testing.T) {
	t.Parallel()

	trainer := NewTestTrainer(t)

	for range 2 {
		texts := make([]string, 0, len(trainer.pieces))
		for _, id := range trainer.Order() {
			texts = append(texts, trainer.pieces[id].text)
		}

		if len(texts) != len(trainer.pieces) || !slices.IsSorted(texts) {
			t.Errorf("%d of %d texts, sorted: %v", len(texts), len(trainer.pieces),
				slices.IsSorted(texts))
		}

		MustBuild(t, trainer)
		trainer.Maximize(trainer.Expect())
		MustBuild(t, trainer)
		trainer.Prune(len(trainer.pieces) / 2)
	}
}

// SplitTexts gives the texts of the best split of a word with the pieces, but not with the
// piece without. It makes a new trie.
//
// Revisions:
//   - 2026-12-21 22:50: initial creation
func SplitTexts(t *testing.T, pieces []Piece, word, without string) []string {
	t.Helper()

	var (
		texts  []string
		values []float32
	)

	for _, p := range pieces {
		if p.text != without {
			texts = append(texts, p.text)
			values = append(values, float32(p.value))
		}
	}

	trie, err := NewTrie(texts)
	if err != nil {
		t.Fatal(err)
	}

	var (
		path  = NewLattice(trie, values, float32(Lowest(pieces))-UnknownCost).Split(word)
		split = make([]string, len(path))
	)

	for i, tok := range path {
		split[i] = texts[tok.id]
	}

	return split
}

// SlowLosses gives the loss of each piece that Prune can keep and that is not a character.
//
// Revisions:
//   - 2026-12-21 22:50: initial creation
func SlowLosses(t *testing.T, trainer *UnigramTrainer) map[string]float64 {
	t.Helper()

	var (
		counts, words = map[string]float64{}, map[string]float64{}
		losses        = map[string]float64{}
		sum, total    float64
	)

	for _, w := range trainer.words {
		n := float64(w.count)
		total += n
		split := SplitTexts(t, trainer.pieces, w.text, "")

		for i, text := range split {
			sum += n
			counts[text] += n

			if !slices.Contains(split[:i], text) {
				words[text] += n
			}
		}
	}

	for _, p := range trainer.pieces {
		best := SplitTexts(t, trainer.pieces, p.text, "")
		if IsChar(p.text) || counts[p.text] == 0 || len(best) > 1 {
			continue
		}

		var (
			n     = counts[p.text]
			other = SplitTexts(t, trainer.pieces, p.text, p.text)
			more  = sum + n*float64(len(other)-1)
			loss  = math.Log(n / sum)
		)

		for _, text := range other {
			loss -= math.Log((counts[text] + n) / more)
		}

		losses[p.text] = loss * words[p.text] / total
	}

	return losses
}

// TestPrune compares the pieces that Prune keeps, and their order, with SlowLosses. Losses that
// are almost equal can have any order.
//
// Revisions:
//   - 2026-12-21 22:50: initial creation
func TestPrune(t *testing.T) {
	t.Parallel()

	const tolerance = 1e-9

	trainer := NewTestTrainer(t)
	trainer.words = trainer.words[:150]
	trainer.pieces = SeedPieces(trainer.words, BaseTokens(nil, ByteValues), 2)
	trainer.first = len(trainer.pieces)
	MustBuild(t, trainer)

	losses := SlowLosses(t, trainer)
	trainer.Prune(len(trainer.pieces))

	rest := slices.DeleteFunc(slices.Clone(trainer.pieces), func(p Piece) bool {
		return IsChar(p.text)
	})

	if len(rest) != len(losses) || len(rest) == 0 {
		t.Fatalf("got %d pieces, want %d", len(rest), len(losses))
	}

	for i := range rest[1:] {
		var (
			a, b   = rest[i], rest[i+1]
			x, okX = losses[a.text]
			y, okY = losses[b.text]
		)

		if !okX || !okY || x < y-tolerance || x == y && a.text > b.text {
			t.Errorf("%q with loss %v is before %q with %v", a.text, x, b.text, y)
		}
	}
}

// TestSortPieces checks the order: the highest value, then the text.
//
// Revisions:
//   - 2026-12-21 22:50: initial creation
func TestSortPieces(t *testing.T) {
	t.Parallel()

	pieces := []Piece{
		{text: "b", value: -1, rank: 0},
		{text: "c", value: -1, rank: 0},
		{text: "z", value: 0, rank: 0},
		{text: "a", value: -1, rank: 0},
	}

	RankPieces(pieces)
	slices.Reverse(pieces)
	SortPieces(pieces)

	var got strings.Builder
	for _, p := range pieces {
		got.WriteString(p.text)
	}

	if got.String() != "zabc" {
		t.Errorf("got the order %s, want zabc", got.String())
	}
}

// TestRunBlocksPanic checks that a panic of work goes to the caller of RunBlocks as a
// *safe.PanicError.
//
// Revisions:
//   - 2026-12-28 11:00: initial creation
func TestRunBlocksPanic(t *testing.T) {
	t.Parallel()

	for _, bad := range []int{0, 5 * BlockItems, 9 * BlockItems} {
		p := must.Panic(t, func() {
			RunBlocks(4, 10*BlockItems, func(_, start, _ int) {
				if start == bad {
					panic(bad)
				}
			})
		})
		if p.Value() != bad {
			t.Errorf("panic %v, want %d", p.Value(), bad)
		}
	}
}
