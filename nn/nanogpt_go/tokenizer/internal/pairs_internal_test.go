package internal

import (
	"cmp"
	"math/rand/v2"
	"slices"
	"strings"
	"testing"

	"github.com/thebagchi/jexp/nn/nanogpt_go/simd/algo"
)

// TestPairNumbers compares the table with a map, over some growths of the table.
//
// Revisions:
//   - 2026-12-21 22:15: initial creation
func TestPairNumbers(t *testing.T) {
	t.Parallel()

	const keys = 3000

	var (
		rng     = rand.New(rand.NewPCG(1, 2))
		numbers = NewPairNumbers(4)
		want    = map[uint64]int32{}
	)

	for range 4 * keys {
		var (
			n   = rng.Int32N(keys)
			key = Pair{a: n / 50, b: n % 50, inside: n%7 == 0}.Key()
		)

		number, ok := want[key]
		if !ok {
			number = int32(len(want)) //nolint:gosec // at most keys
			want[key] = number
		}

		if got := numbers.Number(key); got != number {
			t.Fatalf("key %x: got number %d, want %d", key, got, number)
		}
	}
}

// QueueTexts are texts with equal lengths, equal first bytes, zero bytes, characters of more
// than one byte, and bytes that are not a character.
//
// Revisions:
//   - 2026-12-21 22:15: initial creation
func QueueTexts() []string {
	return []string{
		"a", "b", "a\x00", "a\x00\x00", "ab", "\u00e9", "\u00e9a", "\xc3", "\xc3a",
		"12345678", "12345678a", "12345678b", "12345678\x00", "1234567", "1234567\x00",
		strings.Repeat("x", MaxRunes-1), strings.Repeat("x", MaxRunes),
		strings.Repeat("x", MaxRunes+1), strings.Repeat("w", MaxRunes+2),
	}
}

// TestPairQueue puts items in the queue and takes some out, and compares with a sorted list.
//
// Revisions:
//   - 2026-12-21 22:15: initial creation
func TestPairQueue(t *testing.T) {
	t.Parallel()

	var (
		rng   = rand.New(rand.NewPCG(3, 4))
		texts = QueueTexts()
		queue = PairQueue{items: nil, compare: func(x, y int32) int {
			return CompareTexts([]byte(texts[x]), []byte(texts[y]))
		}}
		list []QueueItem
	)

	sizes := make([]int, len(texts))
	for i, text := range texts {
		sizes[i] = len([]rune(text))
	}

	order := func(a, b QueueItem) int {
		return cmp.Or(b.Count()-a.Count(), sizes[a.pair]-sizes[b.pair],
			strings.Compare(texts[a.pair], texts[b.pair]))
	}

	for step := range 3000 {
		if len(list) == 0 || rng.IntN(5) < 3 && step < 2000 {
			var (
				n    = rng.Int32N(int32(len(texts))) //nolint:gosec // a short list
				item = NewQueueItem(n, 1+rng.IntN(4), []byte(texts[n]))
			)

			item = item.WithCount(item.Count() + 1)

			queue.Push(item)

			list = append(list, item)

			continue
		}

		slices.SortFunc(list, order)

		if got := queue.Pop(); order(got, list[0]) != 0 {
			t.Fatalf("step %d: got %.9q with %d, want %.9q with %d", step,
				texts[got.pair], got.Count(), texts[list[0].pair], list[0].Count())
		}

		list = list[1:]
	}
}

// SlowJoiner is a trainer that counts all pairs again for each token. It uses only the tokens
// and the rules of Joiner.
//
// Revisions:
//   - 2026-12-21 22:15: initial creation
type SlowJoiner struct {
	*Joiner

	words [][]int32
	times []int
}

// NewSlowJoiner gives the slow trainer with the words, the tokens and the rules of j. Then j
// belongs to it.
//
// Revisions:
//   - 2026-12-21 22:15: initial creation
func NewSlowJoiner(j *Joiner) *SlowJoiner {
	s := &SlowJoiner{Joiner: j, words: nil, times: nil}

	for i := int32(0); int(i) < len(j.spots); i++ {
		if j.spots[i].prev == NoLink {
			s.words = append(s.words, nil)
			s.times = append(s.times, j.WordCount(i))
		}

		w := len(s.words) - 1
		s.words[w] = append(s.words[w], j.spots[i].id)
	}

	return s
}

// Text gives the text of a pair.
//
// Revisions:
//   - 2026-12-21 22:15: initial creation
func (s *SlowJoiner) Text(p Pair) string {
	return s.tokens[p.a].text + s.tokens[p.b].text
}

// Best gives the pair for the next token, if there is one.
//
// Revisions:
//   - 2026-12-21 22:15: initial creation
func (s *SlowJoiner) Best() (Pair, bool) {
	counts := map[Pair]int{}

	for w, word := range s.words {
		for i := range len(word) - 1 {
			p := Pair{a: word[i], b: word[i+1], inside: s.insides && i > 0}
			counts[p] += s.times[w]
		}
	}

	var pairs []Pair

	for p, n := range counts {
		if n >= MinCount && s.valid(p, []byte(s.Text(p))) {
			pairs = append(pairs, p)
		}
	}

	if len(pairs) == 0 {
		return Pair{a: 0, b: 0, inside: false}, false
	}

	return slices.MinFunc(pairs, func(p, q Pair) int {
		x, y := s.Text(p), s.Text(q)

		return cmp.Or(counts[q]-counts[p], len([]rune(x))-len([]rune(y)),
			strings.Compare(x, y), cmp.Compare(p.Key(), q.Key()))
	}), true
}

// Join makes a token of a pair, if it is new, and joins the pair in all words.
//
// Revisions:
//   - 2026-12-21 22:15: initial creation
func (s *SlowJoiner) Join(p Pair) {
	tok := Token{text: s.Text(p), inside: p.inside}

	id := slices.Index(s.tokens, tok)
	if id < 0 {
		id = len(s.tokens)
		s.tokens = append(s.tokens, tok)
	}

	for w, word := range s.words {
		for i := 0; i+1 < len(word); i++ {
			if word[i] == p.a && word[i+1] == p.b && p.inside == (s.insides && i > 0) {
				word[i] = int32(id) //nolint:gosec // at most IDMask
				word = slices.Delete(word, i+1, i+2)
			}
		}

		s.words[w] = word
	}
}

// Run makes tokens until there are size of them, or no pair is left.
//
// Revisions:
//   - 2026-12-21 22:15: initial creation
func (s *SlowJoiner) Run(size int) {
	for len(s.tokens) < size {
		p, ok := s.Best()
		if !ok {
			return
		}

		s.Join(p)
	}
}

// RandomTexts gives texts of few different characters: they have many equal counts, and many
// characters that repeat.
//
// Revisions:
//   - 2026-12-21 22:15: initial creation
func RandomTexts() []string {
	const each = 6

	var (
		rng   = rand.New(rand.NewPCG(5, 6))
		kinds = []string{"a ", "ab ", "ab: 1", "a\u00e9 '\n", "abcde  "}
		texts = make([]string, 0, each*len(kinds))
	)

	for _, chars := range kinds {
		for range each {
			var (
				all  = []rune(chars)
				text strings.Builder
			)

			for range 20 + rng.IntN(300) {
				text.WriteRune(all[rng.IntN(len(all))])
			}

			texts = append(texts, text.String())
		}
	}

	return texts
}

// CompareJoiners runs the trainer and the slow trainer, each with its own Joiner from start.
//
// Revisions:
//   - 2026-12-21 22:15: initial creation
func CompareJoiners(t *testing.T, size int, start func() (*Joiner, error)) {
	t.Helper()

	j, err := start()
	if err != nil {
		t.Fatal(err)
	}

	other, err := start()
	if err != nil {
		t.Fatal(err)
	}

	slow := NewSlowJoiner(other)
	slow.Run(size)
	j.Run(size)

	if !slices.Equal(j.tokens, slow.tokens) {
		t.Errorf("got %+v, want %+v", j.tokens[ByteValues:], slow.tokens[ByteValues:])
	}
}

// TestJoinerWords compares the trainer of the words with the slow trainer.
//
// Revisions:
//   - 2026-12-21 22:15: initial creation
func TestJoinerWords(t *testing.T) {
	t.Parallel()

	const size = ByteValues + 40

	for _, kind := range []Kind{KindBytes, KindSentenceBPE, KindWordPiece} {
		split := NewSplitter(algo.AllKernels()[0], RuleOf(kind), LazyClasses())

		for _, text := range RandomTexts() {
			words := CountWords(split, text)

			CompareJoiners(t, size, func() (*Joiner, error) {
				j := NewJoiner(BaseTokens(words, size))
				j.insides = kind == KindWordPiece
				j.valid = j.CharRule(kind)

				return j, j.AddWords(words)
			})
		}
	}
}

// TestJoinerText compares stage 2 of SuperBPE with the slow trainer.
//
// Revisions:
//   - 2026-12-21 22:15: initial creation
func TestJoinerText(t *testing.T) {
	t.Parallel()

	const (
		stage1 = ByteValues + 5
		size   = ByteValues + 60
	)

	for _, text := range RandomTexts() {
		part, err := Train(KindBytes, text, stage1)
		if err != nil {
			t.Fatal(err)
		}

		CompareJoiners(t, size, func() (*Joiner, error) {
			j := NewJoiner(Texts(part.tokens))
			j.valid = SuperRule{ids: j.ids, first: part.Size()}.Valid

			return j, j.AddText(part, text)
		})
	}
}

// TestJoinerSameToken starts with a text that has tokens of more than one character and also
// their parts. Then a join makes a token that is there already, and its pairs get positions
// between the positions that they have.
//
// Revisions:
//   - 2026-12-21 22:15: initial creation
func TestJoinerSameToken(t *testing.T) {
	t.Parallel()

	const texts, tokens = 200, 100

	var (
		rng  = rand.New(rand.NewPCG(7, 8))
		base = append(BaseTokens(nil, ByteValues), "ab", "aab", "ba", "aa")
	)

	for range texts {
		ids := make([]int32, tokens)
		for i := range ids {
			ids[i] = 'a' + rng.Int32N(2)
			if rng.IntN(3) == 0 {
				ids[i] = ByteValues + rng.Int32N(4)
			}
		}

		CompareJoiners(t, len(base)+tokens, func() (*Joiner, error) {
			j := NewJoiner(base)

			return j, j.Link(ids, []int{tokens / 2})
		})
	}
}
