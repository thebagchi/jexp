package internal

import (
	"math/rand/v2"
	"slices"
	"strings"
	"testing"
)

// TestWordKeyCut checks that each cut of a key gives the keys of the two parts of the text.
//
// Revisions:
//   - 2026-12-20 20:39: initial creation
func TestWordKeyCut(t *testing.T) {
	t.Parallel()

	text := "\xff\x01\x80abc\x00\xfe\x7f\xc3\xa9 \x00xyz"

	for n := 2; n <= MaxWord; n++ {
		key := KeyOf(text, 0, n)

		for at := 1; at < n; at++ {
			first, second := key.Cut(at)

			if want := KeyOf(text, 0, at); first != want {
				t.Errorf("cut %d/%d, first: got %x, want %x", at, n, first, want)
			}

			if want := KeyOf(text, at, n); second != want {
				t.Errorf("cut %d/%d, second: got %x, want %x", at, n, second, want)
			}
		}
	}
}

// OldPairEntries is PairEntries with two map lookups for each cut of each token.
//
// Revisions:
//   - 2026-12-20 20:39: initial creation
func OldPairEntries(v *Vocab) []uint64 {
	var entries []uint64

	for id, tok := range v.tokens {
		for cut := 1; cut < len(tok); cut++ {
			a, okA := v.index[string(tok[:cut])]
			b, okB := v.index[string(tok[cut:])]

			if okA && okB {
				entries = append(entries, PairEntry(a, b, int32(id)))
			}
		}
	}

	return entries
}

// TestPairEntries checks the pairs against OldPairEntries: for a trained vocabulary of each
// kind, for the vocabulary of GPT-2 if the file is there, and for tokens of all lengths around
// MaxWord, with an empty token, equal tokens and zero bytes.
//
// Revisions:
//   - 2026-12-20 20:39: initial creation
func TestPairEntries(t *testing.T) {
	t.Parallel()

	special := slices.Grow([][]byte{{'a', 'a'}, {'a', 0}, {'b'}, {'a', 'a', 'b'}}, MaxWord)
	for n := range 2*MaxWord + 2 {
		special = append(special, []byte(strings.Repeat("a", n)), make([]byte, n))
	}

	vocabs := append(BenchVocabs(t), BenchVocab{
		name:  "special",
		vocab: NewTokens(KindBytes, special, nil),
	})

	for _, v := range vocabs {
		words := NewWordTable(v.vocab.tokens)

		got, err := PairEntries(v.vocab, &words)
		if err != nil {
			t.Fatal(err)
		}

		if want := OldPairEntries(v.vocab); !slices.Equal(got, want) {
			t.Errorf("%s: got %d pairs, want other %d", v.name, len(got), len(want))
		}
	}
}

// TestMerges checks that the two tokens of each merge rule make its token, that the rules
// are in the order of the token ids, and that only the kinds of IsBytes have rules.
//
// Revisions:
//   - 2026-12-21 06:37: initial creation
func TestMerges(t *testing.T) {
	t.Parallel()

	for _, v := range BenchVocabs(t) {
		var (
			merges = v.vocab.Merges()
			last   = 0
		)

		if v.vocab.Kind().IsBytes() != (len(merges) > 0) {
			t.Errorf("%s: %d merge rules", v.name, len(merges))
		}

		for i, m := range merges {
			var (
				tokens = v.vocab.tokens
				got    = string(tokens[m.Left()]) + string(tokens[m.Right()])
				want   = string(tokens[m.Made()])
			)

			if got != want || m.Made() < last {
				t.Fatalf("%s: rule %d: %q makes %q", v.name, i, got, want)
			}

			last = m.Made()
		}
	}
}

// RandomEntries gives n entries with ids below limit. With a small limit, some have the same
// pair.
//
// Revisions:
//   - 2026-12-20 21:07: initial creation
func RandomEntries(rng *rand.Rand, n int, limit int32) []uint64 {
	entries := make([]uint64, n)
	for i := range entries {
		entries[i] = PairEntry(rng.Int32N(limit), rng.Int32N(limit), rng.Int32N(limit))
	}

	return entries
}

// CheckPairTable checks the table of a list of entries against a map: the pairs of the list,
// the same pairs in the opposite order, and pairs with one other token.
//
// Revisions:
//   - 2026-12-20 21:07: initial creation
func CheckPairTable(t *testing.T, entries []uint64) PairTable {
	t.Helper()

	var (
		table = NewPairTable(entries)
		want  = map[[2]int32]int32{}
	)

	for _, e := range entries {
		a, b, id := PairOf(e)
		if _, ok := want[[2]int32{a, b}]; !ok {
			want[[2]int32{a, b}] = id
		}
	}

	for _, e := range append(entries, PairEntry(0, 0, 0), PairEntry(IDMask, IDMask, 0)) {
		a, b, _ := PairOf(e)

		for _, pair := range [][2]int32{{a, b}, {b, a}, {a ^ 1, b}, {a, b ^ 1}} {
			id, ok := want[pair]
			if !ok {
				id = NoRank
			}

			if got := table.Find(pair[0], pair[1]); got != id {
				t.Fatalf("%d, %d: got %d, want %d", len(entries), pair, got, id)
			}
		}
	}

	return table
}

// TestPairTable checks tables of many sizes, with small and with large ids. Some of the small
// tables must need more than one factor, so that the test also checks the new start.
//
// Revisions:
//   - 2026-12-20 21:07: initial creation
func TestPairTable(t *testing.T) {
	t.Parallel()

	var (
		rng   = rand.New(rand.NewPCG(1, 2))
		again = 0
	)

	for n := range 300 {
		for _, limit := range []int32{4, 1024, IDMask + 1} {
			table := CheckPairTable(t, RandomEntries(rng, n, limit))
			if table.factor != HashFactor {
				again++
			}
		}
	}

	if again == 0 {
		t.Error("no table needed a second factor")
	}

	for _, n := range []int{1 << 10, 1<<15 - 1, 1 << 15, 100_000} {
		CheckPairTable(t, RandomEntries(rng, n, IDMask+1))
	}
}
