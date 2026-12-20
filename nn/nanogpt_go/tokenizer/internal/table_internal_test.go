package internal

import (
	"slices"
	"strings"
	"testing"
)

// TestWordKeyCut checks that each cut of a key gives the keys of the two parts of the text.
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
