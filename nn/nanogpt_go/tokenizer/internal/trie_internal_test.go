package internal

import (
	"math/rand/v2"
	"slices"
	"strings"
	"testing"
	"unicode/utf8"
)

// Prefixes gives the ids of the tokens at the start of a text, from the shortest to the longest
// one. If some tokens are equal, it gives the last one.
//
// Revisions:
//   - 2026-12-20 21:21: initial creation
func Prefixes(tokens map[string]int32, text string) []int32 {
	var ids []int32

	for n := range len(text) {
		if id, ok := tokens[text[:n+1]]; ok {
			ids = append(ids, id)
		}
	}

	return ids
}

// CheckTrie checks all steps of the trie of the tokens at each position of a text.
//
// Revisions:
//   - 2026-12-20 21:21: initial creation
func CheckTrie(t *testing.T, tokens []string, text string) {
	t.Helper()

	trie, err := NewTrie(tokens)
	if err != nil {
		t.Fatal(err)
	}

	known := map[string]int32{}

	for id, tok := range tokens {
		if tok != "" && utf8.ValidString(tok) {
			known[tok] = int32(id)
		}
	}

	for at := range len(text) {
		var (
			part = text[at:min(len(text), at+MaxWord)]
			node = trie.Root()
			got  []int32
			want = Prefixes(known, part)
		)

		for i := range len(part) {
			child, ok := trie.Step(node, part[i])
			if !ok {
				break
			}

			node = child
			if id := node.Token(); id != NoToken {
				got = append(got, id)
			}
		}

		if !slices.Equal(got, want) {
			t.Fatalf("%d tokens, %q: got %d, want %d", len(tokens), part, got, want)
		}
	}
}

// RandomText gives a text of n characters. The characters have 1 to 3 bytes, with the zero
// byte, and many of them have an equal last byte.
//
// Revisions:
//   - 2026-12-20 21:21: initial creation
func RandomText(rng *rand.Rand, n int) string {
	var (
		chars = []rune{0, 1, 'a', 'b', 'c', 0x7f, 0x80, 0xc0, 0x100, 0x140, 0x1000, 0xffff}
		text  strings.Builder
	)

	for range n {
		text.WriteRune(chars[rng.IntN(len(chars))])
	}

	return text.String()
}

// TestTrie checks the trie against a search with a map: for random tokens with equal ones,
// empty ones and ones that are not UTF-8, for no tokens, and for the tokens of GPT-2 if the
// file is there.
//
// Revisions:
//   - 2026-12-20 21:21: initial creation
func TestTrie(t *testing.T) {
	t.Parallel()

	rng := rand.New(rand.NewPCG(1, 2))

	for n := range 100 {
		tokens := slices.Grow([]string{"", "\xff", "a\x80"}, n*n)
		for range n * n / 4 {
			tokens = append(tokens, RandomText(rng, 1+rng.IntN(4)))
		}

		CheckTrie(t, tokens, RandomText(rng, 100))
	}

	CheckTrie(t, nil, RandomText(rng, 100))
	CheckTrie(t, Texts(Gpt2(t).tokens), ReadReadme(t))
}
