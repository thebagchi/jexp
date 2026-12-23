package internal

import (
	"errors"
	"fmt"
	"math/rand/v2"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"testing"
	"unicode"

	"github.com/thebagchi/jexp/nn/nanogpt_go/simd/algo"
)

// NewByteVocab makes a byte vocabulary: the 256 bytes, and then the tokens.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func NewByteVocab(t *testing.T, tokens ...string) *Vocab {
	t.Helper()

	const bytes = 256

	all := make([][]byte, 0, bytes+len(tokens))
	for c := range bytes {
		all = append(all, []byte{byte(c)})
	}

	for _, tok := range tokens {
		all = append(all, []byte(tok))
	}

	v, err := NewVocab(KindBytes, all, nil)
	if err != nil {
		t.Fatal(err)
	}

	return v
}

// SplitText gives the pieces of a text from Pieces, and panics if Next gives other pieces.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
//   - 2026-12-22 11:19: split the text into pieces faster
func SplitText(s *Splitter, text string) []string {
	var pieces []string

	s.Reset(text)

	for at, end := range s.Pieces() {
		pieces = append(pieces, text[at:end])
	}

	for i, at := 0, 0; at < len(text); i++ {
		end := s.Next(at)
		if i >= len(pieces) || text[at:end] != pieces[i] {
			panic(fmt.Sprintf("Next: piece %d %q, Pieces %q", i, text[at:end], pieces))
		}

		at = end
	}

	return pieces
}

// TestSplitRandomGPT2 compares the splitter with SlowSplitGPT2 and SlowSplitWords on random
// texts, with each kernel set.
//
// Revisions:
//   - 2026-12-22 11:19: initial creation
func TestSplitRandomGPT2(t *testing.T) {
	t.Parallel()

	const texts, longest = 20000, 100

	var (
		parts = []string{
			"a", "B", "s", "ll", "'", "'s", "'RE", "'re", "'d", "'ve",
			"1", "23", "٤", "½",
			"!", ".", " ", "  ", "\n", "\r\n", "\t", "—", "é", "\U0001f642",
		}
		rng = rand.New(rand.NewPCG(5, 6))
	)

	for _, k := range algo.AllKernels() {
		var (
			gpt2  = NewSplitter(k, RuleGPT2, LazyClasses())
			words = NewSplitter(k, RuleWords, nil)
		)

		for range texts {
			var b strings.Builder
			for range rng.IntN(longest) {
				b.WriteString(parts[rng.IntN(len(parts))])
			}

			var (
				text      = b.String()
				got, want = SplitText(gpt2, text), SlowSplitGPT2(text)
			)

			if !slices.Equal(got, want) {
				t.Fatalf("%s, GPT-2: got %q, want %q", k.Name(), got, want)
			}

			got, want = SplitText(words, text), SlowSplitWords(text)
			if !slices.Equal(got, want) {
				t.Fatalf("%s, words: got %q, want %q", k.Name(), got, want)
			}
		}
	}
}

// SlowSplitGPT2 gives the pieces of a text as the split pattern of GPT-2 (split.go). It tries
// the parts of the pattern one after the other, as a program for regular expressions does.
//
// Revisions:
//   - 2026-12-22 11:19: initial creation
func SlowSplitGPT2(text string) []string {
	var (
		pieces []string
		other  = func(r rune) bool {
			return !unicode.IsSpace(r) && !unicode.IsLetter(r) && !unicode.IsNumber(r)
		}
	)

	for rest := []rune(text); len(rest) > 0; {
		n := SlowContractionGPT2(rest)

		for _, in := range []func(rune) bool{unicode.IsLetter, unicode.IsNumber, other} {
			if n == 0 {
				n = SpaceThen(rest, in)
			}
		}

		if n == 0 {
			n = SlowSpaceGPT2(rest)
		}

		pieces = append(pieces, string(rest[:n]))
		rest = rest[n:]
	}

	return pieces
}

// SlowContractionGPT2 is '(?:[sdmt]|ll|ve|re).
//
// Revisions:
//   - 2026-12-22 11:19: initial creation
func SlowContractionGPT2(text []rune) int {
	for _, c := range []string{"'s", "'d", "'m", "'t", "'ll", "'ve", "'re"} {
		if strings.HasPrefix(string(text), c) {
			return len(c)
		}
	}

	return 0
}

// SpaceThen is " ?X+", for the characters X of a class.
//
// Revisions:
//   - 2026-12-22 11:19: initial creation
func SpaceThen(text []rune, in func(rune) bool) int {
	at := 0
	if text[0] == ' ' {
		at = 1
	}

	if n := Run(text[at:], in); n > 0 {
		return at + n
	}

	return 0
}

// SlowSpaceGPT2 is \s+(?!\S)|\s.
//
// Revisions:
//   - 2026-12-22 11:19: initial creation
func SlowSpaceGPT2(text []rune) int {
	n := Run(text, unicode.IsSpace)
	if n > 1 && n < len(text) {
		return n - 1
	}

	return n
}

// SlowSplitWords gives the pieces of a text for RuleWords: each ASCII white space character
// starts a piece.
//
// Revisions:
//   - 2026-12-22 11:19: initial creation
func SlowSplitWords(text string) []string {
	var pieces []string

	for len(text) > 0 {
		n := 1 + strings.IndexAny(text[1:], " \t\n\v\f\r")
		if n == 0 {
			n = len(text)
		}

		pieces = append(pieces, text[:n])
		text = text[n:]
	}

	return pieces
}

// TestSplit splits texts as the split pattern of GPT-2 does, with each kernel set and at
// each position in a block of the masks.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
//   - 2026-12-20 21:44: split text with wide characters faster
func TestSplit(t *testing.T) {
	t.Parallel()

	for _, want := range [][]string{
		{"Hello", ",", " world", "!"},
		{"I", "'ll", " say", " it", "'s", " we", "'", "VE"},
		{"don", "''", "t"},
		{"I", "'ll", "ama", "'s", "'s", " '", "s"},
		{"a", "  ", " b", " ", "\n", "c", " \n "},
		{"a", " \u00a0", " b", "\u2003", "\u3000", "c", "\u00a0"},
		{"x", "123", " 45\u00b2", " =", " \u0436\u00e9"},
		{"a", "\xff\xfe", "b", " \U0001f642"},
	} {
		for _, k := range algo.AllKernels() {
			s := NewSplitter(k, RuleGPT2, LazyClasses())

			for n := range 2 * algo.TextBlock {
				// A word before the text, and a digit that ends it.
				all := append([]string{strings.Repeat("w", n+1), "0"}, want...)

				got := SplitText(s, strings.Join(all, ""))
				if !slices.Equal(got, all) {
					t.Fatalf("%s: got %q, want %q", k.Name(), got, all)
				}
			}
		}
	}
}

// TestEncodeBytes checks the order of the joins and the EndOfText token with a small
// vocabulary.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func TestEncodeBytes(t *testing.T) {
	t.Parallel()

	const bc, ab, aa, end = 256, 257, 258, 259

	v := NewByteVocab(t, "bc", "ab", "aa", EndOfText)

	for text, want := range map[string][]int32{
		"":                  nil,
		"ab":                {ab},
		"abc":               {'a', bc},
		"abab":              {ab, ab},
		"aaaaa":             {aa, aa, 'a'},
		"\xff":              {0xff},
		"ab" + EndOfText:    {ab, end},
		EndOfText + "<|end": {end, '<', '|', 'e', 'n', 'd'},
	} {
		got, err := v.Encode(text)
		if err != nil || !slices.Equal(got, want) {
			t.Errorf("%q: got %v (%v), want %v", text, got, err, want)
		}

		if back := v.Decode(got); back != text {
			t.Errorf("%q: Decode gives %q", text, back)
		}
	}

	small, err := NewVocab(KindBytes, [][]byte{[]byte("x"), []byte("y")}, nil)
	if err != nil {
		t.Fatal(err)
	}

	if _, err := small.Encode("xyz"); !errors.Is(err, ErrUnknownChar) {
		t.Errorf("a byte that is not in the vocabulary: got %v", err)
	}
}

// TestEncodeGpt2 compares with the ids of tiktoken. It needs vocab/gpt2.bin, which
// tools/export.py writes.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func TestEncodeGpt2(t *testing.T) {
	t.Parallel()

	path := filepath.Join("..", "..", "vocab", "gpt2.bin")

	v, err := LoadVocab(path)
	if errors.Is(err, os.ErrNotExist) {
		t.Skip("no vocab/gpt2.bin")
	} else if err != nil {
		t.Fatal(err)
	}

	for text, want := range map[string][]int32{
		"\n":                             {198},
		"Hello, I am a language model,":  {15496, 11, 314, 716, 257, 3303, 2746, 11},
		"antidisestablishmentarianism  ": {415, 29207, 44390, 3699, 1042, 220, 220},
		"a<|endoftext|>\nb":              {64, 50256, 198, 65},
		"I'll say it's  we'VE  \n\n ok ": {
			40, 1183, 910, 340, 338, 220, 356, 6, 6089, 220, 220, 628, 12876, 220,
		},
		"x = 1234567;\t\t// café \U0001f642": {
			87, 796, 17031, 2231, 3134, 26, 197, 197, 1003, 40304, 32485,
		},
	} {
		got, err := v.Encode(text)
		if err != nil || !slices.Equal(got, want) {
			t.Errorf("%q: got %v (%v), want %v", text, got, err, want)
		}
	}
}
