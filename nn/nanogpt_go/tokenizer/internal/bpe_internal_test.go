package internal

import (
	"errors"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"testing"

	"github.com/thebagchi/jexp/nn/nanogpt_go/simd/algo"
)

// NewByteVocab makes a byte vocabulary: the 256 bytes, and then the tokens.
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

// SplitText gives the pieces of a text.
func SplitText(s *Splitter, text string) []string {
	var pieces []string

	s.Reset(text)

	for at := 0; at < len(text); {
		end := s.Next(at)
		pieces = append(pieces, text[at:end])
		at = end
	}

	return pieces
}

// TestSplit splits texts as the split pattern of GPT-2 does, with each kernel set and at
// each position in a block of the masks.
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
