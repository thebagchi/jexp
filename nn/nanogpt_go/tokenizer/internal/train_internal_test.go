package internal

import (
	"math"
	"math/rand/v2"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"testing"
)

// Kinds are the kinds that Train makes with a size.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
//   - 2026-12-18 00:17: Add SuperBPE and the GPT-4 and Qwen split rules
func Kinds() []Kind {
	return []Kind{
		KindBytes, KindSentenceBPE, KindUnigram, KindWordPiece, KindSuperBPE,
		KindGPT4, KindQwen2, KindQwen35,
	}
}

// TestRoundTrip trains each kind on README.md, saves and loads the vocabulary, and checks
// that Decode gives back each text: README.md, text that the training did not have, and
// random bytes.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func TestRoundTrip(t *testing.T) {
	t.Parallel()

	readme, err := os.ReadFile(filepath.Join("..", "..", "README.md"))
	if err != nil {
		t.Fatal(err)
	}

	random := make([]byte, 5000)
	_, _ = rand.NewChaCha8([32]byte{}).Read(random)

	texts := []string{
		"", " ", "\n\n  a  \n", "café \U0001f642 x ", "##a", "\x00\xff",
		string(readme), string(random),
	}

	for _, kind := range Kinds() {
		for _, size := range []int{ByteValues, 600} {
			v := TrainAndLoad(t, kind, string(readme), size)

			for _, text := range texts {
				ids, err := v.Encode(text)
				if err != nil {
					t.Fatal(err)
				}

				if got := v.Decode(ids); got != text {
					t.Errorf("kind %d: %.40q gives %.40q", kind, text, got)
				}
			}
		}
	}
}

// TrainAndLoad trains a vocabulary, saves it and loads it.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func TrainAndLoad(t *testing.T, kind Kind, text string, size int) *Vocab {
	t.Helper()

	made, err := Train(kind, text, size)
	if err != nil {
		t.Fatal(err)
	}

	path := filepath.Join(t.TempDir(), "vocab.bin")
	if err := made.Save(path); err != nil {
		t.Fatal(err)
	}

	v, err := LoadVocab(path)
	if err != nil {
		t.Fatal(err)
	}

	if v.Size() != size || v.Kind() != kind || !slices.Equal(v.values, made.values) {
		t.Errorf("kind %d: size %d, kind %d after the load", kind, v.Size(), v.Kind())
	}

	return v
}

// TestTrainJoins checks the first tokens of the pair trainers with counts that are easy to
// find by hand.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func TestTrainJoins(t *testing.T) {
	t.Parallel()

	// "ab" occurs 5 times, then " ab" 3 times and " abc" 2 times. For WordPiece, the first
	// "ab" is not for the inside of a word, and "bc" occurs 2 times after the join of "ab".
	text := strings.Repeat("abc ", 3) + "ab xab bc"

	for kind, want := range map[Kind][]string{
		KindBytes:       {"ab", " ab", " abc"},
		KindSentenceBPE: {"ab", " ab", " abc"},
		KindWordPiece:   {"ab", " ab", "bc"},
	} {
		v, err := Train(kind, text, ByteValues+len(want))
		if err != nil {
			t.Fatal(err)
		}

		if got := Texts(v.tokens[ByteValues:]); !slices.Equal(got, want) {
			t.Errorf("kind %d: got %q, want %q", kind, got, want)
		}
	}

	if _, err := Train(KindBytes, text, ByteValues-1); err == nil {
		t.Error("a size less than 256 gives no error")
	}
}

// TestRareCharacter checks that a character that is too rare for the vocabulary stays bytes:
// its bytes do not join.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func TestRareCharacter(t *testing.T) {
	t.Parallel()

	text := strings.Repeat("word ", 100000) + "\u00ae \u00ae"

	for _, kind := range []Kind{KindSentenceBPE, KindWordPiece, KindUnigram} {
		v, err := Train(kind, text, ByteValues+20)
		if err != nil {
			t.Fatal(err)
		}

		if _, ok := v.index["\u00ae"]; ok {
			t.Errorf("kind %d: the rare character is a token", kind)
		}
	}
}

// TestLattice checks that the split of a word has the highest sum of the values, against all
// splits of the word.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
//   - 2026-12-19 10:31: quantized matrices, Q1_0, SWAR decoders, var blocks
func TestLattice(t *testing.T) {
	t.Parallel()

	var (
		tokens = []string{"a", "b", "ab", "ba", "aab", "bab"}
		values = []float32{-2, -2.5, -3, -3.5, -4.75, -5.25}
	)

	trie, err := NewTrie(tokens)
	if err != nil {
		t.Fatal(err)
	}

	var best func(word string) float64

	best = func(word string) float64 {
		if word == "" {
			return 0
		}

		high := math.Inf(-1)

		for i, tok := range tokens {
			if len(tok) <= len(word) && word[:len(tok)] == tok {
				high = max(high, float64(values[i])+best(word[len(tok):]))
			}
		}

		return high
	}

	lattice := NewLattice(trie, values, -UnknownCost)

	for _, word := range []string{"a", "ab", "aab", "abab", "babaab", "aabbabaab"} {
		sum := 0.0

		var text strings.Builder

		for _, tok := range lattice.Split(word) {
			sum += float64(values[tok.id])
			text.WriteString(tokens[tok.id])
		}

		if text.String() != word || math.Abs(sum-best(word)) > SumTolerance {
			t.Errorf("%q: got %q with %v, want %v", word, text.String(),
				sum, best(word))
		}
	}
}

// SumTolerance is the largest difference between two sums of values.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
const (
	SumTolerance = 1e-5
)

// TestDigamma compares with known values: digamma(1) is minus the Euler constant.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func TestDigamma(t *testing.T) {
	t.Parallel()

	for x, want := range map[float64]float64{
		1: -0.5772156649, 0.5: -1.9635100260, 10: 2.2517525890,
	} {
		if got := Digamma(x); math.Abs(got-want) > SumTolerance {
			t.Errorf("digamma(%v): got %v, want %v", x, got, want)
		}
	}
}
