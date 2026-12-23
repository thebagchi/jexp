package internal

import (
	"maps"
	"math/rand/v2"
	"strings"
	"testing"

	"github.com/thebagchi/jexp/nn/nanogpt_go/simd/algo"
)

// SlowCounts gives the counts of all valid texts in the words that have only known characters,
// with a map of all texts.
//
// Revisions:
//   - 2026-12-20 22:14: initial creation
func SlowCounts(words []Word, known []string) map[string]int {
	var (
		counts  = map[string]int{}
		scripts = NewScripts()
		chars   = map[string]bool{}
	)

	for _, text := range known {
		chars[text] = true
	}

	for _, w := range words {
		for at := range w.text {
			for end := at; end < len(w.text); {
				char := FirstChar(w.text[end:])
				end += len(char)

				if !chars[char] {
					break
				}

				if text := w.text[at:end]; scripts.Valid(text) {
					counts[text] += w.count
				}
			}
		}
	}

	return counts
}

// TestTextCounts compares the counts with SlowCounts: for the words of readme.txt, and for
// random words with more than one script, white space, unknown characters and bytes that are
// not UTF-8.
//
// Revisions:
//   - 2026-12-20 22:14: initial creation
//   - 2026-12-21 22:50: train the unigram tokenizer on several cores
//   - 2026-12-22 09:57: a fixed text for the tokenizer benchmarks
func TestTextCounts(t *testing.T) {
	t.Parallel()

	var (
		rng   = rand.New(rand.NewPCG(5, 6))
		parts = []string{
			"a", "a", "b", " ", "\t", "1", "!", "\u03b1", "\u65e5", "\u3042", "\u30fc",
			"\u00a0", "\u00e9", "\xff", "\xe2\x82", "\ufffd", "\U0001f642",
		}
		random = make([]Word, 2000)
		known  = BaseTokens(nil, ByteValues)
		split  = NewSplitter(algo.AllKernels()[0], RuleWords, nil)
	)

	known = append(known, "\u03b1", "\u65e5", "\u3042", "\u30fc", "\u00a0")

	for n := range random {
		var text strings.Builder
		for range 1 + rng.IntN(2*MaxChars) {
			// The first words have few different characters: long texts are valid.
			text.WriteString(parts[rng.IntN(min(len(parts), 2+n/100))])
		}

		random[n] = Word{text: text.String(), count: 1 + rng.IntN(3)}
	}

	for name, words := range map[string][]Word{
		"readme": CountWords(split, ReadReadme(t)),
		"random": random,
	} {
		var (
			parts = 3
			got   = map[string]int{}
			nodes = 0
		)

		// Each of the parts has other texts.
		for part := range parts {
			counts := NewTextCounts(known, part, parts)
			for _, w := range words {
				counts.Add(w)
			}

			for node, text := range counts.texts[1:] {
				got[text] = counts.counts[node+1]
				nodes++
			}
		}

		if want := SlowCounts(words, known); !maps.Equal(got, want) {
			t.Errorf("%s: got %d texts, want other %d", name, len(got), len(want))
		}

		if len(got) != nodes {
			t.Errorf("%s: a text has two nodes", name)
		}
	}
}
