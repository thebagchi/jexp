package internal

import (
	"math/rand/v2"
	"slices"
	"strings"
	"testing"
	"unicode"

	"github.com/thebagchi/jexp/nn/nanogpt_go/simd/algo"
)

// ModernRules gives the rules that are forms of the pattern of GPT-4.
func ModernRules() []Rule {
	return []Rule{RuleGPT4, RuleQwen2, RuleQwen35}
}

// TestSplitModern splits texts as the pattern of GPT-4 does, with each kernel set and at each
// position in a block of the masks.
func TestSplitModern(t *testing.T) {
	t.Parallel()

	for _, want := range [][]string{
		{"Hello", ",", " world", "!"},
		{"(a", "!!", "b", " !", "c", "\td", "  ", "\te"},
		{"I", "'LL", " say", "'S", "'he", " '", "s", "'ſ", "x"},
		{"x", "123", "456", "7", " ", "89", ".", "١٢٣", "٤", "a"},
		{"a", ".\n\n", "b", ".\r\n", " c", " \n \n", " ", " d", "\n", " e"},
		{"a", "\n\n", "  ", " ", "1", "!\n", "b", " \n", "!"},
		{"a", "\U0001f642b", " \U0001f642", "c", "\U0001f642\U0001f642", "d"},
		{"—a", " ", "　b", " ", "!"},
	} {
		for _, k := range algo.AllKernels() {
			s := NewSplitter(k, RuleGPT4, LazyClasses())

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

// TestSplitRandom compares the splitter with SlowSplit on random texts.
func TestSplitRandom(t *testing.T) {
	t.Parallel()

	const texts, longest = 20000, 100

	var (
		parts = []string{
			"a", "B", "s", "ll", "'", "'s", "'RE", "ſ", "1", "23", "٤", "½",
			"!", ".", " ", " ", "  ", "\n", "\r\n", "\t", " ", " ", "́",
			"—", "é", "ก", "\U0001f642", "�",
		}
		rng = rand.New(rand.NewPCG(3, 4))
	)

	for _, rule := range ModernRules() {
		s := NewSplitter(algo.AllKernels()[0], rule, LazyClasses())

		for range texts {
			var b strings.Builder
			for range rng.IntN(longest) {
				b.WriteString(parts[rng.IntN(len(parts))])
			}

			got, want := SplitText(s, b.String()), SlowSplit(b.String(), rule)
			if !slices.Equal(got, want) {
				t.Fatalf("rule %d: got %q, want %q", rule, got, want)
			}
		}
	}
}

// SlowSplit gives the pieces of a text. It tries the parts of the pattern one after the
// other, as a program for regular expressions does.
func SlowSplit(text string, rule Rule) []string {
	var pieces []string

	for rest := []rune(text); len(rest) > 0; {
		n := 0
		for _, part := range []func([]rune, Rule) int{
			SlowContraction, SlowWord, SlowNumber, SlowOther, SlowSpace,
		} {
			if n = part(rest, rule); n > 0 {
				break
			}
		}

		pieces = append(pieces, string(rest[:n]))
		rest = rest[n:]
	}

	return pieces
}

// Run gives the number of characters at the start of text that are in a class.
func Run(text []rune, in func(rune) bool) int {
	for n, r := range text {
		if !in(r) {
			return n
		}
	}

	return len(text)
}

// SlowLetter tells if a character is a letter for a rule.
func SlowLetter(r rune, rule Rule) bool {
	return unicode.IsLetter(r) || rule == RuleQwen35 && unicode.IsMark(r)
}

// IsLine tells if a character is a new line character.
func IsLine(r rune) bool {
	return r == '\n' || r == '\r'
}

// SlowContraction is (?i:'s|'t|'re|'ve|'m|'ll|'d).
func SlowContraction(text []rune, _ Rule) int {
	for _, c := range []string{"'s", "'t", "'re", "'ve", "'m", "'ll", "'d"} {
		if len(text) >= len(c) && strings.EqualFold(string(text[:len(c)]), c) {
			return len(c)
		}
	}

	return 0
}

// SlowWord is [^\r\n\p{L}\p{N}]?\p{L}+.
func SlowWord(text []rune, rule Rule) int {
	letter := func(r rune) bool {
		return SlowLetter(r, rule)
	}

	if r := text[0]; !IsLine(r) && !letter(r) && !unicode.IsNumber(r) {
		if n := Run(text[1:], letter); n > 0 {
			return n + 1
		}
	}

	return Run(text, letter)
}

// SlowNumber is \p{N}{1,3} or \p{N}.
func SlowNumber(text []rune, rule Rule) int {
	return min(Run(text, unicode.IsNumber), rule.Digits())
}

// SlowOther is ?[^\s\p{L}\p{N}]+[\r\n]*, with a space at the start.
func SlowOther(text []rune, rule Rule) int {
	at := 0
	if text[0] == ' ' {
		at = 1
	}

	n := Run(text[at:], func(r rune) bool {
		return !unicode.IsSpace(r) && !SlowLetter(r, rule) && !unicode.IsNumber(r)
	})
	if n == 0 {
		return 0
	}

	return at + n + Run(text[at+n:], IsLine)
}

// SlowSpace is \s*[\r\n]+|\s+(?!\S)|\s+.
func SlowSpace(text []rune, _ Rule) int {
	n := Run(text, unicode.IsSpace)

	for i := n; i > 0; i-- {
		if IsLine(text[i-1]) {
			return i
		}
	}

	if n < len(text) && n > 1 {
		return n - 1
	}

	return n
}
