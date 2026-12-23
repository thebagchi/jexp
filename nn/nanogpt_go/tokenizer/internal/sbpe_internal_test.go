package internal

import (
	"errors"
	"math/rand/v2"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"testing"
)

// TestTrainSuper checks the tokens of stage 2 with counts that are easy to find by hand.
//
// Revisions:
//   - 2026-12-18 00:17: initial creation
func TestTrainSuper(t *testing.T) {
	t.Parallel()

	// stage1 and all are numbers of tokens without the 256 bytes.
	opt := func(stage1, all int) Options {
		return NewOptions(KindSuperBPE, ByteValues+all).WithTransition(ByteValues + stage1)
	}

	for _, c := range []struct {
		text string
		opt  Options
		want []string
	}{
		// Stage 1: "ab" 6 times, then " c" 5 times ("cd" too, but it comes after " c").
		// Stage 2 has 5 times "ab", " c", "d", ";" in a row. The shortest text is "d;".
		// Then " cd;" comes before "ab c" and "d;ab".
		{
			strings.Repeat("ab cd;", 5) + "ab", opt(2, 4),
			[]string{"ab", " c", "d;", " cd;"},
		},
		// A colon with a space after it is in no token, and a number joins no word.
		{strings.Repeat("a: 7", 5), opt(0, 4), []string{" 7", "a:"}},
	} {
		v, err := TrainWith(c.text, c.opt)
		if err != nil {
			t.Fatal(err)
		}

		if got := Texts(v.tokens[ByteValues:]); !slices.Equal(got, c.want) {
			t.Errorf("%q: got %q, want %q", c.text, got, c.want)
		}
	}
}

// TestSuperRule checks each rule of a token of stage 2 at its limit.
//
// Revisions:
//   - 2026-12-21 22:15: initial creation
func TestSuperRule(t *testing.T) {
	t.Parallel()

	rule := SuperRule{ids: map[Token]int32{
		{text: "last of stage 1", inside: false}:  9,
		{text: "first of stage 2", inside: false}: 10,
	}, first: 10}

	for text, want := range map[string]bool{
		"last of stage 1":                    false,
		"first of stage 2":                   true,
		" one two  three four":               true,
		"one two three four 5":               false,
		"a :b":                               true,
		"a: b":                               false,
		strings.Repeat("x", MaxSuperBytes):   true,
		strings.Repeat("x", MaxSuperBytes+1): false,
	} {
		if got := rule.Valid(Pair{a: 0, b: 0, inside: false}, []byte(text)); got != want {
			t.Errorf("%.30q: got %v, want %v", text, got, want)
		}
	}
}

// TestTransition checks the two ends: a transition at the size gives the tokens of KindBytes,
// and a transition out of the range gives an error.
//
// Revisions:
//   - 2026-12-18 00:17: initial creation
//   - 2026-12-19 10:31: quantized matrices, Q1_0, SWAR decoders, var blocks
func TestTransition(t *testing.T) {
	t.Parallel()

	const size = 500

	var (
		text = ReadReadme(t)
		opt  = NewOptions(KindSuperBPE, size)
	)

	got, err := TrainWith(text, opt.WithTransition(size))
	if err != nil {
		t.Fatal(err)
	}

	want, err := Train(KindBytes, text, size)
	if err != nil {
		t.Fatal(err)
	}

	if !slices.Equal(Texts(got.tokens), Texts(want.tokens)) {
		t.Error("the tokens are not those of KindBytes")
	}

	a, errA := got.Encode(text)
	b, errB := want.Encode(text)

	if errA != nil || errB != nil || !slices.Equal(a, b) {
		t.Errorf("the encoders give different ids (%v, %v)", errA, errB)
	}

	for _, n := range []int{ByteValues - 1, size + 1} {
		if _, err := TrainWith(text, opt.WithTransition(n)); !errors.Is(err, ErrTrain) {
			t.Errorf("transition %d: got %v, want %v", n, err, ErrTrain)
		}
	}
}

// Digits are the ASCII digits.
//
// Revisions:
//   - 2026-12-18 00:17: initial creation
const (
	Digits = "0123456789"
)

// IsSuperword tells if a text obeys the rules of stage 2. A token can be one number with the
// space before it, but not a number with other text.
//
// Revisions:
//   - 2026-12-18 00:17: initial creation
func IsSuperword(tok string) bool {
	number := strings.Trim(strings.TrimPrefix(tok, " "), Digits) == ""

	return CountSpaced(tok) <= MaxWords && !strings.Contains(tok, ColonSpace) &&
		(number || !strings.ContainsAny(tok, Digits))
}

// TestSuperwords checks the rules for all tokens of stage 2 on readme.txt.
//
// Revisions:
//   - 2026-12-18 00:17: initial creation
//   - 2026-12-22 09:57: a fixed text for the tokenizer benchmarks
func TestSuperwords(t *testing.T) {
	t.Parallel()

	const size = 1000

	v, err := Train(KindSuperBPE, ReadReadme(t), size)
	if err != nil {
		t.Fatal(err)
	}

	first, more := FirstSuperword(v.values), 0

	for id, tok := range Texts(v.tokens) {
		if (v.values[id] == Superword) != (id >= first) {
			t.Fatalf("token %d: the tokens of stage 2 are not at the end", id)
		}

		if id < first {
			continue
		}

		if !IsSuperword(tok) {
			t.Errorf("bad token of stage 2: %q", tok)
		}

		if CountSpaced(tok) > 1 {
			more++
		}
	}

	if first != DefaultTransition(size) || more == 0 {
		t.Errorf("stage 2 starts at %d; %d tokens with more than one word", first, more)
	}
}

// TestSuperCuts compares the encoder with a slow one that searches each full part between two
// numbers for the pair with the lowest rank.
//
// Revisions:
//   - 2026-12-18 00:17: initial creation
//   - 2026-12-19 10:31: quantized matrices, Q1_0, SWAR decoders, var blocks
func TestSuperCuts(t *testing.T) {
	t.Parallel()

	const random = 300

	var (
		readme = ReadReadme(t)
		rng    = rand.New(rand.NewPCG(1, 2))
		words  = strings.SplitAfter(readme, " ")
	)

	texts := make([]string, 0, random)
	texts = append(texts, readme, strings.Repeat("the ", 300), strings.Repeat(" ", 300))

	for range random {
		var b strings.Builder
		for range rng.IntN(60) {
			b.WriteString(words[rng.IntN(len(words))])
		}

		texts = append(texts, b.String())
	}

	for _, stage1 := range []int{ByteValues, 400, 700} {
		v, err := TrainWith(readme, NewOptions(KindSuperBPE, 900).WithTransition(stage1))
		if err != nil {
			t.Fatal(err)
		}

		p, err := NewSuperBPE(v)
		if err != nil {
			t.Fatal(err)
		}

		for _, text := range texts {
			got, errA := v.Encode(text)
			want, errB := EncodeSlow(p, text)

			if errA != nil || errB != nil || !slices.Equal(got, want) {
				t.Fatalf("stage 1 with %d, %.60q: the ids are different (%v, %v)",
					stage1, text, errA, errB)
			}
		}
	}
}

// EncodeSlow does stage 2 without the cuts of NearEntries.
//
// Revisions:
//   - 2026-12-18 00:17: initial creation
func EncodeSlow(p *SuperBPE, text string) ([]int32, error) {
	e := p.NewEncoder(nil)
	if err := e.AddWords(text); err != nil {
		return nil, err
	}

	start := 0

	for _, cut := range append(e.cuts, len(e.words.out)) {
		if cut > start {
			e.super.ids = slices.Clone(e.words.out[start:cut])
			e.super.JoinPairs()
		}

		start = cut
	}

	return e.super.out, nil
}

// ReadReadme gives the text of testdata/readme.txt: a copy of README.md that does not change.
// The results of the benchmarks depend on this text, thus an edit needs a new baseline.
//
// Revisions:
//   - 2026-12-18 00:17: initial creation
//   - 2026-12-19 21:41: a benchmark for each function, convention check
//   - 2026-12-22 09:57: a fixed text for the tokenizer benchmarks
func ReadReadme(tb testing.TB) string {
	tb.Helper()

	raw, err := os.ReadFile(filepath.Join("..", "..", "testdata", "readme.txt"))
	if err != nil {
		tb.Fatal(err)
	}

	return string(raw)
}
