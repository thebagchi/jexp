package internal

import (
	"errors"
	"io"
	"os"
	"path/filepath"
	"reflect"
	"slices"
	"strings"
	"testing"

	"github.com/thebagchi/jexp/nn/nanogpt_go/data"
	"github.com/thebagchi/jexp/nn/nanogpt_go/internal/must"
	"github.com/thebagchi/jexp/nn/nanogpt_go/internal/progress"
	"github.com/thebagchi/jexp/nn/nanogpt_go/tokenizer"
)

// TestCompare compares the tokenizers on README.md and reads the saved files: the tokens of
// val.bin must give the end of the text.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
//
//nolint:paralleltest // Chdir
func TestCompare(t *testing.T) {
	raw, err := os.ReadFile(filepath.Join("..", "..", "README.md"))
	if err != nil {
		t.Fatal(err)
	}

	t.Chdir(t.TempDir())

	readme := string(raw)

	opt, err := ParseOptions([]string{
		"--input=x", "--vocab_size=400", "--save=readme", "--data_root=sets",
	})
	if err != nil {
		t.Fatal(err)
	}

	if want := NewOptions("x", 400).WithSave("readme", "sets"); !reflect.DeepEqual(opt, want) {
		t.Errorf("options: got %+v, want %+v", opt, want)
	}

	var out strings.Builder
	if err := Compare(t.Context(), &out, opt, readme); err != nil {
		t.Fatal(err)
	}

	for _, m := range Methods() {
		if !strings.Contains(out.String(), "\n"+m.name+" ") {
			t.Errorf("the table has no line for %s", m.name)
		}

		text := DecodeVal(t, "readme_"+m.name)
		if text == "" || !strings.HasSuffix(readme, text) {
			t.Errorf("%s: val.bin does not give the end of the text", m.name)
		}
	}
}

// DecodeVal gives the text of the val.bin file of a saved data set.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func DecodeVal(t *testing.T, name string) string {
	t.Helper()

	vocab, err := tokenizer.LoadVocab(filepath.Join(VocabDir, name+".bin"))
	if err != nil {
		t.Fatal(err)
	}

	val, err := data.OpenTokens(filepath.Join("sets", name, "val.bin"))
	if err != nil {
		t.Fatal(err)
	}

	defer func() {
		_ = val.Close()
	}()

	ids := make([]int32, val.Len())
	for i := range ids {
		ids[i] = must.Get(val.At(i)).Of(t)
	}

	return vocab.Decode(ids)
}

// TestCutText checks that the cut is not inside a character.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func TestCutText(t *testing.T) {
	t.Parallel()

	for n, want := range []string{"", "a", "a", "aé", "aéb", "aéb"} {
		if got := CutText("aéb", n); got != want {
			t.Errorf("%d bytes: got %q, want %q", n, got, want)
		}
	}
}

// TestCompareStop checks that Compare gives the cause of an ended context.
//
// Revisions:
//   - 2026-12-28 12:00: initial creation
func TestCompareStop(t *testing.T) {
	t.Parallel()

	err := Compare(must.Canceled(t), io.Discard, NewOptions("x", 400), "a text, a text")
	if !errors.Is(err, must.ErrStop) {
		t.Errorf("error %v, want must.ErrStop", err)
	}
}

// TestCompareSpecials compares the tokenizers on README.md with the special tokens of
// nanogpt_go: each vocabulary keeps its size, also the byte tokenizer (256 learned tokens),
// and an unknown family gives ErrTrain.
//
// Revisions:
//   - 2026-12-31 17:38: initial creation
func TestCompareSpecials(t *testing.T) {
	t.Parallel()

	raw, err := os.ReadFile(filepath.Join("..", "..", "README.md"))
	if err != nil {
		t.Fatal(err)
	}

	args := []string{"--input=x", "--vocab_size=400", "--specials=nanogpt_go"}

	opt, err := ParseOptions(args)
	if err != nil {
		t.Fatal(err)
	}

	want := NewOptions("x", 400).WithSpecials(tokenizer.FamilyNanogptGo)
	if !reflect.DeepEqual(opt, want) {
		t.Errorf("options: got %+v, want %+v", opt, want)
	}

	var out strings.Builder
	if err := Compare(t.Context(), &out, opt, string(raw)); err != nil {
		t.Fatal(err)
	}

	for _, line := range []string{"\nbyte           269 ", "\nbytebpe        400 "} {
		if !strings.Contains(out.String(), line) {
			t.Errorf("the table has no line %q:\n%s", line, out.String())
		}
	}

	err = Compare(t.Context(), io.Discard, opt.WithSpecials("nope"), string(raw))
	if !errors.Is(err, tokenizer.ErrTrain) {
		t.Errorf("an unknown family: %v", err)
	}
}

// TestRunLog runs the command with a writer of the log: the table must be in the log, and
// options without NewOptions must give ErrOption.
//
// Revisions:
//   - 2027-01-01 00:10: initial creation
func TestRunLog(t *testing.T) {
	t.Parallel()

	var (
		path = filepath.Join(t.TempDir(), "text.txt")
		text = strings.Repeat("a cat sat on the mat. ", 200)
		log  strings.Builder
	)

	must.OK(t, os.WriteFile(path, []byte(text), 0o600))
	must.OK(t, Run(t.Context(), NewOptions(path, 300).WithKinds("char").WithLog(&log)))

	if !strings.Contains(log.String(), Title) {
		t.Errorf("log %q has no table", log.String())
	}

	var zero Options

	if err := Run(t.Context(), zero); !errors.Is(err, ErrOption) {
		t.Errorf("Run of the zero Options: %v, want ErrOption", err)
	}
}

// TestRunProgress compares two tokenizers with a progress function: the values must be 1 and
// 2 of 2 tokenizers. A function that panics must give ErrPanic.
//
// Revisions:
//   - 2027-01-01 07:21: initial creation
func TestRunProgress(t *testing.T) {
	t.Parallel()

	var (
		text = strings.Repeat("a cat sat on the mat. ", 200)
		opt  = NewOptions("x", 300).WithKinds("char", "byte").WithLog(nil)
		got  []string
	)

	err := Compare(t.Context(), io.Discard, opt.WithProgress(func(p progress.Progress) {
		got = append(got, p.String())
	}), text)
	if err != nil {
		t.Fatal(err)
	}

	want := []string{"tokens: 1 of 2 tokenizers", "tokens: 2 of 2 tokenizers"}
	if !slices.Equal(got, want) {
		t.Errorf("got %q, want %q", got, want)
	}

	err = Compare(t.Context(), io.Discard, opt.WithProgress(func(progress.Progress) {
		panic("a bad progress function")
	}), text)
	if !errors.Is(err, progress.ErrPanic) {
		t.Errorf("panic: %v, want ErrPanic", err)
	}
}

// TestCompareKinds checks the option kinds: only the named tokenizers, in the order of
// Methods, and ErrOption for an unknown name.
//
// Revisions:
//   - 2026-12-31 23:46: initial creation
func TestCompareKinds(t *testing.T) {
	t.Parallel()

	opt, err := ParseOptions([]string{"--input=x", "--vocab_size=300", "--kinds=gpt4bpe,char"})
	if err != nil {
		t.Fatal(err)
	}

	want := NewOptions("x", 300).WithKinds("gpt4bpe", "char")
	if !reflect.DeepEqual(opt, want) {
		t.Errorf("options: got %+v, want %+v", opt, want)
	}

	var (
		out  strings.Builder
		text = strings.Repeat("a cat sat on the mat. ", 200)
	)

	if err := Compare(t.Context(), &out, opt, text); err != nil {
		t.Fatal(err)
	}

	var (
		_, table, _ = strings.Cut(out.String(), Title)
		names       []string
	)

	for line := range strings.Lines(table) {
		if name, _, ok := strings.Cut(line, " "); ok {
			names = append(names, name)
		}
	}

	if want := []string{"char", "gpt4bpe"}; !slices.Equal(names, want) {
		t.Errorf("tokenizers %v, want %v:\n%s", names, want, out.String())
	}

	if err := Validate(new(opt.WithKinds("bytebpe", "nope"))); !errors.Is(err, ErrOption) {
		t.Errorf("an unknown name: %v, want ErrOption", err)
	}
}
