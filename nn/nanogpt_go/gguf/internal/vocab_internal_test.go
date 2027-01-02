package internal

import (
	"bytes"
	"encoding/binary"
	"errors"
	"os"
	"path/filepath"
	"slices"
	"testing"

	"github.com/thebagchi/jexp/nn/nanogpt_go/tokenizer"
)

// SmallKeys gives a file with the keys of SmallVocab, 2 padding tokens and some numbers.
//
// Revisions:
//   - 2026-12-21 06:37: initial creation
//   - 2027-01-02 12:58: tb for the fuzz tests
func SmallKeys(tb testing.TB) *Builder {
	tb.Helper()

	var (
		b     = NewBuilder()
		vocab = SmallVocab(tb)
	)

	SetVocabKeys(b, vocab, vocab.Size()+2)
	b.Set("a.floats", []float32{1, 2, 3})
	b.Set("a.uint32s", []uint32{1, 2, 3})
	b.Set("a.int64s", []int64{1, 2, 3})

	return b
}

// EncodeKeys gives the bytes of a file.
//
// Revisions:
//   - 2026-12-21 06:37: initial creation
//   - 2027-01-02 12:58: tb for the fuzz tests
func EncodeKeys(tb testing.TB, b *Builder) []byte {
	tb.Helper()

	var out bytes.Buffer
	if err := b.Encode(&out); err != nil {
		tb.Fatal(err)
	}

	return out.Bytes()
}

// OpenBytes opens a file with the content data.
//
// Revisions:
//   - 2026-12-21 06:37: initial creation
//   - 2027-01-02 12:58: tb for the fuzz tests
func OpenBytes(tb testing.TB, data []byte) (*File, error) {
	tb.Helper()

	path := filepath.Join(tb.TempDir(), "test.gguf")
	if err := os.WriteFile(path, data, FileMode); err != nil {
		tb.Fatal(err)
	}

	g, err := Open(path)
	if err == nil {
		tb.Cleanup(func() {
			_ = g.Close()
		})
	}

	return g, err
}

// SlowMerges gives the merge rules with a search for each cut of each token in a map.
//
// Revisions:
//   - 2026-12-21 06:37: initial creation
func SlowMerges(vocab *tokenizer.Vocab) []string {
	var (
		runes  = ByteRunes()
		names  = map[string]string{}
		merges = []string{}
	)

	for id := range vocab.Size() {
		tok, _ := vocab.Token(id) // id is in the vocabulary
		names[string(tok)] = string(AppendUnicode(nil, &runes, tok))
	}

	for id := range vocab.Size() {
		text, _ := vocab.Token(id) // id is in the vocabulary
		tok := string(text)

		for cut := 1; cut < len(tok) && tok != EndOfText; cut++ {
			left, isLeft := names[tok[:cut]]
			right, isRight := names[tok[cut:]]

			if isLeft && isRight {
				merges = append(merges, left+" "+right)
			}
		}
	}

	return merges
}

// TestMerges compares the merge rules of the file with SlowMerges. The vocabulary also has
// <|endoftext|> and tokens that make it, for which there must be no rule.
//
// Revisions:
//   - 2026-12-21 06:37: initial creation
func TestMerges(t *testing.T) {
	t.Parallel()

	var (
		small  = SmallVocab(t)
		tokens = make([][]byte, 0, small.Size())
	)

	for id := range small.Size() {
		tok, _ := small.Token(id) // id is in the vocabulary
		tokens = append(tokens, tok)
	}

	for _, text := range []string{
		"<|end",
		"oftext|>",
		EndOfText,
		"a token of more than 16",
		" bytes",
		"a token of more than 16 bytes",
	} {
		tokens = append(tokens, []byte(text))
	}

	vocab, err := tokenizer.NewVocab(tokenizer.KindBytes, tokens)
	if err != nil {
		t.Fatal(err)
	}

	names, _ := TokenList(vocab, vocab.Size())
	got, want := Merges(vocab, names), SlowMerges(vocab)

	if len(want) == 0 || !slices.Equal(got, want) {
		t.Errorf("%d merge rules, want %d: %q, want %q", len(got), len(want), got, want)
	}

	if last := got[len(got)-1]; last != "aĠtokenĠofĠmoreĠthanĠ16 Ġbytes" {
		t.Errorf("last merge rule: %q", last)
	}
}

// TestShortFile opens a file that stops after each number of bytes: the result must be an
// error, until the file has all keys.
//
// Revisions:
//   - 2026-12-21 06:37: initial creation
func TestShortFile(t *testing.T) {
	t.Parallel()

	b := NewBuilder()
	b.Set("a.strings", []string{"x", "", "yz"})
	b.Set("a.string", "text")
	b.Set("a.bytes", []uint8{1, 2, 3})
	b.Set("a.int32s", []int32{1, 2, 3})
	b.Set("a.int64s", []int64{1, 2, 3})

	var (
		data = EncodeKeys(t, b)
		last = bytes.LastIndex(data, []byte{3, 0, 0, 0, 0, 0, 0, 0}) + LengthBytes
	)

	for n := range last {
		if _, err := OpenBytes(t, data[:n]); !errors.Is(err, ErrFormat) {
			t.Errorf("%d of %d bytes: %v, want ErrFormat", n, last, err)
		}
	}

	if _, err := OpenBytes(t, data[:last]); err != nil {
		t.Errorf("all %d bytes: %v", last, err)
	}
}

// TestLargeCount opens files with an array or a string that is larger than the file. Open
// must give an error before it asks for the memory.
//
// Revisions:
//   - 2026-12-21 06:37: initial creation
func TestLargeCount(t *testing.T) {
	t.Parallel()

	for name, value := range map[string]any{
		"strings": []string{"x", "yz"},
		"bytes":   []uint8{1, 2, 3},
		"int32s":  []int32{1, 2, 3},
		"int64s":  []int64{1, 2, 3},
		"string":  "text",
	} {
		b := NewBuilder()
		b.Set(name, value)

		var (
			data = EncodeKeys(t, b)
			at   = bytes.Index(data, []byte(name)) + len(name) + 4
		)

		if name != "string" {
			at += 4 // the type of the elements
		}

		for _, n := range []uint64{1 << 20, 1 << 40, 1 << 61, 1<<64 - 1} {
			binary.LittleEndian.PutUint64(data[at:], n)

			if _, err := OpenBytes(t, data); !errors.Is(err, ErrFormat) {
				t.Errorf("%s: count %d: %v, want ErrFormat", name, n, err)
			}
		}
	}
}

// TestMergeOrder changes the merge rules of a file: only rules in the order of the token
// ids, for tokens that are in the file, make a vocabulary.
//
// Revisions:
//   - 2026-12-21 06:37: initial creation
func TestMergeOrder(t *testing.T) {
	t.Parallel()

	names := []string{"a", "b", "c", "ab", "bc", "abc"}

	for _, c := range []struct {
		name   string
		merges []string
		ok     bool
	}{
		{"no rules", nil, true},
		{"all rules", []string{"a b", "b c", "a bc", "ab c"}, true},
		{"some rules", []string{"a b", "ab c"}, true},
		{"wrong order", []string{"b c", "a b"}, false},
		{"last before", []string{"ab c", "b c"}, false},
		{"unknown token", []string{"a b", "a c"}, false},
		{"no space", []string{"ab"}, false},
		{"parts overlap", []string{"ab bc"}, false},
	} {
		b := NewBuilder()
		b.Set(KeyMerges, c.merges)

		g, err := OpenBytes(t, EncodeKeys(t, b))
		if err != nil {
			t.Fatal(err)
		}

		if err := CheckMergeOrder(g, names); (err == nil) != c.ok {
			t.Errorf("%s: %v", c.name, err)
		}
	}
}

// TestTokenBytes reads the tokens of a file, with unused tokens at the end.
//
// Revisions:
//   - 2026-12-21 06:37: initial creation
func TestTokenBytes(t *testing.T) {
	t.Parallel()

	var (
		b     = SmallKeys(t)
		vocab = SmallVocab(t)
	)

	g, err := OpenBytes(t, EncodeKeys(t, b))
	if err != nil {
		t.Fatal(err)
	}

	names, _ := g.Strings(KeyTokens)

	got, err := TokenBytes(g, names)
	if err != nil || len(got) != vocab.Size()+2 {
		t.Fatalf("%d tokens: %v", len(got), err)
	}

	for id, tok := range got {
		want, ok := vocab.Token(id)

		switch {
		case !ok && tok != nil:
			t.Errorf("unused token %d: %q", id, tok)
		case ok && (!bytes.Equal(tok, want) || cap(tok) != len(tok)):
			t.Errorf("token %d: %q, want %q", id, tok, want)
		}
	}
}

// TestBadNames gives TokenBytes tokens with a character that is not in the byte-to-unicode
// form.
//
// Revisions:
//   - 2026-12-21 06:37: initial creation
func TestBadNames(t *testing.T) {
	t.Parallel()

	g, err := OpenBytes(t, EncodeKeys(t, NewBuilder()))
	if err != nil {
		t.Fatal(err)
	}

	for _, name := range []string{"a b", "\u00ad", "\u0144", "\u4e2d", "\xff"} {
		if _, err := TokenBytes(g, []string{name}); !errors.Is(err, ErrModel) {
			t.Errorf("%q: %v, want ErrModel", name, err)
		}
	}
}
