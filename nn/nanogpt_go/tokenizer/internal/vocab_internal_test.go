package internal

import (
	"bytes"
	"encoding/binary"
	"errors"
	"io"
	"slices"
	"testing"
)

// TestTokenBytes checks the bytes of each token, and 0 for <|endoftext|>.
//
// Revisions:
//   - 2026-12-18 17:32: initial creation
//   - 2026-12-19 10:31: quantized matrices, Q1_0, SWAR decoders, var blocks
func TestTokenBytes(t *testing.T) {
	t.Parallel()

	v, err := Train(KindChars, "aé", 0)
	if err != nil {
		t.Fatal(err)
	}

	v.tokens = append(v.tokens, []byte(EndOfText), []byte("abc"))

	var (
		got  = v.TokenBytes()
		want = make([]int, 0, len(v.tokens))
	)

	for _, tok := range v.tokens[:len(v.tokens)-2] {
		want = append(want, len(tok))
	}

	want = append(want, 0, 3)
	if !slices.Equal(got, want) {
		t.Errorf("got %v, want %v", got, want)
	}

	if slices.Max(got[:len(got)-2]) != 2 { // é is 2 bytes
		t.Errorf("got %v, want a token of 2 bytes", got)
	}
}

// OldCharsAppend is Chars.Append before the ASCII table: a map lookup for each character.
//
// Revisions:
//   - 2026-12-20 20:26: initial creation
func OldCharsAppend(index map[string]int32, text string) ([]int32, error) {
	var ids []int32

	for _, r := range text {
		id, ok := index[string(r)]
		if !ok {
			return nil, ErrUnknownChar
		}

		ids = append(ids, id)
	}

	return ids, nil
}

// TestCharsAppend checks that Chars.Append gives the ids of a map lookup for each character,
// also for the bytes that are not UTF-8 and for the unknown characters.
//
// Revisions:
//   - 2026-12-20 20:26: initial creation
func TestCharsAppend(t *testing.T) {
	t.Parallel()

	tokens := [][]byte{
		[]byte("a"),
		[]byte("\n"),
		[]byte("é"),
		[]byte("\u65e5"),
		[]byte("\uFFFD"),
		[]byte(" "),
		[]byte("a"),
	}

	with, err := NewVocab(KindChars, tokens, nil)
	if err != nil {
		t.Fatal(err)
	}

	without, err := NewVocab(KindChars, slices.Delete(slices.Clone(tokens), 4, 5), nil)
	if err != nil {
		t.Fatal(err)
	}

	texts := []string{
		"",
		"a\n a",
		"é\u65e5 a",
		"a\xffé",
		"\xe6\x97",
		"\uFFFD",
		"b",
		"aé\x80z",
	}

	for _, v := range []*Vocab{with, without} {
		for _, text := range texts {
			CheckChars(t, v, text)
		}
	}
}

// CheckChars compares Chars.Append with OldCharsAppend for one text.
//
// Revisions:
//   - 2026-12-20 20:26: initial creation
func CheckChars(t *testing.T, v *Vocab, text string) {
	t.Helper()

	var (
		got, gotErr   = v.Encode(text)
		want, wantErr = OldCharsAppend(v.index, text)
	)

	var (
		same  = (gotErr != nil) == (wantErr != nil)
		known = gotErr == nil || errors.Is(gotErr, ErrUnknownChar)
	)

	if !same || !known {
		t.Errorf("%q: got the error %v, want %v", text, gotErr, wantErr)

		return
	}

	if !slices.Equal(got, want) {
		t.Errorf("%q: got %v, want %v", text, got, want)
	}
}

// TestDecode checks the text of a token sequence, and that the ids that are not in the
// vocabulary give no text.
//
// Revisions:
//   - 2026-12-20 20:26: initial creation
//   - 2026-12-22 00:51: decode tokens of one byte faster
func TestDecode(t *testing.T) {
	t.Parallel()

	v := NewTokens(KindBytes, [][]byte{
		[]byte("a"), []byte("é"), []byte("\xff"), {}, []byte(" the "),
	}, nil)

	tests := []struct {
		ids  []int32
		want string
	}{
		{ids: nil, want: ""},
		{ids: []int32{0, 1, 0}, want: "aéa"},
		{ids: []int32{2, 1}, want: "\xffé"},
		{ids: []int32{-1, 0, 5, 1, 50303}, want: "aé"},
		{ids: []int32{-1, 5}, want: ""},
		{ids: []int32{3}, want: ""},
		{ids: []int32{4, 0, 3, 4, 2}, want: " the a the \xff"},
	}

	for _, test := range tests {
		if got := v.Decode(test.ids); got != test.want {
			t.Errorf("%v: got %q, want %q", test.ids, got, test.want)
		}
	}
}

// FileVocab gives a small vocabulary of a kind with values: the 256 bytes, an empty token and
// a token of two bytes.
//
// Revisions:
//   - 2026-12-20 20:26: initial creation
func FileVocab(t *testing.T) *Vocab {
	t.Helper()

	tokens := make([][]byte, 0, ByteValues)
	for c := range ByteValues {
		tokens = append(tokens, []byte{byte(c)})
	}

	tokens = append(tokens, []byte{}, []byte("ab"))

	values := make([]float32, len(tokens))
	for i := range values {
		values[i] = -float32(i) / 2
	}

	v, err := NewVocab(KindUnigram, tokens, values)
	if err != nil {
		t.Fatal(err)
	}

	return v
}

// OldVocabBytes is Vocab.Bytes with one binary.Write for each value, as the format says.
//
// Revisions:
//   - 2026-12-20 20:26: initial creation
func OldVocabBytes(t *testing.T, v *Vocab) []byte {
	t.Helper()

	var (
		b     bytes.Buffer
		parts = make([]any, 0, VocabHeaderLen+2*len(v.tokens)+1)
	)

	parts = append(
		parts,
		int32(VocabMagic),
		int32(VocabVersion),
		int32(v.kind),
		int32(len(v.tokens)), //nolint:gosec // a small vocabulary
	)

	for _, tok := range v.tokens {
		parts = append(parts, uint16(len(tok)), tok) //nolint:gosec // short
	}

	for _, x := range append(parts, v.values) {
		if err := binary.Write(&b, binary.LittleEndian, x); err != nil {
			t.Fatal(err)
		}
	}

	return b.Bytes()
}

// TestVocabBytes checks the content of a vocabulary file, and that ParseVocab gives the same
// vocabulary again, also after a change of the content.
//
// Revisions:
//   - 2026-12-20 20:26: initial creation
func TestVocabBytes(t *testing.T) {
	t.Parallel()

	var (
		v    = FileVocab(t)
		data = v.Bytes()
	)

	if want := OldVocabBytes(t, v); !bytes.Equal(data, want) {
		t.Fatalf("got %d bytes, want other %d bytes", len(data), len(want))
	}

	got, err := ParseVocab(data)
	if err != nil {
		t.Fatal(err)
	}

	clear(data)

	_ = append(got.Token(0), 'x') // must not change token 1

	if !slices.EqualFunc(got.tokens, v.tokens, bytes.Equal) {
		t.Error("the tokens are different")
	}

	if !slices.Equal(got.values, v.values) || got.kind != v.kind {
		t.Error("the values or the kind are different")
	}
}

// TestParseVocabErrors checks that each file that is too short gives an error, and a file
// with a wrong header or with a very large count too.
//
// Revisions:
//   - 2026-12-20 20:26: initial creation
func TestParseVocabErrors(t *testing.T) {
	t.Parallel()

	data := FileVocab(t).Bytes()

	for n := range data {
		if _, err := ParseVocab(data[:n]); !errors.Is(err, io.ErrUnexpectedEOF) {
			t.Errorf("%d bytes: got the error %v", n, err)
		}
	}

	large := slices.Clone(data)
	copy(large[12:], []byte{0xff, 0xff, 0xff, 0x7f})

	if _, err := ParseVocab(large); !errors.Is(err, io.ErrUnexpectedEOF) {
		t.Errorf("a large count: got the error %v", err)
	}

	for _, at := range []int{0, 4, 15} { // the magic, the version, the sign of the count
		wrong := slices.Clone(data)
		wrong[at] ^= 0x80

		if _, err := ParseVocab(wrong); !errors.Is(err, ErrVocabFile) {
			t.Errorf("a wrong byte %d: got the error %v", at, err)
		}
	}
}
