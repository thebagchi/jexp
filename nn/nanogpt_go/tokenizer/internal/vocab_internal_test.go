package internal

import (
	"bytes"
	"encoding/binary"
	"errors"
	"io"
	"slices"
	"testing"

	"github.com/thebagchi/jexp/nn/nanogpt_go/internal/must"
)

// TestTokenBytes checks the bytes of each token, and 0 for <|endoftext|>.
//
// Revisions:
//   - 2026-12-18 17:32: initial creation
//   - 2026-12-19 10:31: quantized matrices, Q1_0, SWAR decoders, var blocks
//   - 2026-12-31 16:04: the special tokens of version 1 again after the change of the tokens
func TestTokenBytes(t *testing.T) {
	t.Parallel()

	v, err := Train(KindChars, "aé", 0)
	if err != nil {
		t.Fatal(err)
	}

	v.tokens = append(v.tokens, []byte(EndOfText), []byte("abc"))
	v.special = must.Get(NewSpecialSet(v.tokens, V1Specials(v.tokens))).Of(t)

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
//   - 2026-12-31 22:45: a token of more than SlotBytes bytes; the kind KindChars (DecodeChars)
func TestDecode(t *testing.T) {
	t.Parallel()

	const long = "a token of 23 bytes...."

	tokens := [][]byte{
		[]byte("a"), []byte("é"), []byte("\xff"), {}, []byte(" the "), []byte(long),
	}

	tests := []struct {
		ids  []int32
		want string
	}{
		{ids: nil, want: ""},
		{ids: []int32{0, 1, 0}, want: "aéa"},
		{ids: []int32{2, 1}, want: "\xffé"},
		{ids: []int32{-1, 0, 6, 1, 50303}, want: "aé"},
		{ids: []int32{-1, 6}, want: ""},
		{ids: []int32{3}, want: ""},
		{ids: []int32{4, 0, 3, 4, 2}, want: " the a the \xff"},
		{ids: []int32{5, 1, 5, 6, 2}, want: long + "é" + long + "\xff"},
	}

	for _, kind := range []Kind{KindBytes, KindChars} {
		v := NewTokens(kind, tokens, nil)

		for _, test := range tests {
			if got := v.Decode(test.ids); got != test.want {
				t.Errorf("kind %d, %v: got %q, want %q",
					kind, test.ids, got, test.want)
			}
		}
	}
}

// FileVocab gives a small vocabulary of a kind with values: the 256 bytes, an empty token and
// a token of two bytes.
//
// Revisions:
//   - 2026-12-20 20:26: initial creation
//   - 2027-01-02 12:58: tb for the fuzz tests
func FileVocab(tb testing.TB) *Vocab {
	tb.Helper()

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
		tb.Fatal(err)
	}

	return v
}

// OldVocabBytes is Vocab.Bytes of version 1 (no special tokens other than <|endoftext|>)
// with one binary.Write for each value, as the format says.
//
// Revisions:
//   - 2026-12-20 20:26: initial creation
//   - 2026-12-31 16:04: version 1
func OldVocabBytes(t *testing.T, v *Vocab) []byte {
	t.Helper()

	var (
		b     bytes.Buffer
		parts = make([]any, 0, VocabHeaderLen+2*len(v.tokens)+1)
	)

	parts = append(
		parts,
		int32(VocabMagic),
		int32(VocabVersion1),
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

	_ = append(got.tokens[0], 'x') // must not change token 1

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

// TestToken checks that Token gives a copy (a change of it does not change the vocabulary)
// and that AppendToken adds to dst.
//
// Revisions:
//   - 2026-12-28 15:00: initial creation
func TestToken(t *testing.T) {
	t.Parallel()

	var (
		v    = FileVocab(t)
		last = v.Size() - 1
	)

	tok, ok := v.Token(last)
	if !ok || string(tok) != "ab" {
		t.Fatalf("token %d: got %q, %v, want \"ab\", true", last, tok, ok)
	}

	tok[0] = 'x'

	if again, _ := v.Token(last); string(again) != "ab" {
		t.Errorf("a change of the copy changed token %d to %q", last, again)
	}

	if got, ok := v.AppendToken([]byte("<"), last); !ok || string(got) != "<ab" {
		t.Errorf("append: got %q, %v, want \"<ab\", true", got, ok)
	}
}

// TestTokenOutside checks that an id outside the vocabulary gives ok false: no token, and
// the same dst.
//
// Revisions:
//   - 2026-12-28 15:00: initial creation
func TestTokenOutside(t *testing.T) {
	t.Parallel()

	v := FileVocab(t)

	for _, id := range []int{-1, v.Size(), v.Size() + 1} {
		if tok, ok := v.Token(id); ok || tok != nil {
			t.Errorf("token %d: got %q, %v, want nil, false", id, tok, ok)
		}

		if got, ok := v.AppendToken([]byte("<"), id); ok || string(got) != "<" {
			t.Errorf("append %d: got %q, %v, want \"<\", false", id, got, ok)
		}
	}
}

// TestEmptyVocab checks that the zero Vocab and a nil Vocab give ErrEmpty for Encode and
// an empty result for the other methods, not a panic.
//
// Revisions:
//   - 2026-12-28 15:00: initial creation
func TestEmptyVocab(t *testing.T) {
	t.Parallel()

	for name, v := range map[string]*Vocab{"zero": new(Vocab), "nil": nil} {
		if ids, err := v.Encode("a"); !errors.Is(err, ErrEmpty) || ids != nil {
			t.Errorf("%s: encode: got %v, %v, want ErrEmpty", name, ids, err)
		}

		if tok, ok := v.Token(0); ok || tok != nil || v.Size() != 0 {
			t.Errorf("%s: token 0: got %q, %v, size %d", name, tok, ok, v.Size())
		}
	}

	var zero Vocab

	if got := zero.Decode([]int32{0, 1}); got != "" || len(zero.TokenBytes()) != 0 ||
		zero.Merges() != nil {
		t.Errorf("zero: decode %q, %d token bytes, merges %v", got, len(zero.TokenBytes()),
			zero.Merges())
	}
}

// TestEncodeOrdinary checks EncodeOrdinary on the 256 bytes and "<|endoftext|>": Encode
// gives the special token, EncodeOrdinary the bytes of its text; a char vocabulary gives
// the ids of Encode; the zero Vocab gives ErrEmpty.
//
// Revisions:
//   - 2026-12-30 14:41: initial creation
func TestEncodeOrdinary(t *testing.T) {
	t.Parallel()

	tokens := make([][]byte, 0, ByteValues+1)
	for b := range ByteValues {
		tokens = append(tokens, []byte{byte(b)})
	}

	v, err := NewVocab(KindBytes, append(tokens, []byte(EndOfText)), nil)
	if err != nil {
		t.Fatal(err)
	}

	var (
		text      = "a" + EndOfText + "b"
		special   = must.Get(v.Encode(text)).Of(t)
		ordinary  = must.Get(v.EncodeOrdinary(text)).Of(t)
		wantBytes = len(text)
	)

	if !slices.Equal(special, []int32{'a', ByteValues, 'b'}) || len(ordinary) != wantBytes ||
		ordinary[1] != '<' {
		t.Errorf("Encode %v, EncodeOrdinary %v", special, ordinary)
	}

	var (
		ab          = [][]byte{[]byte("a"), []byte("b")}
		chars       = must.Get(NewVocab(KindChars, ab, nil)).Of(t)
		ids, idsErr = chars.EncodeOrdinary("ab")
	)

	if idsErr != nil || !slices.Equal(ids, []int32{0, 1}) {
		t.Errorf("chars: %v, %v", ids, idsErr)
	}

	var zero Vocab
	if _, err := zero.EncodeOrdinary("a"); !errors.Is(err, ErrEmpty) {
		t.Errorf("zero Vocab: %v, want ErrEmpty", err)
	}
}
