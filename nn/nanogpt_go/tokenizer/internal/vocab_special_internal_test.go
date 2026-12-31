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

// SpecialVocab gives a byte-level BPE of the 256 bytes, the specials <|bos|> (256) and
// <|user_start|> (257), and "ab" (258).
//
// No benchmark: the data of a test.
//
// Revisions:
//   - 2026-12-31 16:04: initial creation
func SpecialVocab(t *testing.T) *Vocab {
	t.Helper()

	tokens := make([][]byte, 0, ByteValues+3)
	for c := range ByteValues {
		tokens = append(tokens, []byte{byte(c)})
	}

	tokens = append(tokens, []byte("<|bos|>"), []byte("<|user_start|>"), []byte("ab"))

	return must.Get(NewVocabSpecials(KindBytes, tokens, nil, []int32{256, 257})).Of(t)
}

// TestVocabSpecials checks the methods of a vocabulary with special tokens: IsSpecial,
// DocumentStart, Special and TokenBytes.
//
// Revisions:
//   - 2026-12-31 16:04: initial creation
func TestVocabSpecials(t *testing.T) {
	t.Parallel()

	v := SpecialVocab(t)

	got := []bool{v.IsSpecial(256), v.IsSpecial(257), v.IsSpecial(258), v.IsSpecial(-1)}
	if !slices.Equal(got, []bool{true, true, false, false}) {
		t.Errorf("IsSpecial: %v", got)
	}

	if id, ok := v.DocumentStart(); !ok || id != 256 {
		t.Errorf("DocumentStart: %d %v", id, ok)
	}

	if id, ok := v.Special(RoleUserStart); !ok || id != 257 {
		t.Errorf("Special(user_start): %d %v", id, ok)
	}

	if _, ok := v.Special(RoleDocEnd); ok {
		t.Error("Special(doc_end) is there")
	}

	if n := v.TokenBytes(); !slices.Equal(n[256:], []int{0, 0, 2}) {
		t.Errorf("TokenBytes: %v", n[256:])
	}
}

// TestEncodeSpecials checks Encode (the special tokens give their ids, a part of one does
// not) and EncodeOrdinary (the text of a special token is ordinary text).
//
// Revisions:
//   - 2026-12-31 16:04: initial creation
func TestEncodeSpecials(t *testing.T) {
	t.Parallel()

	v := SpecialVocab(t)

	got := must.Get(v.Encode("ab<|bos|><|user_start|>a<|bos")).Of(t)
	if want := []int32{258, 256, 257, 'a', '<', '|', 'b', 'o', 's'}; !slices.Equal(got, want) {
		t.Errorf("Encode: got %v, want %v", got, want)
	}

	if got := must.Get(v.EncodeOrdinary("<|bos|>")).Of(t); len(got) != len("<|bos|>") {
		t.Errorf("EncodeOrdinary: got %v", got)
	}
}

// TestVocabFileSpecials checks that a vocabulary with special tokens writes version 2, and
// that the file gives the same vocabulary.
//
// Revisions:
//   - 2026-12-31 16:04: initial creation
func TestVocabFileSpecials(t *testing.T) {
	t.Parallel()

	var (
		v    = SpecialVocab(t)
		data = v.Bytes()
	)

	if version := binary.LittleEndian.Uint32(data[4:]); version != VocabVersion {
		t.Fatalf("version %d", version)
	}

	back := must.Get(ParseVocab(data)).Of(t)
	if !slices.Equal(back.SpecialIDs(), v.SpecialIDs()) || !bytes.Equal(back.Bytes(), data) {
		t.Errorf("the file gives the specials %v", back.SpecialIDs())
	}
}

// TestVocabV1 checks that a vocabulary of version 1 (<|endoftext|> by its text) writes
// version 1 and has DocumentStart <|endoftext|>, and that the same tokens without special
// tokens write version 2.
//
// Revisions:
//   - 2026-12-31 16:04: initial creation
func TestVocabV1(t *testing.T) {
	t.Parallel()

	v := NewByteVocab(t, "ab", EndOfText)

	end, ok := v.DocumentStart()
	if !ok || !v.IsSpecial(int(end)) || len(v.SpecialIDs()) != 1 {
		t.Errorf("DocumentStart %d %v, specials %v", end, ok, v.SpecialIDs())
	}

	if version := binary.LittleEndian.Uint32(v.Bytes()[4:]); version != VocabVersion1 {
		t.Errorf("version %d", version)
	}

	none := must.Get(NewVocabSpecials(KindBytes, v.tokens, nil, nil)).Of(t)
	if _, ok := none.DocumentStart(); ok || none.IsSpecial(int(end)) {
		t.Error("a vocabulary without specials has a start")
	}

	if version := binary.LittleEndian.Uint32(none.Bytes()[4:]); version != VocabVersion {
		t.Errorf("no specials but <|endoftext|>: version %d", version)
	}
}

// TestGPT2Specials checks that the vocabulary of GPT-2 (vocab/gpt2.bin, skipped without it)
// has DocumentStart 50256 and writes a file that gives the same file again.
//
// Revisions:
//   - 2026-12-31 16:04: initial creation
func TestGPT2Specials(t *testing.T) {
	t.Parallel()

	gpt2 := Gpt2(t)
	if id, ok := gpt2.DocumentStart(); !ok || id != 50256 {
		t.Errorf("gpt2: DocumentStart %d %v", id, ok)
	}

	if !bytes.Equal(gpt2.Bytes(), must.Get(ParseVocab(gpt2.Bytes())).Of(t).Bytes()) {
		t.Error("gpt2: another file")
	}
}

// TestNewSpecialSetErrors checks ErrVocabFile for special ids out of order, two times, out
// of the tokens, and for a token without text.
//
// Revisions:
//   - 2026-12-31 16:04: initial creation
func TestNewSpecialSetErrors(t *testing.T) {
	t.Parallel()

	tokens := [][]byte{[]byte("a"), {}, []byte("<b>"), []byte("<c>")}

	for _, ids := range [][]int32{{3, 2}, {2, 2}, {-1}, {4}, {1}} {
		if _, err := NewSpecialSet(tokens, ids); !errors.Is(err, ErrVocabFile) {
			t.Errorf("%v: got the error %v", ids, err)
		}
	}
}

// TestSpecialCut checks Cut: the longest special at a place, the first place, two first
// bytes, a first byte that is not ASCII, and a text without specials.
//
// Revisions:
//   - 2026-12-31 16:04: initial creation
func TestSpecialCut(t *testing.T) {
	t.Parallel()

	var (
		tokens = [][]byte{[]byte("<x>"), []byte("<x>y"), []byte("[z]"), []byte("é!")}
		s      = must.Get(NewSpecialSet(tokens, []int32{0, 1, 2, 3})).Of(t)
	)

	for _, c := range []struct {
		text, before, after string
		id                  int32
		found               bool
	}{
		{"a<x>yb", "a", "b", 1, true},
		{"a<x>b", "a", "b", 0, true},
		{"<y[z]<x>", "<y", "<x>", 2, true},
		{"aéé!", "aé", "", 3, true},
		{"a<b", "a<b", "", 0, false},
		{"", "", "", 0, false},
	} {
		before, id, after, found := s.Cut(c.text)
		if before != c.before || id != c.id || after != c.after || found != c.found {
			t.Errorf("%q: got %q %d %q %v", c.text, before, id, after, found)
		}
	}
}

// TestReadSpecialIDs checks the list of a file of version 2, and an error for a short list.
//
// Revisions:
//   - 2026-12-31 16:04: initial creation
func TestReadSpecialIDs(t *testing.T) {
	t.Parallel()

	data := binary.LittleEndian.AppendUint32(nil, 2)
	data = binary.LittleEndian.AppendUint32(data, 5)
	data = binary.LittleEndian.AppendUint32(data, 9)

	if got := must.Get(ReadSpecialIDs(data)).Of(t); !slices.Equal(got, []int32{5, 9}) {
		t.Errorf("got %v", got)
	}

	for n := range data {
		if _, err := ReadSpecialIDs(data[:n]); !errors.Is(err, io.ErrUnexpectedEOF) {
			t.Errorf("%d bytes: got the error %v", n, err)
		}
	}
}

// TestRemoveSpecials checks the view of the encoders: a special token between ordinary
// tokens has no text in a copy; special tokens and gaps at the end are cut off. The index has
// no special text.
//
// Revisions:
//   - 2026-12-31 17:40: initial creation
func TestRemoveSpecials(t *testing.T) {
	t.Parallel()

	mid := SpecialVocab(t).RemoveSpecials()
	if len(mid.tokens) != ByteValues+3 || mid.tokens[256] != nil || mid.tokens[257] != nil ||
		string(mid.tokens[258]) != "ab" {
		t.Errorf("middle: %q", Texts(mid.tokens[ByteValues:]))
	}

	if _, has := mid.index["<|bos|>"]; has {
		t.Error("middle: the index has <|bos|>")
	}

	tokens := slices.Clone(SpecialVocab(t).tokens)
	tokens[258] = nil
	tokens = append(tokens, []byte("<|eos|>"))

	v := must.Get(NewVocabSpecials(KindBytes, tokens, nil, []int32{256, 257, 259})).Of(t)
	if tail := v.RemoveSpecials(); len(tail.tokens) != ByteValues || len(v.tokens) != 260 {
		t.Errorf("tail: %d tokens, the vocabulary %d", len(tail.tokens), len(v.tokens))
	}

	if _, has := v.index["<|eos|>"]; has {
		t.Error("tail: the index has <|eos|>")
	}
}
