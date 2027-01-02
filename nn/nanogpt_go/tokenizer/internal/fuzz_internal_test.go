package internal

import (
	"bytes"
	"testing"

	"github.com/thebagchi/jexp/nn/nanogpt_go/internal/must"
)

// FuzzText is the text that FuzzVocab encodes: letters, digits, spaces, a control character,
// characters of 2 and 4 bytes, a wrong byte and a special token.
//
// Revisions:
//   - 2027-01-02 12:58: initial creation
const (
	FuzzText = "The cat's 12 hats\n\n  ab\x00 caf\u00e9 \U0001f600 \xff<|endoftext|>"
)

// FuzzVocab checks that a damaged vocabulary file gives an error, and no panic. A vocabulary that
// ParseVocab accepts must encode and decode, and its file must give the same file again. The
// seeds are one small vocabulary of each kind.
//
// Revisions:
//   - 2027-01-02 12:58: initial creation
func FuzzVocab(f *testing.F) {
	f.Add(FileVocab(f).Bytes())

	for _, kind := range append(Kinds(), KindChars) {
		f.Add(must.Get(Train(kind, FuzzText+" the cat the hat", 300)).Of(f).Bytes())
	}

	f.Fuzz(func(t *testing.T, data []byte) {
		v, err := ParseVocab(data)
		if err != nil {
			return
		}

		file := v.Bytes()

		again := must.Get(ParseVocab(file)).Of(t)
		if !bytes.Equal(again.Bytes(), file) {
			t.Error("the file of the file is not the same")
		}

		ids, err := v.Encode(FuzzText)
		if err != nil {
			return
		}

		if n := len(v.Decode(ids)); n != v.DecodeSize(ids) {
			t.Errorf("a text of %d bytes, DecodeSize gives %d", n, v.DecodeSize(ids))
		}
	})
}
