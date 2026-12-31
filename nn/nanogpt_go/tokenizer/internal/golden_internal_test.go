package internal

import (
	"crypto/sha256"
	"encoding/hex"
	"slices"
	"strings"
	"testing"
)

// GoldenSize is the size of the vocabularies of TestGolden (KindChars ignores it), and
// GoldenSentence the text that TestGolden encodes: ordinary text between two special tokens.
//
// Revisions:
//   - 2026-12-31 23:31: initial creation
const (
	GoldenSize     = 320
	GoldenSentence = "<|bos|>The café opened at 9:30, said Zoë: " +
		"\u65e5\u672c\u306e\u8336!<|eos|>"
)

// Golden is the pinned result of one kind in TestGolden: the size of the vocabulary, the
// start of the SHA-256 of its file (version 2) and the ids of GoldenSentence.
//
// Revisions:
//   - 2026-12-31 23:31: initial creation
type Golden struct {
	size int
	file string
	ids  []int32
}

// GoldenText gives the training text of TestGolden: English sentences, numbers, runs of
// spaces and new lines, and text in other scripts, so that each split rule has work.
//
// No benchmark: a test helper.
//
// Revisions:
//   - 2026-12-31 23:31: initial creation
func GoldenText() string {
	var b strings.Builder

	for i := range 40 {
		b.WriteString("The quick brown fox jumps over the lazy dog. ")
		b.WriteString("A café in Zürich opened at 9:30; it's the third one, said Zoë!\n")
		b.WriteString("    indented code: x := y + 42 // don't panic\n\n")
		b.WriteString("\u65e5\u672c\u306e\u8336\u306f\u7f8e\u5473\u3057\u3044\u3002")
		b.WriteString("Ελληνικά κείμενα. Привет, мир!\n")
		b.WriteString(strings.Repeat("ha", i%5) + " 1234567 ")
		b.WriteString(strings.Repeat("=", i%7) + "\n")
	}

	return b.String()
}

// Goldens gives the pinned results of each kind of BenchKinds, trained on GoldenText with
// FamilyNanogptGo. A change of a trainer, an encoder or the file format changes them: then
// check the change and write the new values here.
//
// No benchmark: a test helper.
//
// Revisions:
//   - 2026-12-31 23:31: initial creation
func Goldens() map[string]Golden {
	return map[string]Golden{
		"char": {
			size: 93,
			file: "b873d017584c63ae",
			ids: []int32{
				80, 21, 30, 27, 1, 25, 23, 28, 49, 1, 37, 38, 27, 36, 27, 26, 1,
				23, 42, 1, 16, 17, 11, 8, 5, 1, 41, 23, 31, 26, 1, 22, 37, 50, 17,
				1, 76, 77, 73, 79, 2, 81,
			},
		},
		"bytebpe": {
			size: 320,
			file: "3ba43420a624e416",
			ids: []int32{
				307, 84, 260, 271, 97, 102, 282, 258, 112, 101, 110, 275, 304, 116,
				301, 58, 51, 48, 44, 32, 115, 97, 105, 100, 270, 111, 283, 58, 32,
				230, 151, 165, 230, 156, 172, 295, 232, 140, 182, 33, 308,
			},
		},
		"spbpe": {
			size: 320,
			file: "4437961a5e840424",
			ids: []int32{
				307, 84, 284, 288, 97, 102, 262, 282, 112, 101, 110, 291, 304, 116,
				301, 58, 51, 48, 44, 32, 115, 97, 105, 100, 287, 111, 263, 58, 32,
				230, 151, 165, 230, 156, 172, 280, 232, 140, 182, 33, 308,
			},
		},
		"unigram": {
			size: 320,
			file: "80127eb853745d4c",
			ids: []int32{
				307, 84, 104, 101, 301, 32, 111, 112, 101, 110, 101, 100, 289, 32,
				57, 58, 51, 48, 44, 299, 294, 58, 32, 230, 151, 165, 230, 156, 172,
				280, 232, 140, 182, 33, 308,
			},
		},
		"wordpiece": {
			size: 320,
			file: "cf7f502f0576c6ff",
			ids: []int32{
				307, 84, 284, 289, 97, 102, 262, 282, 112, 101, 110, 292, 304, 116,
				301, 58, 51, 48, 44, 32, 115, 97, 105, 100, 288, 111, 263, 58, 32,
				230, 151, 165, 230, 156, 172, 280, 232, 140, 182, 33, 308,
			},
		},
		"superbpe": {
			size: 320,
			file: "9c4998e2061f2013",
			ids: []int32{
				307, 84, 260, 271, 97, 102, 284, 258, 112, 101, 110, 275, 306, 116,
				304, 58, 51, 48, 44, 32, 115, 97, 105, 100, 270, 111, 285, 58, 32,
				230, 151, 165, 230, 156, 172, 297, 232, 140, 182, 33, 308,
			},
		},
		"gpt4bpe": {
			size: 320,
			file: "ee86da58ebad43b7",
			ids: []int32{
				307, 84, 260, 271, 97, 102, 283, 258, 112, 101, 110, 276, 303, 116,
				32, 57, 58, 51, 48, 44, 32, 115, 97, 105, 100, 270, 111, 284, 58,
				32, 230, 151, 165, 230, 156, 172, 296, 232, 140, 182, 33, 308,
			},
		},
		"qwen2": {
			size: 320,
			file: "6ce453eca0e81249",
			ids: []int32{
				307, 84, 260, 271, 97, 102, 283, 258, 112, 101, 110, 276, 303, 116,
				32, 57, 58, 51, 48, 44, 32, 115, 97, 105, 100, 270, 111, 284, 58,
				32, 230, 151, 165, 230, 156, 172, 296, 232, 140, 182, 33, 308,
			},
		},
		"qwen35": {
			size: 320,
			file: "bb3090a606b38c71",
			ids: []int32{
				307, 84, 260, 271, 97, 102, 283, 258, 112, 101, 110, 276, 303, 116,
				32, 57, 58, 51, 48, 44, 32, 115, 97, 105, 100, 270, 111, 284, 58,
				32, 230, 151, 165, 230, 156, 172, 296, 232, 140, 182, 33, 308,
			},
		},
	}
}

// TestGolden trains a vocabulary of each kind with the special tokens of FamilyNanogptGo on
// a fixed text, and compares the size, the file and the ids of a sentence with Goldens: a
// regression test of the trainers, the special tokens, the file of version 2 and Encode.
//
// Revisions:
//   - 2026-12-31 23:31: initial creation
func TestGolden(t *testing.T) {
	t.Parallel()

	var (
		text  = GoldenText()
		wants = Goldens()
	)

	for _, k := range BenchKinds() {
		opt := NewOptions(k.kind, GoldenSize).WithSpecials(FamilyNanogptGo)

		v, err := TrainWith(text, opt)
		if err != nil {
			t.Fatalf("%s: %v", k.name, err)
		}

		ids, err := v.Encode(GoldenSentence)
		if err != nil {
			t.Fatalf("%s: %v", k.name, err)
		}

		var (
			sum = sha256.Sum256(v.Bytes())
			got = Golden{size: v.Size(), file: hex.EncodeToString(sum[:8]), ids: ids}
		)

		if want := wants[k.name]; got.size != want.size || got.file != want.file ||
			!slices.Equal(got.ids, want.ids) {
			t.Errorf("%s: got %d, %q, %#v; want %d, %q, %#v", k.name,
				got.size, got.file, got.ids, want.size, want.file, want.ids)
		}

		if text := v.Decode(ids); text != GoldenSentence {
			t.Errorf("%s: Decode gives %q", k.name, text)
		}
	}
}
