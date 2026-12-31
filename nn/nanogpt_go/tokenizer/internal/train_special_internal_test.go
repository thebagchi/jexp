package internal

import (
	"errors"
	"os"
	"path/filepath"
	"slices"
	"testing"
)

// The size of the vocabularies of the tests of WithSpecials, and a chat text with our
// special tokens.
//
// Revisions:
//   - 2026-12-31 17:37: initial creation
const (
	OursSize = 600
	OursChat = "<|bos|><|user_start|>Hello, who are you<|user_end|>" +
		"<|assistant_start|>A small model.<|assistant_end|><|eos|>"
)

// ReadmeText gives the text of README.md.
//
// Revisions:
//   - 2026-12-31 17:37: initial creation
func ReadmeText(t *testing.T) string {
	t.Helper()

	readme, err := os.ReadFile(filepath.Join("..", "..", "README.md"))
	if err != nil {
		t.Fatal(err)
	}

	return string(readme)
}

// TrainOurs trains kind on text with OursSize tokens and the special tokens of
// FamilyNanogptGo, and without them with the learned size.
//
// Revisions:
//   - 2026-12-31 17:37: initial creation
func TrainOurs(t *testing.T, kind Kind, text string) (*Vocab, *Vocab) {
	t.Helper()

	ours, err := TrainWith(text, NewOptions(kind, OursSize).WithSpecials(FamilyNanogptGo))
	if err != nil {
		t.Fatalf("kind %d: %v", kind, err)
	}

	n := len(FamilySpecials(FamilyNanogptGo))

	plain, err := TrainWith(text, NewOptions(kind, OursSize-n))
	if err != nil {
		t.Fatalf("kind %d: %v", kind, err)
	}

	return ours, plain
}

// TestTrainSpecials checks that each kind has the learned tokens of the training without
// special tokens, then the special tokens of FamilyNanogptGo as the last ids, and that the
// file keeps them.
//
// Revisions:
//   - 2026-12-31 17:37: initial creation
func TestTrainSpecials(t *testing.T) {
	t.Parallel()

	text := ReadmeText(t)

	for _, kind := range append(Kinds(), KindChars) {
		ours, plain := TrainOurs(t, kind, text)
		CheckOurs(t, ours, plain)

		loaded, err := ReadVocab(ours.Bytes())
		if err != nil {
			t.Fatalf("kind %d: %v", kind, err)
		}

		if !slices.EqualFunc(loaded.tokens, ours.tokens, slices.Equal) ||
			!slices.Equal(loaded.SpecialIDs(), ours.SpecialIDs()) {
			t.Errorf("kind %d: the file changes the vocabulary", kind)
		}
	}
}

// CheckOurs checks that ours is plain and then the special tokens of FamilyNanogptGo.
//
// Revisions:
//   - 2026-12-31 17:37: initial creation
func CheckOurs(t *testing.T, ours, plain *Vocab) {
	t.Helper()

	var (
		kind     = ours.Kind()
		n        = plain.Size()
		texts, _ = TrainSpecials(FamilyNanogptGo)
		ids      = make([]int32, len(texts))
	)

	for i := range ids {
		ids[i] = int32(n + i) //nolint:gosec // a small vocabulary
	}

	switch {
	case ours.Size() != n+len(texts):
		t.Fatalf("kind %d: %d tokens, want %d", kind, ours.Size(), n+len(texts))
	case !slices.EqualFunc(ours.tokens[:n], plain.tokens, slices.Equal):
		t.Errorf("kind %d: the learned tokens are different", kind)
	case plain.values != nil && !slices.Equal(ours.values[:n], plain.values):
		t.Errorf("kind %d: the values are different", kind)
	case !slices.Equal(Texts(ours.tokens[n:]), texts):
		t.Errorf("kind %d: the last tokens %q", kind, Texts(ours.tokens[n:]))
	case !slices.Equal(ours.SpecialIDs(), ids):
		t.Errorf("kind %d: special ids %v, want %v", kind, ours.SpecialIDs(), ids)
	}
}

// TestEncodeOurs checks that Encode gives the special tokens of a chat text and that
// EncodeOrdinary gives none, for each kind trained with FamilyNanogptGo.
//
// Revisions:
//   - 2026-12-31 17:37: initial creation
func TestEncodeOurs(t *testing.T) {
	t.Parallel()

	text := ReadmeText(t)

	for _, kind := range append(Kinds(), KindChars) {
		ours, _ := TrainOurs(t, kind, text)

		ids, err := ours.Encode(OursChat)
		if err != nil {
			t.Fatalf("kind %d: %v", kind, err)
		}

		bos, _ := ours.DocumentStart()
		if got := ours.Decode(ids); got != OursChat || ids[0] != bos ||
			CountSpecial(ours, ids) != 6 {
			t.Errorf("kind %d: %v gives %q", kind, ids, got)
		}

		ids, err = ours.EncodeOrdinary(OursChat)
		if err != nil {
			t.Fatalf("kind %d: %v", kind, err)
		}

		if got := ours.Decode(ids); got != OursChat || CountSpecial(ours, ids) != 0 {
			t.Errorf("kind %d: ordinary %v gives %q", kind, ids, got)
		}
	}
}

// CountSpecial gives the number of special tokens in ids.
//
// Revisions:
//   - 2026-12-31 17:37: initial creation
func CountSpecial(v *Vocab, ids []int32) int {
	n := 0

	for _, id := range ids {
		if v.IsSpecial(int(id)) {
			n++
		}
	}

	return n
}

// TestTrainSpecialsErrors checks the errors of WithSpecials: a family with fixed ids, an
// unknown family, a size without room, and a learned token with a special text.
//
// Revisions:
//   - 2026-12-31 17:37: initial creation
func TestTrainSpecialsErrors(t *testing.T) {
	t.Parallel()

	n := len(FamilySpecials(FamilyNanogptGo))

	for _, opt := range []Options{
		NewOptions(KindBytes, OursSize).WithSpecials(FamilyGPT2),
		NewOptions(KindBytes, OursSize).WithSpecials("nope"),
		NewOptions(KindBytes, ByteValues+n-1).WithSpecials(FamilyNanogptGo),
	} {
		if _, err := TrainWith("to be or not to be", opt); !errors.Is(err, ErrTrain) {
			t.Errorf("%+v: %v", opt, err)
		}
	}

	v, err := NewVocab(KindChars, [][]byte{[]byte("a"), []byte("<|eos|>")}, nil)
	if err != nil {
		t.Fatal(err)
	}

	texts, _ := TrainSpecials(FamilyNanogptGo)
	if _, err := AddSpecials(v, texts); !errors.Is(err, ErrTrain) {
		t.Errorf("a learned special token: %v", err)
	}
}
