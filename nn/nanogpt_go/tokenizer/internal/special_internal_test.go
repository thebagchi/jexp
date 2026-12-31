package internal

import (
	"errors"
	"testing"

	"github.com/thebagchi/jexp/nn/nanogpt_go/internal/must"
)

// TestSpecialsFile checks that specials.txt parses and that each family has tokens.
//
// Revisions:
//   - 2026-12-31 15:21: initial creation
func TestSpecialsFile(t *testing.T) {
	t.Parallel()

	list := must.Get(ParseSpecials(SpecialsText)).Of(t)
	if len(list) != len(Specials()) {
		t.Fatalf("Specials gives %d tokens, the file %d", len(Specials()), len(list))
	}

	for _, f := range Families() {
		if len(FamilySpecials(f)) == 0 {
			t.Errorf("family %s has no special tokens", f)
		}
	}
}

// TestSpecialsOurs checks the family nanogpt_go: 13 tokens without fixed ids, <|bos|> first.
//
// Revisions:
//   - 2026-12-31 15:44: initial creation
func TestSpecialsOurs(t *testing.T) {
	t.Parallel()

	ours := FamilySpecials(FamilyNanogptGo)
	if len(ours) != 13 || ours[0].Text() != "<|bos|>" || ours[0].Role() != RoleDocStart {
		t.Fatalf("nanogpt_go: %d tokens", len(ours))
	}

	for _, s := range ours {
		if _, fixed := s.ID(); fixed {
			t.Errorf("nanogpt_go %s has a fixed id", s.Text())
		}
	}
}

// TestFindSpecial checks three tokens of specials.txt: the document end of GPT-2 is
// EndOfText with the id 50256 of tiktoken, nanochat has a document start without a fixed
// id, and GPT-2 has no document start.
//
// Revisions:
//   - 2026-12-31 15:21: initial creation
func TestFindSpecial(t *testing.T) {
	t.Parallel()

	end, ok := FindSpecial(FamilyGPT2, RoleDocEnd)
	if id, fixed := end.ID(); !ok || !fixed || id != 50256 || end.Text() != EndOfText {
		t.Errorf("gpt2 doc_end: %v, id %d %v, text %q", ok, id, fixed, end.Text())
	}

	bos, ok := FindSpecial(FamilyNanochat, RoleDocStart)
	if _, fixed := bos.ID(); !ok || fixed || bos.Text() != "<|bos|>" {
		t.Errorf("nanochat doc_start: %v, fixed id %v, text %q", ok, fixed, bos.Text())
	}

	if _, ok := FindSpecial(FamilyGPT2, RoleDocStart); ok {
		t.Error("gpt2 has a doc_start")
	}
}

// TestSpecialsGPT2 checks that the fixed ids of gpt2 have their text in vocab/gpt2.bin (it
// skips without the file).
//
// Revisions:
//   - 2026-12-31 15:21: initial creation
func TestSpecialsGPT2(t *testing.T) {
	t.Parallel()

	v := Gpt2(t)

	for _, s := range FamilySpecials(FamilyGPT2) {
		id, _ := s.ID()
		if tok, ok := v.Token(int(id)); !ok || string(tok) != s.Text() {
			t.Errorf("token %d is %q, not %q", id, tok, s.Text())
		}
	}
}

// TestParseSpecialsErrors checks ErrSpecials for each kind of wrong line, and that a
// comment, an empty line and two tokens with RoleOther are correct.
//
// Revisions:
//   - 2026-12-31 15:21: initial creation
func TestParseSpecialsErrors(t *testing.T) {
	t.Parallel()

	good := "# a comment\n\nqwen other - <a>\nqwen other - <b>\ngpt2 doc_end 7 <c>\n"
	if list := must.Get(ParseSpecials(good)).Of(t); len(list) != 3 {
		t.Errorf("got %d tokens, not 3", len(list))
	}

	for _, line := range []string{
		"gpt2 doc_end 1",
		"gpt2 doc_end 1 <a> <b>",
		"gpt3 doc_end 1 <a>",
		"gpt2 bos 1 <a>",
		"gpt2 doc_end x <a>",
		"gpt2 doc_end -1 <a>",
		"gpt2 doc_end 2147483648 <a>",
		"gpt2 doc_end 1 <a>\ngpt2 doc_end 2 <b>",
		"gpt2 doc_end 1 <a>\ngpt2 doc_start 2 <a>",
	} {
		if _, err := ParseSpecials(line); !errors.Is(err, ErrSpecials) {
			t.Errorf("%q: got the error %v", line, err)
		}
	}

	two := must.Get(ParseSpecials("gpt2 doc_end 1 <a>\ngpt4 doc_end 1 <a>")).Of(t)
	if len(two) != 2 {
		t.Errorf("two families with the same text: got %d tokens", len(two))
	}
}

// BenchmarkSpecials measures Specials (the parse of specials.txt), FamilySpecials and
// FindSpecial.
//
// Revisions:
//   - 2026-12-31 15:21: initial creation
func BenchmarkSpecials(b *testing.B) {
	b.Run("Specials", func(b *testing.B) {
		for b.Loop() {
			_ = Specials()
		}
	})

	b.Run("FamilySpecials", func(b *testing.B) {
		for b.Loop() {
			_ = FamilySpecials(FamilyGPT4)
		}
	})

	b.Run("FindSpecial", func(b *testing.B) {
		for b.Loop() {
			_, _ = FindSpecial(FamilyQwen, RoleMessageEnd)
		}
	})
}
