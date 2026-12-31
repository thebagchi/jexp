package internal

// The special tokens of a vocabulary (SpecialSet): the ids that version 2 of the vocabulary
// file keeps after the tokens. A file of version 1 has no list: there <|endoftext|> is the
// only special token, found by its text (V1Specials), as before version 2.

import (
	"fmt"
	"slices"
	"strings"
	"unicode/utf8"
)

// SpecialSet is the special tokens of a vocabulary: their ids in order, the first id of each
// role (by the text, in specials.txt), and the texts from the longest for Cut. firsts has the
// first byte of each text one time.
//
// Revisions:
//   - 2026-12-31 16:04: initial creation
type SpecialSet struct {
	ids    []int32
	roles  map[Role]int32
	texts  []SpecialText
	firsts string
}

// SpecialText is the text and the id of one special token of a SpecialSet.
//
// Revisions:
//   - 2026-12-31 16:04: initial creation
type SpecialText struct {
	text string
	id   int32
}

// V1Specials gives the special tokens of a file of version 1: the ids with the text
// EndOfText.
//
// No benchmark: one pass over the tokens at the load.
//
// Revisions:
//   - 2026-12-31 16:04: initial creation
func V1Specials(tokens [][]byte) []int32 {
	var ids []int32

	for i, tok := range tokens {
		if string(tok) == EndOfText {
			ids = append(ids, int32(i))
		}
	}

	return ids
}

// NewSpecialSet makes the set of the special tokens ids of tokens. It gives ErrVocabFile for
// ids that are not in order (each one time), an id outside the tokens, or a token without
// text. A text that is not in specials.txt has RoleOther.
//
// Benchmark: BenchmarkNewVocab.
//
// Revisions:
//   - 2026-12-31 16:04: initial creation
func NewSpecialSet(tokens [][]byte, ids []int32) (SpecialSet, error) {
	s := SpecialSet{
		ids:    slices.Clone(ids),
		roles:  map[Role]int32{},
		texts:  make([]SpecialText, 0, len(ids)),
		firsts: "",
	}

	if err := CheckSpecialIDs(tokens, ids); err != nil {
		return s, err
	}

	roles := SpecialRoles()

	for _, id := range ids {
		text := string(tokens[id])
		if r, known := roles[text]; known && r != RoleOther {
			if _, has := s.roles[r]; !has {
				s.roles[r] = id
			}
		}

		if !strings.Contains(s.firsts, text[:1]) {
			s.firsts += text[:1]
		}

		s.texts = append(s.texts, SpecialText{text: text, id: id})
	}

	slices.SortStableFunc(s.texts, func(a, b SpecialText) int {
		return len(b.text) - len(a.text)
	})

	return s, nil
}

// CheckSpecialIDs gives ErrVocabFile for ids that are not in order (each one time), an id
// outside the tokens, or a token without text.
//
// No benchmark: one pass over the special tokens.
//
// Revisions:
//   - 2026-12-31 16:04: initial creation
func CheckSpecialIDs(tokens [][]byte, ids []int32) error {
	for i, id := range ids {
		if id < 0 || int(id) >= len(tokens) || (i > 0 && id <= ids[i-1]) {
			return fmt.Errorf("%w: special token %d", ErrVocabFile, id)
		}

		if len(tokens[id]) == 0 {
			return fmt.Errorf("%w: special token %d has no text", ErrVocabFile, id)
		}
	}

	return nil
}

// SpecialRoles gives the role of each text of specials.txt; a text that is not there is not
// in the map (its role is RoleOther).
//
// No benchmark: Specials.
//
// Revisions:
//   - 2026-12-31 16:04: initial creation
func SpecialRoles() map[string]Role {
	roles := map[string]Role{}
	for _, sp := range Specials() {
		roles[sp.text] = sp.role
	}

	return roles
}

// Cut finds the first special token in text (the longest at that place): it gives the text
// before it, its id, the text after it and true; or text, 0, "" and false.
//
// Benchmark: BenchmarkEncode.
//
// Revisions:
//   - 2026-12-31 16:04: initial creation
func (s *SpecialSet) Cut(text string) (string, int32, string, bool) {
	for at := 0; at < len(text); {
		i := IndexFirst(text[at:], s.firsts)
		if i < 0 {
			break
		}

		at += i

		for _, t := range s.texts {
			if strings.HasPrefix(text[at:], t.text) {
				return text[:at], t.id, text[at+len(t.text):], true
			}
		}

		at++
	}

	return text, 0, "", false
}

// IndexFirst gives the index of the first byte of text that is in firsts, or -1: IndexByte
// for one byte, IndexAny for ASCII bytes (IndexAny reads firsts as UTF-8), else a loop.
//
// Benchmark: BenchmarkEncode.
//
// Revisions:
//   - 2026-12-31 16:04: initial creation
func IndexFirst(text, firsts string) int {
	switch {
	case firsts == "":
		return -1
	case len(firsts) == 1:
		return strings.IndexByte(text, firsts[0])
	case IsASCII(firsts):
		return strings.IndexAny(text, firsts)
	}

	for i := range len(text) {
		if strings.IndexByte(firsts, text[i]) >= 0 {
			return i
		}
	}

	return -1
}

// IsASCII tells if each byte of s is less than 0x80.
//
// No benchmark: a few bytes.
//
// Revisions:
//   - 2026-12-31 16:04: initial creation
func IsASCII(s string) bool {
	for i := range len(s) {
		if s[i] >= utf8.RuneSelf {
			return false
		}
	}

	return true
}

// Has tells if id is a special token.
//
// No benchmark: a binary search.
//
// Revisions:
//   - 2026-12-31 16:04: initial creation
func (s *SpecialSet) Has(id int32) bool {
	_, found := slices.BinarySearch(s.ids, id)

	return found
}
