package internal

import (
	"slices"
	"strings"
	"testing"
)

// TestPieceSlot checks that a slot gives the tokens of the piece that it keeps and of no
// other piece.
//
// Revisions:
//   - 2026-12-30 20:29: initial creation
func TestPieceSlot(t *testing.T) {
	t.Parallel()

	var (
		s   PieceSlot
		ids = []int32{7, 1 << 20, 3}
		out = []int32{9}
	)

	s.Keep("hello", ids)

	if got, ok := s.Find(out, "hello"); !ok || !slices.Equal(got, []int32{9, 7, 1 << 20, 3}) {
		t.Errorf("hello: got %v, %v", got, ok)
	}

	for _, piece := range []string{"hellp", "hell", "hello!", "Hello"} {
		if got, ok := s.Find(out, piece); ok || !slices.Equal(got, out) {
			t.Errorf("%q: got %v, %v, want a miss", piece, got, ok)
		}
	}
}

// TestPieceSlotKeep checks that Keep leaves the slot as it was for a piece or tokens that
// do not fit, and that a new piece takes the place of the old one.
//
// Revisions:
//   - 2026-12-30 20:29: initial creation
func TestPieceSlotKeep(t *testing.T) {
	t.Parallel()

	var (
		s    PieceSlot
		ids  = []int32{7, 1 << 20, 3}
		many = make([]int32, CacheIDs+1)
	)

	s.Keep("hello", ids)
	s.Keep(strings.Repeat("x", CacheText+1), ids)
	s.Keep("many", many)
	s.Keep("", ids)

	if _, ok := s.Find(nil, "hello"); !ok {
		t.Error("a piece that does not fit took the place of hello")
	}

	s.Keep("hi", ids[:1])

	if _, ok := s.Find(nil, "hello"); ok {
		t.Error("hello is still in the slot after hi")
	}

	if got, ok := s.Find(nil, "hi"); !ok || !slices.Equal(got, ids[:1]) {
		t.Errorf("hi: got %v, %v", got, ok)
	}

	long := strings.Repeat("y", CacheText)
	s.Keep(long, many[:CacheIDs])

	if got, ok := s.Find(nil, long); !ok || len(got) != CacheIDs {
		t.Errorf("a full slot: got %v, %v", got, ok)
	}
}

// TestPieceCache checks that the BPE of GPT-2 gives the same tokens with the cache of the
// pieces (cold and then warm) as without it.
//
// Revisions:
//   - 2026-12-30 20:29: initial creation
func TestPieceCache(t *testing.T) {
	t.Parallel()

	var (
		v    = Gpt2(t)
		text = strings.Repeat(ReadReadme(t), 2) + " 12345678 Jürgen Ångström " +
			strings.Repeat("abc", CacheText)
	)

	cached, err := NewBPE(v)
	if err != nil {
		t.Fatal(err)
	}

	plain, err := NewBPE(v)
	if err != nil {
		t.Fatal(err)
	}

	plain.pieces = nil

	want, err := plain.Append(nil, text)
	if err != nil {
		t.Fatal(err)
	}

	for pass := range 2 {
		got, err := cached.Append(nil, text)
		if err != nil {
			t.Fatal(err)
		}

		if !slices.Equal(got, want) {
			t.Errorf("pass %d: %d tokens, want %d others", pass, len(got), len(want))
		}
	}
}

// TestEncoderRelease checks that an encoder takes a cache from the pool of its BPE and
// gives it back once, and that a BPE without a pool gives no cache.
//
// Revisions:
//   - 2026-12-30 20:29: initial creation
func TestEncoderRelease(t *testing.T) {
	t.Parallel()

	cached, err := NewBPE(Gpt2(t))
	if err != nil {
		t.Fatal(err)
	}

	e := cached.NewEncoder(nil)
	if e.Cache() == nil {
		t.Fatal("no cache")
	}

	e.Release()
	e.Release()

	if e.cache != nil {
		t.Error("Release kept the cache")
	}

	cached.pieces = nil

	if cached.NewEncoder(nil).Cache() != nil {
		t.Error("a cache without a pool")
	}
}

// TestWordTableLengths checks the keys of each length at the border of the two tables of
// a WordTable: keys that differ only in the length (zero bytes at the end), the most bytes
// of each table, and keys that the table does not have.
//
// Revisions:
//   - 2026-12-30 20:29: initial creation
func TestWordTableLengths(t *testing.T) {
	t.Parallel()

	var (
		eight   = "abcdefgh"
		sixteen = eight + "ijklmnop"
		tokens  = []string{
			"a", "a\x00", "\x00", "\x00\x00", eight, eight + "i", eight + "\x00",
			sixteen, sixteen[:15] + "\x00", "", sixteen + "q", "a",
		}
		absent = []string{
			"a\x00\x00", "abcdefg", eight + "\x00\x00", "\x00\x00\x00", sixteen[:15],
			"b",
		}
		raw = make([][]byte, len(tokens))
	)

	for i, tok := range tokens {
		raw[i] = []byte(tok)
	}

	table := NewWordTable(raw)

	for id, tok := range tokens {
		if tok == "" || len(tok) > MaxWord {
			continue
		}

		if tok == "a" {
			id = len(tokens) - 1 // the last of two equal tokens
		}

		got, ok := table.Find(KeyOf(tok, 0, len(tok)))
		if !ok || got != int32(id) {
			t.Errorf("%q: got %d, %v, want %d", tok, got, ok, id)
		}
	}

	for _, key := range absent {
		if got, ok := table.Find(KeyOf(key, 0, len(key))); ok {
			t.Errorf("%q: got %d, want none", key, got)
		}
	}
}
