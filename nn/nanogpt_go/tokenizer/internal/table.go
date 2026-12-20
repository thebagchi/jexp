package internal

// The hash tables of the encoder. Both have integer keys and one array of entries with
// linear search, so that most lookups read one cache line. A Go map with string keys has
// to hash the string and to compare it with the stored string.

import (
	"encoding/binary"
	"errors"
	"fmt"
	"math/bits"
	"slices"
)

// ErrVocabSize is the error for a vocabulary with too many tokens for a PairTable.
var (
	ErrVocabSize = errors.New("too many tokens in the vocabulary")
)

// The layout of an entry of PairTable: the two ids and the id of the joined token, IDBits
// bits each. NoEntry is an empty entry: no real entry has its top bit set.
const (
	IDBits  = 21
	IDMask  = 1<<IDBits - 1
	NoEntry = 1 << TopBit
)

// HashFactor is the multiplier of the hash functions: 2^64 divided by the golden ratio.
const (
	HashFactor = 0x9e3779b97f4a7c15
)

// WordBytes is the number of bytes in a part of a WordKey. A key has two parts.
const (
	WordBytes = 8
	MaxWord   = 2 * WordBytes
	ByteBits  = 8
	WordBits  = WordBytes * ByteBits
)

// SpareKeys sets the size of a table: one entry more for each SpareKeys keys. Then at least
// 25% of the entries stay empty.
const (
	SpareKeys = 3
)

// TableBits gives log2 of the number of entries of a table for n keys.
func TableBits(n int) int {
	return bits.Len(uint(n + n/SpareKeys))
}

// PairTable gives the token that two tokens make together.
type PairTable struct {
	entries []uint64
	mask    uint64
	shift   int
}

// NewPairTable makes the table of a list of entries (PairEntry).
func NewPairTable(entries []uint64) PairTable {
	var (
		size = TableBits(len(entries))
		t    = PairTable{
			entries: slices.Repeat([]uint64{NoEntry}, 1<<size),
			mask:    1<<size - 1,
			shift:   bits.UintSize - size,
		}
	)

	for _, e := range entries {
		i := (e >> IDBits) * HashFactor >> t.shift
		for t.entries[i] != NoEntry {
			i = (i + 1) & t.mask
		}

		t.entries[i] = e
	}

	return t
}

// JoinBits puts a token id after the bits of a key. An id is never negative.
func JoinBits(key uint64, id int32) uint64 {
	return key<<IDBits | uint64(id) //nolint:gosec // 0 <= id < 2^IDBits
}

// PairEntry gives the entry for the tokens a and b that make the token id.
func PairEntry(a, b, id int32) uint64 {
	return JoinBits(JoinBits(JoinBits(0, a), b), id)
}

// PairOf gives the tokens a and b of an entry, and the token id that they make.
func PairOf(e uint64) (int32, int32, int32) {
	a, b := e>>(IDBits+IDBits)&IDMask, e>>IDBits&IDMask

	return int32(a), int32(b), int32(e & IDMask)
}

// Find gives the token that the tokens a and b make, or NoRank.
func (t *PairTable) Find(a, b int32) int32 {
	key := JoinBits(JoinBits(0, a), b)

	for i := key * HashFactor >> t.shift; ; i = (i + 1) & t.mask {
		e := t.entries[i]
		if e>>IDBits == key {
			return int32(e & IDMask)
		}

		if e == NoEntry {
			return NoRank
		}
	}
}

// WordKey is a piece of at most MaxWord bytes as integers: the bytes in little-endian
// order with zeros after the end, and the length.
type WordKey struct {
	lo, hi uint64
	n      int
}

// WordEntry is an entry of WordTable: the key and the token id. An empty entry has the
// length 0.
type WordEntry struct {
	key WordKey
	id  int32
}

// WordTable gives the token of a piece of at most MaxWord bytes.
type WordTable struct {
	entries []WordEntry
	mask    uint64
	shift   int
}

// NewWordTable makes the table of the tokens; the id of a token is its position. It
// leaves out the tokens with more than MaxWord bytes.
func NewWordTable(tokens [][]byte) WordTable {
	var (
		size = TableBits(len(tokens))
		t    = WordTable{
			entries: make([]WordEntry, 1<<size),
			mask:    1<<size - 1,
			shift:   bits.UintSize - size,
		}
	)

	for id, tok := range tokens {
		if len(tok) == 0 || len(tok) > MaxWord {
			continue
		}

		key := KeyOf(string(tok), 0, len(tok))

		i := key.Hash() >> t.shift
		for t.entries[i].key.n != 0 && t.entries[i].key != key {
			i = (i + 1) & t.mask
		}

		t.entries[i] = WordEntry{key: key, id: int32(id)}
	}

	return t
}

// HashFold is the shift that brings the best bits of a product to the low half.
const (
	HashFold = 32
)

// Hash gives the hash of a key; the top bits are the best.
func (k *WordKey) Hash() uint64 {
	h := k.lo * HashFactor
	h ^= h>>HashFold ^ k.hi

	return h * HashFactor
}

// Find gives the token of a key.
func (t *WordTable) Find(key WordKey) (int32, bool) {
	for i := key.Hash() >> t.shift; ; i = (i + 1) & t.mask {
		e := &t.entries[i]
		if e.key == key {
			return e.id, true
		}

		if e.key.n == 0 {
			return 0, false
		}
	}
}

// KeyOf gives the key of the piece text[at:end], which has 1 to MaxWord bytes.
func KeyOf(text string, at, end int) WordKey {
	n := end - at
	if n <= WordBytes {
		return WordKey{lo: Load(text, at, n), hi: 0, n: n}
	}

	return WordKey{
		lo: Load(text, at, WordBytes),
		hi: Load(text, at+WordBytes, n-WordBytes),
		n:  n,
	}
}

// Load gives the n bytes of text from position at (1 to WordBytes) as an integer. If the
// text has WordBytes bytes there, it reads them all at once and clears the others.
//
// Benchmark: BenchmarkWordTable.
func Load(text string, at, n int) uint64 {
	if at+WordBytes <= len(text) {
		var (
			v     = binary.LittleEndian.Uint64([]byte(text[at : at+WordBytes]))
			other = ByteBits * (WordBytes - n)
		)

		return v << other >> other
	}

	v := uint64(0)
	for i := n - 1; i >= 0; i-- {
		v = v<<ByteBits | uint64(text[at+i])
	}

	return v
}

// Cut gives the keys of the first at bytes and of the other bytes. Both must have 1 byte or
// more.
func (k *WordKey) Cut(at int) (WordKey, WordKey) {
	shift := at * ByteBits

	if at <= WordBytes {
		low := k.lo>>shift | k.hi<<(WordBits-shift)

		return WordKey{lo: k.lo & (1<<shift - 1), hi: 0, n: at},
			WordKey{lo: low, hi: k.hi >> shift, n: k.n - at}
	}

	shift -= WordBits

	return WordKey{lo: k.lo, hi: k.hi & (1<<shift - 1), n: at},
		WordKey{lo: k.hi >> shift, hi: 0, n: k.n - at}
}

// PairEntries gives the entries of all pairs of tokens that make a token. words is the table
// of the tokens of v.
//
// Benchmark: BenchmarkNewVocab.
func PairEntries(v *Vocab, words *WordTable) ([]uint64, error) {
	if len(v.tokens) > IDMask {
		return nil, fmt.Errorf("%w: %d", ErrVocabSize, len(v.tokens))
	}

	entries := make([]uint64, 0, len(v.tokens))

	for id, tok := range v.tokens {
		if len(tok) > MaxWord {
			entries = AppendLongPairs(entries, v.index, tok, int32(id))

			continue
		}

		if len(tok) > 1 {
			key := KeyOf(string(tok), 0, len(tok))
			entries = words.AppendPairs(entries, key, int32(id))
		}
	}

	return entries, nil
}

// AppendPairs adds the entries of the pairs of tokens that make the token id with a key. Most
// first parts are not tokens, thus it looks for the second part only after the first one.
//
// Benchmark: BenchmarkNewVocab.
func (t *WordTable) AppendPairs(entries []uint64, key WordKey, id int32) []uint64 {
	for at := 1; at < key.n; at++ {
		first, second := key.Cut(at)

		a, ok := t.Find(first)
		if !ok {
			continue
		}

		if b, ok := t.Find(second); ok {
			entries = append(entries, PairEntry(a, b, id))
		}
	}

	return entries
}

// AppendLongPairs is AppendPairs for a token of more than MaxWord bytes, with the ids of all
// tokens.
//
// Benchmark: BenchmarkNewVocab.
func AppendLongPairs(
	entries []uint64,
	index map[string]int32,
	tok []byte,
	id int32,
) []uint64 {
	for at := 1; at < len(tok); at++ {
		a, ok := index[string(tok[:at])]
		if !ok {
			continue
		}

		if b, ok := index[string(tok[at:])]; ok {
			entries = append(entries, PairEntry(a, b, id))
		}
	}

	return entries
}
