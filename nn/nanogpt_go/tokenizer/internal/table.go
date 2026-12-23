package internal

// The hash tables of the encoder. Both have integer keys and one array of entries. A Go map
// with string keys has to hash the string and to compare it with the stored string.
//
//   - WordTable has a linear search, so that most lookups read one cache line.
//   - PairTable has two places for each key (a cuckoo table), thus a lookup has no loop and
//     no branch. Many pairs are not in the table, and the CPU can not predict which ones.

import (
	"encoding/binary"
	"errors"
	"fmt"
	"math/bits"
)

// ErrVocabSize is the error for a vocabulary with too many tokens for a PairTable.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
var (
	ErrVocabSize = errors.New("too many tokens in the vocabulary")
)

// The layout of an entry of PairTable: the two ids and the id of the joined token, IDBits
// bits each. NoEntry is an empty entry: no real entry has its top bit set.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
const (
	IDBits  = 21
	IDMask  = 1<<IDBits - 1
	NoEntry = 1 << TopBit
)

// HashFactor is the multiplier of the hash functions: 2^64 divided by the golden ratio.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
const (
	HashFactor = 0x9e3779b97f4a7c15
)

// WordBytes is the number of bytes in a part of a WordKey. A key has two parts.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
//   - 2026-12-20 20:39: build the vocabulary faster
const (
	WordBytes = 8
	MaxWord   = 2 * WordBytes
	ByteBits  = 8
	WordBits  = WordBytes * ByteBits
)

// SpareKeys sets the size of a table: one entry more for each SpareKeys keys. Then at least
// 25% of the entries stay empty.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
const (
	SpareKeys = 3
)

// TableBits gives log2 of the number of entries of a table for n keys.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func TableBits(n int) int {
	return bits.Len(uint(n + n/SpareKeys))
}

// MaxMoves is the number of entries that NewPairTable moves for a new entry before it starts
// again with a different factor. SecondShift selects the bits of a hash for the second place.
//
// Revisions:
//   - 2026-12-20 21:07: initial creation
const (
	MaxMoves    = 500
	SecondShift = 24
)

// PairTable gives the token that two tokens make together. Each entry is in one of the two
// places of its key.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
//   - 2026-12-20 21:07: find token pairs without a loop
type PairTable struct {
	entries []uint64
	factor  uint64
	shift   int
}

// NewPairTable makes the table of a list of entries (PairEntry). If some have the same pair,
// it keeps the first one. Less than half of the places are full, thus almost always one of
// the first factors is good.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
//   - 2026-12-19 10:31: quantized matrices, Q1_0, SWAR decoders, var blocks
//   - 2026-12-20 21:07: find token pairs without a loop
func NewPairTable(entries []uint64) PairTable {
	var (
		size = bits.Len(uint(len(entries) + len(entries)))
		t    = PairTable{
			entries: make([]uint64, 1<<size),
			factor:  HashFactor,
			shift:   bits.UintSize - size,
		}
	)

	for !t.Fill(entries) {
		t.factor *= HashFactor
	}

	return t
}

// Fill puts the entries into the empty table. It gives false if one has no place.
//
// Benchmark: BenchmarkNewVocab.
//
// Revisions:
//   - 2026-12-20 21:07: initial creation
func (t *PairTable) Fill(entries []uint64) bool {
	for i := range t.entries {
		t.entries[i] = NoEntry
	}

	for _, e := range entries {
		key := e >> IDBits

		first, second := t.Places(key)
		if t.entries[first]>>IDBits == key || t.entries[second]>>IDBits == key {
			continue
		}

		place := first
		if t.entries[first] != NoEntry {
			place = second
		}

		if !t.Put(e, place) {
			return false
		}
	}

	return true
}

// Put puts an entry into a place. The entry that was there moves to its other place, and so
// on. It gives false after MaxMoves moves.
//
// Benchmark: BenchmarkNewVocab.
//
// Revisions:
//   - 2026-12-20 21:07: initial creation
func (t *PairTable) Put(e, place uint64) bool {
	for range MaxMoves {
		e, t.entries[place] = t.entries[place], e
		if e == NoEntry {
			return true
		}

		first, second := t.Places(e >> IDBits)
		place ^= first ^ second
	}

	return false
}

// Places gives the two places of a key. They can be equal.
//
// Revisions:
//   - 2026-12-20 21:07: initial creation
func (t *PairTable) Places(key uint64) (uint64, uint64) {
	hash := key * t.factor

	return hash >> t.shift, hash << SecondShift >> t.shift
}

// JoinBits puts a token id after the bits of a key. An id is never negative.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func JoinBits(key uint64, id int32) uint64 {
	return key<<IDBits | uint64(id) //nolint:gosec // 0 <= id < 2^IDBits
}

// PairEntry gives the entry for the tokens a and b that make the token id.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func PairEntry(a, b, id int32) uint64 {
	return JoinBits(JoinBits(JoinBits(0, a), b), id)
}

// PairOf gives the tokens a and b of an entry, and the token id that they make.
//
// Revisions:
//   - 2026-12-18 00:17: initial creation
func PairOf(e uint64) (int32, int32, int32) {
	a, b := e>>(IDBits+IDBits)&IDMask, e>>IDBits&IDMask

	return int32(a), int32(b), int32(e & IDMask)
}

// Find gives the token that the tokens a and b make, or NoRank. The entry of the pair has the
// bits of key, thus the XOR of the two is the id. For all other entries it is more than IDMask.
// The function is small enough for the compiler to put it into its callers.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
//   - 2026-12-20 21:07: find token pairs without a loop
func (t *PairTable) Find(a, b int32) int32 {
	var (
		pair          = uint64(a)<<IDBits | uint64(b) //nolint:gosec // ids are >= 0
		first, second = t.Places(pair)
		key           = pair << IDBits
		id            = min(t.entries[first]^key, t.entries[second]^key)
	)

	if id > IDMask {
		id = NoRank
	}

	return int32(id)
}

// WordKey is a piece of at most MaxWord bytes as integers: the bytes in little-endian
// order with zeros after the end, and the length.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
type WordKey struct {
	lo, hi uint64
	n      int
}

// WordEntry is an entry of WordTable: the key and the token id. An empty entry has the
// length 0.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
type WordEntry struct {
	key WordKey
	id  int32
}

// WordTable gives the token of a piece of at most MaxWord bytes.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
type WordTable struct {
	entries []WordEntry
	mask    uint64
	shift   int
}

// NewWordTable makes the table of the tokens; the id of a token is its position. It
// leaves out the tokens with more than MaxWord bytes.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
//   - 2026-12-19 10:31: quantized matrices, Q1_0, SWAR decoders, var blocks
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
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
const (
	HashFold = 32
)

// Hash gives the hash of a key; the top bits are the best.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func (k *WordKey) Hash() uint64 {
	h := k.lo * HashFactor
	h ^= h>>HashFold ^ k.hi

	return h * HashFactor
}

// Find gives the token of a key.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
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
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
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
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
//   - 2026-12-19 10:31: quantized matrices, Q1_0, SWAR decoders, var blocks
//   - 2026-12-19 21:41: a benchmark for each function, convention check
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
//
// Revisions:
//   - 2026-12-20 20:39: initial creation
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
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
//   - 2026-12-20 20:39: build the vocabulary faster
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
//
// Revisions:
//   - 2026-12-20 20:39: initial creation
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
//
// Revisions:
//   - 2026-12-20 20:39: initial creation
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
