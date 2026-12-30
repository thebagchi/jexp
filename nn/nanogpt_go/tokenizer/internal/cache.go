package internal

// The cache of the pieces of the BPE encoder: a piece that is not one token goes through
// the merges of AddPiece (a few pair lookups for each byte), and in a large text the same
// such pieces come again and again (names, numbers, rare words). The cache keeps the tokens
// of the last pieces, so that a piece that comes again costs one hash and one compare. The
// result does not change: the tokens of a piece depend only on the piece and the BPE.

import (
	"hash/maphash"
	"sync"
)

// The size of the cache: the number of slots (a power of 2), the most bytes of a piece and
// the most tokens of its result in a slot. A slot is 64 bytes, one cache line.
//
// Revisions:
//   - 2026-12-30 20:29: initial creation
const (
	CacheSlots = 2048
	CacheText  = 22
	CacheIDs   = 10
)

// PieceSlot is one piece and its tokens: n bytes of text (0 for an empty slot) and m ids.
//
// Revisions:
//   - 2026-12-30 20:29: initial creation
type PieceSlot struct {
	text [CacheText]byte
	n    uint8
	m    uint8
	ids  [CacheIDs]int32
}

// PieceCache is a cache of one goroutine: a slot for each value of the hash bits. A piece
// goes into the slot of its hash, in place of the piece that was there.
//
// Revisions:
//   - 2026-12-30 20:29: initial creation
type PieceCache struct {
	seed  maphash.Seed
	slots []PieceSlot
}

// NewCachePool gives a pool of empty caches for the encoders of one BPE. The caches of a
// pool share the seed of their hash.
//
// Revisions:
//   - 2026-12-30 20:29: initial creation
func NewCachePool() *sync.Pool {
	seed := maphash.MakeSeed()

	return &sync.Pool{
		New: func() any {
			return &PieceCache{seed: seed, slots: make([]PieceSlot, CacheSlots)}
		},
	}
}

// Slot gives the slot of a piece of at most CacheText bytes.
//
// Revisions:
//   - 2026-12-30 20:29: initial creation
func (c *PieceCache) Slot(piece string) *PieceSlot {
	return &c.slots[maphash.String(c.seed, piece)&(CacheSlots-1)]
}

// Find adds the tokens of piece to out if the slot s has the piece, and tells if it did.
//
// Revisions:
//   - 2026-12-30 20:29: initial creation
func (s *PieceSlot) Find(out []int32, piece string) ([]int32, bool) {
	if int(s.n) != len(piece) || string(s.text[:s.n]) != piece {
		return out, false
	}

	return append(out, s.ids[:s.m]...), true
}

// Keep puts a piece and its tokens into the slot s, if they fit; else the slot does not
// change.
//
// Revisions:
//   - 2026-12-30 20:29: initial creation
func (s *PieceSlot) Keep(piece string, ids []int32) {
	if len(piece) > CacheText || len(ids) > CacheIDs || piece == "" {
		return
	}

	s.n, s.m = uint8(len(piece)), uint8(len(ids)) //nolint:gosec // below CacheText, CacheIDs
	copy(s.text[:], piece)
	copy(s.ids[:], ids)
}
