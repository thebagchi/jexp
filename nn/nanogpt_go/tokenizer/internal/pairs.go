package internal

// The pairs of the trainers that join tokens (train_bpe.go): a hash table that gives a number
// to each pair, and the queue that gives the best pair first.
//
// The queue does not hold the texts of the pairs. An item has the count, the number of
// characters and the first bytes of the text as integers. The two texts are necessary only if
// these integers are equal.

import (
	"bytes"
	"cmp"
	"encoding/binary"
	"math/bits"
	"unicode/utf8"
)

// Pair is a pair of tokens that are next to each other. For WordPiece, inside tells if the
// pair is not at the start of a word.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
type Pair struct {
	a, b   int32
	inside bool
}

// Key gives the pair as an integer that is not 0.
//
// Revisions:
//   - 2026-12-21 22:15: initial creation
func (p Pair) Key() uint64 {
	key := JoinBits(JoinBits(1, p.a), p.b)

	if p.inside {
		key |= NoEntry
	}

	return key
}

// PairNumbers gives a number to each key: 0, 1, 2 and so on. It is a hash table with a linear
// search. An entry with the key 0 is empty.
//
// Revisions:
//   - 2026-12-21 22:15: initial creation
type PairNumbers struct {
	entries []NumberEntry
	used    int
	shift   int
}

// NumberEntry is an entry of PairNumbers.
//
// Revisions:
//   - 2026-12-21 22:15: initial creation
type NumberEntry struct {
	key    uint64
	number int32
}

// NumberBits is log2 of the number of entries of a new PairNumbers.
//
// Revisions:
//   - 2026-12-21 22:15: initial creation
const (
	NumberBits = 12
)

// NewPairNumbers makes an empty table with 1 << size entries.
//
// Revisions:
//   - 2026-12-21 22:15: initial creation
func NewPairNumbers(size int) PairNumbers {
	return PairNumbers{
		entries: make([]NumberEntry, 1<<size),
		used:    0,
		shift:   bits.UintSize - size,
	}
}

// Place gives the entry of a key: the one with the key, or the empty one for it.
//
// Benchmark: BenchmarkPairNumbers.
//
// Revisions:
//   - 2026-12-21 22:15: initial creation
func (n *PairNumbers) Place(key uint64) *NumberEntry {
	mask := uint64(len(n.entries) - 1) //nolint:gosec // never empty

	for i := key * HashFactor >> n.shift; ; i = (i + 1) & mask {
		e := &n.entries[i]
		if e.key == key || e.key == 0 {
			return e
		}
	}
}

// Number gives the number of a key. A new key gets the next number.
//
// Revisions:
//   - 2026-12-21 22:15: initial creation
func (n *PairNumbers) Number(key uint64) int32 {
	e := n.Place(key)
	if e.key == key {
		return e.number
	}

	*e = NumberEntry{key: key, number: int32(n.used)} //nolint:gosec // less than the positions
	number := e.number
	n.used++

	if n.used > n.Limit() {
		n.Grow()
	}

	return number
}

// Limit gives the number of keys that the table can have before it grows: half of the entries.
//
// Revisions:
//   - 2026-12-21 22:15: initial creation
func (n *PairNumbers) Limit() int {
	return len(n.entries) / 2 //nolint:mnd // half
}

// Grow makes the table two times as large.
//
// Benchmark: BenchmarkPairNumbers.
//
// Revisions:
//   - 2026-12-21 22:15: initial creation
func (n *PairNumbers) Grow() {
	more := NewPairNumbers(bits.UintSize - n.shift + 1)
	more.used = n.used

	for _, e := range n.entries {
		if e.key != 0 {
			*more.Place(e.key) = e
		}
	}

	*n = more
}

// QueueItem is a pair in the queue: order has the count when it came in, and the number of
// characters (fewer characters give a larger order); text has the first bytes, or 0 for a text of
// MaxRunes characters or more: there the number of characters comes first.
//
// Revisions:
//   - 2026-12-21 22:15: initial creation
type QueueItem struct {
	order, text uint64
	pair        int32
}

// The layout of the order of an item: the count, then MaxRunes minus the number of
// characters. More characters than MaxRunes count as MaxRunes.
//
// Revisions:
//   - 2026-12-21 22:15: initial creation
const (
	RuneBits = 16
	MaxRunes = 1<<RuneBits - 1
)

// NewQueueItem gives the item for a pair with a count and a text.
//
// Revisions:
//   - 2026-12-21 22:15: initial creation
func NewQueueItem(pair int32, count int, text []byte) QueueItem {
	var (
		first [WordBytes]byte
		runes = min(utf8.RuneCount(text), MaxRunes)
	)

	if runes < MaxRunes {
		copy(first[:], text)
	}

	return QueueItem{
		order: uint64(count)<<RuneBits | uint64(MaxRunes-runes), //nolint:gosec // >= 0
		text:  binary.BigEndian.Uint64(first[:]),
		pair:  pair,
	}
}

// Count gives the count of the item.
//
// Revisions:
//   - 2026-12-21 22:15: initial creation
func (q *QueueItem) Count() int {
	return int(q.order >> RuneBits)
}

// WithCount gives the item with a different count.
//
// Revisions:
//   - 2026-12-21 22:15: initial creation
func (q *QueueItem) WithCount(count int) QueueItem {
	item := *q
	item.order = uint64(count)<<RuneBits | q.order&MaxRunes //nolint:gosec // >= 0

	return item
}

// PairQueue is a heap: item i is better than its two children, the items 2i+1 and 2i+2.
// compare gives the order of two pairs with equal integers.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
//   - 2026-12-21 22:15: train SuperBPE and the other pair tokenizers faster
type PairQueue struct {
	items   []QueueItem
	compare func(x, y int32) int
}

// Better tells if item x comes before item y.
//
// Revisions:
//   - 2026-12-21 22:15: initial creation
func (q *PairQueue) Better(x, y *QueueItem) bool {
	if x.order != y.order {
		return x.order > y.order
	}

	if x.text != y.text {
		return x.text < y.text
	}

	return q.compare(x.pair, y.pair) < 0
}

// Push adds an item. It moves the worse parents of its place down.
//
// Benchmark: BenchmarkPairQueue.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
//   - 2026-12-21 22:15: train SuperBPE and the other pair tokenizers faster
func (q *PairQueue) Push(item QueueItem) {
	q.items = append(q.items, item)
	at := len(q.items) - 1

	for at > 0 {
		parent := (at - 1) / 2 //nolint:mnd // two children
		if !q.Better(&item, &q.items[parent]) {
			break
		}

		q.items[at] = q.items[parent]
		at = parent
	}

	q.items[at] = item
}

// Pop removes the best item. The queue must not be empty.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
//   - 2026-12-19 10:31: quantized matrices, Q1_0, SWAR decoders, var blocks
//   - 2026-12-21 22:15: train SuperBPE and the other pair tokenizers faster
func (q *PairQueue) Pop() QueueItem {
	var (
		best = q.items[0]
		last = len(q.items) - 1
		item = q.items[last]
	)

	q.items = q.items[:last]
	if last > 0 {
		q.Sink(item)
	}

	return best
}

// Sink puts an item in place of the first one. It moves the better children up.
//
// Benchmark: BenchmarkPairQueue.
//
// Revisions:
//   - 2026-12-21 22:15: initial creation
func (q *PairQueue) Sink(item QueueItem) {
	at := 0

	for {
		child := at + at + 1
		if child >= len(q.items) {
			break
		}

		if child+1 < len(q.items) && q.Better(&q.items[child+1], &q.items[child]) {
			child++
		}

		if !q.Better(&q.items[child], &item) {
			break
		}

		q.items[at] = q.items[child]
		at = child
	}

	q.items[at] = item
}

// CompareTexts gives the order of two texts: the shortest one first, then the order of the
// bytes.
//
// Revisions:
//   - 2026-12-21 22:15: initial creation
func CompareTexts(x, y []byte) int {
	return cmp.Or(utf8.RuneCount(x)-utf8.RuneCount(y), bytes.Compare(x, y))
}
