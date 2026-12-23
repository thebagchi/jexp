package internal

import (
	"cmp"
	"math"
	"math/bits"
	"slices"
	"strings"
	"unicode/utf8"
)

// The layout of a Node: the token id in the low half, then the base of the children, then
// the label. The label is the byte of the node plus 1; an empty place has the label 0.
// RootLabel is no byte, thus no step goes to the root.
//
// Revisions:
//   - 2026-12-20 21:21: initial creation
const (
	LabelBits  = 9
	BaseShift  = 32
	LabelShift = bits.UintSize - LabelBits
	BaseMask   = 1<<(LabelShift-BaseShift) - 1
	RootLabel  = 1<<LabelBits - 1
)

// Node is a node of a Trie.
//
// Revisions:
//   - 2026-12-20 21:21: initial creation
type Node uint64

// NewNode gives a node without children.
//
// Revisions:
//   - 2026-12-20 21:21: initial creation
func NewNode(label int, id int32) Node {
	return Node(label)<<LabelShift | Node(uint32(id)) //nolint:gosec // the id can be NoToken
}

// Token gives the token that ends at the node, or NoToken.
//
// Revisions:
//   - 2026-12-20 21:21: initial creation
func (n Node) Token() int32 {
	return int32(uint32(n)) //nolint:gosec // the low half is the id
}

// Trie finds all tokens that start at a position of a text, in one pass. It is a double-array
// trie: the child of a node for the byte c is at the place base XOR c, thus one step reads one
// node. All nodes have different bases, thus the label of a place shows if the child is from
// this node. The base 0 is for the nodes without children. Place 0 has the root.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
//   - 2026-12-20 21:21: double-array trie for unigram and WordPiece
type Trie struct {
	nodes []Node
}

// NewTrie makes the trie of the tokens; the id of a token is its position. It leaves out
// the empty tokens and the bytes that are not a character of their own.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
//   - 2026-12-19 10:31: quantized matrices, Q1_0, SWAR decoders, var blocks
//   - 2026-12-20 21:21: double-array trie for unigram and WordPiece
//   - 2026-12-21 22:50: train the unigram tokenizer on several cores
func NewTrie(tokens []string) (*Trie, error) {
	return NewSortedTrie(tokens, SortedIDs(tokens))
}

// NewSortedTrie makes the trie of the tokens with the ids. The ids are in the order of the
// texts of the tokens.
//
// Benchmark: BenchmarkNewVocab, BenchmarkTrain.
//
// Revisions:
//   - 2026-12-21 22:50: initial creation
func NewSortedTrie(tokens []string, ids []int32) (*Trie, error) {
	b := NewTrieBuilder(tokens, ids)

	for len(b.work) > 0 {
		w := b.work[len(b.work)-1]
		b.work = b.work[:len(b.work)-1]

		if err := b.AddChildren(w); err != nil {
			return nil, err
		}
	}

	return &Trie{nodes: b.nodes}, nil
}

// Root gives the node of the empty text.
//
// Revisions:
//   - 2026-12-20 21:21: initial creation
func (t *Trie) Root() Node {
	return t.nodes[0]
}

// Step gives the child of a node for the next byte, and false if there is none.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
//   - 2026-12-20 21:21: double-array trie for unigram and WordPiece
func (t *Trie) Step(node Node, c byte) (Node, bool) {
	next := t.nodes[node>>BaseShift&BaseMask^Node(c)]

	return next, next>>LabelShift == Node(c)+1
}

// A TrieBuilder has one bit for each place, in groups of PlaceBits. It looks for the children
// of a node in the last SearchGroups groups. A larger number gives a smaller trie in more time.
//
// Revisions:
//   - 2026-12-20 21:21: initial creation
const (
	PlaceBits    = 64
	ByteGroups   = ByteValues / PlaceBits
	SearchGroups = 4 * ByteGroups
)

// TrieBuilder makes a Trie. texts are the sorted tokens, and ids their ids.
//
// Revisions:
//   - 2026-12-20 21:21: initial creation
type TrieBuilder struct {
	texts []string
	ids   []int32
	nodes []Node
	// used tells which bases have a node.
	used []bool
	// free has a bit for each empty place.
	free []uint64
	// labels are the bytes of the children of the current node.
	labels []byte
	work   []TrieWork
}

// TrieWork is a node that has no children yet. The texts from lo to hi go through it, and
// they are longer than depth bytes.
//
// Revisions:
//   - 2026-12-20 21:21: initial creation
type TrieWork struct {
	place, lo, hi, depth int
}

// SortedIDs gives the ids of the tokens that a trie can have, in the order of the texts. Equal
// tokens stay in the order of their ids.
//
// Benchmark: BenchmarkNewVocab.
//
// Revisions:
//   - 2026-12-21 22:50: initial creation
func SortedIDs(tokens []string) []int32 {
	ids := make([]int32, 0, len(tokens))

	for id, tok := range tokens {
		if tok != "" && utf8.ValidString(tok) {
			ids = append(ids, int32(id))
		}
	}

	slices.SortFunc(ids, func(x, y int32) int {
		return cmp.Or(strings.Compare(tokens[x], tokens[y]), cmp.Compare(x, y))
	})

	return ids
}

// NewTrieBuilder gives a builder with the root. The ids are in the order of the texts.
//
// Benchmark: BenchmarkNewVocab.
//
// Revisions:
//   - 2026-12-20 21:21: initial creation
//   - 2026-12-21 22:50: train the unigram tokenizer on several cores
func NewTrieBuilder(tokens []string, ids []int32) *TrieBuilder {
	b := &TrieBuilder{
		texts:  make([]string, 0, len(ids)),
		ids:    ids,
		nodes:  nil,
		used:   nil,
		free:   nil,
		labels: nil,
		work:   nil,
	}

	for _, id := range b.ids {
		b.texts = append(b.texts, tokens[id])
	}

	b.Grow()
	b.Put(0, NewNode(RootLabel, NoToken))
	b.used[0] = true

	if len(b.texts) > 0 {
		b.work = append(b.work, TrieWork{place: 0, lo: 0, hi: len(b.texts), depth: 0})
	}

	return b
}

// Grow adds ByteValues empty places.
//
// Benchmark: BenchmarkNewVocab.
//
// Revisions:
//   - 2026-12-20 21:21: initial creation
func (b *TrieBuilder) Grow() {
	b.nodes = append(b.nodes, make([]Node, ByteValues)...)
	b.used = append(b.used, make([]bool, ByteValues)...)

	for range ByteGroups {
		b.free = append(b.free, math.MaxUint64)
	}
}

// Put puts a node into an empty place.
//
// Revisions:
//   - 2026-12-20 21:21: initial creation
func (b *TrieBuilder) Put(place int, node Node) {
	b.nodes[place] = node
	b.free[place/PlaceBits] &^= 1 << (place % PlaceBits)
}

// AddChildren adds the children of a node.
//
// Benchmark: BenchmarkNewVocab.
//
// Revisions:
//   - 2026-12-20 21:21: initial creation
func (b *TrieBuilder) AddChildren(w TrieWork) error {
	b.labels = b.labels[:0]

	for _, text := range b.texts[w.lo:w.hi] {
		c := text[w.depth]
		if len(b.labels) == 0 || b.labels[len(b.labels)-1] != c {
			b.labels = append(b.labels, c)
		}
	}

	base := b.FindBase(b.labels)
	if base > BaseMask {
		return ErrVocabSize
	}

	b.used[base] = true
	b.nodes[w.place] |= Node(base) << BaseShift //nolint:gosec // at most BaseMask

	for w.lo < w.hi {
		w.lo = b.AddChild(base, w)
	}

	return nil
}

// AddChild adds the child of a node for the first text of w. It gives the position of the
// first text that does not go through this child.
//
// Benchmark: BenchmarkNewVocab.
//
// Revisions:
//   - 2026-12-20 21:21: initial creation
func (b *TrieBuilder) AddChild(base int, w TrieWork) int {
	var (
		c     = b.texts[w.lo][w.depth]
		id    = int32(NoToken)
		child = TrieWork{place: base ^ int(c), lo: w.lo, hi: w.lo, depth: w.depth + 1}
	)

	for child.hi < w.hi && b.texts[child.hi][w.depth] == c {
		child.hi++
	}

	// The texts that end at the child are the first ones.
	for child.lo < child.hi && len(b.texts[child.lo]) == child.depth {
		id = b.ids[child.lo]
		child.lo++
	}

	b.Put(child.place, NewNode(int(c)+1, id))

	if child.lo < child.hi {
		b.work = append(b.work, child)
	}

	return child.hi
}

// FindBase gives a base that no node has, with an empty place for each label.
//
// Benchmark: BenchmarkNewVocab.
//
// Revisions:
//   - 2026-12-20 21:21: initial creation
func (b *TrieBuilder) FindBase(labels []byte) int {
	for group := max(0, len(b.free)-SearchGroups); group < len(b.free); group++ {
		for free := b.free[group]; free != 0; free &= free - 1 {
			place := group*PlaceBits + bits.TrailingZeros64(free)
			if base := place ^ int(labels[0]); b.IsFree(base, labels) {
				return base
			}
		}
	}

	base := len(b.nodes)
	b.Grow()

	return base
}

// IsFree tells if a base has no node and an empty place for each label.
//
// Benchmark: BenchmarkNewVocab.
//
// Revisions:
//   - 2026-12-20 21:21: initial creation
func (b *TrieBuilder) IsFree(base int, labels []byte) bool {
	if b.used[base] {
		return false
	}

	for _, c := range labels {
		if b.nodes[base^int(c)] != 0 {
			return false
		}
	}

	return true
}

// Longest gives the longest token at the start of text, and its number of bytes; 0 bytes if
// no token is there.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
//   - 2026-12-20 21:21: double-array trie for unigram and WordPiece
func (t *Trie) Longest(text string) (int32, int) {
	best, size, node := int32(NoToken), 0, t.Root()

	for i := range len(text) {
		child, ok := t.Step(node, text[i])
		if !ok {
			break
		}

		node = child
		if id := node.Token(); id != NoToken {
			best, size = id, i+1
		}
	}

	return best, size
}

// Lattice finds the most probable split of a word into tokens (the Viterbi algorithm). For
// each position, it keeps the best split of the text before it.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
type Lattice struct {
	trie   *Trie
	values []float32
	// unknown is the value of a character that is not a token.
	unknown float32
	// skip is a token that the split must not use, or NoToken.
	skip int32
	best []LatticeEnd
	path []LatticeEnd
}

// LatticeEnd is the best split of the text before a position: its value, and the start and
// the id of its last token. The id is NoToken for a character that is not a token.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
type LatticeEnd struct {
	value float32
	start int
	id    int32
}

// NewLattice gives a lattice for the tokens of a trie.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func NewLattice(trie *Trie, values []float32, unknown float32) *Lattice {
	return &Lattice{
		trie:    trie,
		values:  values,
		unknown: unknown,
		skip:    NoToken,
		best:    nil,
		path:    nil,
	}
}

// Split gives the tokens of the best split of a word. The result is valid until the next
// call.
//
// Benchmark: BenchmarkEncodeKind.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
//   - 2026-12-19 21:41: a benchmark for each function, convention check
//   - 2026-12-20 21:21: double-array trie for unigram and WordPiece
func (l *Lattice) Split(word string) []LatticeEnd {
	l.Reset(len(word))

	for at := 0; at < len(word); {
		_, size := utf8.DecodeRuneInString(word[at:])
		known := false

		for i, node := at, l.trie.Root(); i < len(word); i++ {
			child, ok := l.trie.Step(node, word[i])
			if !ok {
				break
			}

			node = child
			if id := node.Token(); id != NoToken && id != l.skip {
				l.Try(i+1, at, id)

				known = known || i+1 == at+size
			}
		}

		if !known {
			l.Try(at+size, at, NoToken)
		}

		at += size
	}

	return l.Path(len(word))
}

// Reset prepares the lattice for a word of n bytes.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func (l *Lattice) Reset(n int) {
	l.best = append(l.best[:0], LatticeEnd{value: 0, start: 0, id: NoToken})
	for range n {
		l.best = append(l.best, LatticeEnd{
			value: float32(math.Inf(-1)),
			start: 0,
			id:    NoToken,
		})
	}
}

// Try keeps the token id from start to end if it gives a better split of the text before
// end.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func (l *Lattice) Try(end, start int, id int32) {
	value := l.best[start].value + l.unknown
	if id != NoToken {
		value = l.best[start].value + l.values[id]
	}

	if value > l.best[end].value {
		l.best[end] = LatticeEnd{value: value, start: start, id: id}
	}
}

// Path gives the tokens of the best split of the text before end.
//
// Benchmark: BenchmarkEncodeKind.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
//   - 2026-12-19 21:41: a benchmark for each function, convention check
func (l *Lattice) Path(end int) []LatticeEnd {
	l.path = l.path[:0]

	for at := end; at > 0; at = l.best[at].start {
		l.path = append(l.path, l.best[at])
	}

	slices.Reverse(l.path)

	return l.path
}
