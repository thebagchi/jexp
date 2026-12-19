package internal

import (
	"math"
	"slices"
	"unicode/utf8"
)

// Trie finds all tokens that start at a position of a text, in one pass. Node 0 is the
// root. The children are in a PairTable: the key is the node and the next byte.
type Trie struct {
	next   PairTable
	tokens []int32
}

// NewTrie makes the trie of the tokens; the id of a token is its position. It leaves out
// the empty tokens and the bytes that are not a character of their own.
func NewTrie(tokens []string) (*Trie, error) {
	var (
		t     = &Trie{next: NewPairTable(nil), tokens: []int32{NoToken}}
		nodes = map[uint64]int32{}
	)

	var entries []uint64

	for id, tok := range tokens {
		if !utf8.ValidString(tok) || tok == "" {
			continue
		}

		node := int32(0)

		for i := range len(tok) {
			key := JoinBits(JoinBits(0, node), int32(tok[i]))

			child, ok := nodes[key]
			if !ok {
				if len(t.tokens) > IDMask {
					return nil, ErrVocabSize
				}

				child = int32(len(t.tokens)) //nolint:gosec // at most IDMask
				nodes[key] = child

				t.tokens = append(t.tokens, NoToken)
				entries = append(entries, JoinBits(key, child))
			}

			node = child
		}

		t.tokens[node] = int32(id)
	}

	t.next = NewPairTable(entries)

	return t, nil
}

// Step gives the child of a node for the next byte, or NoRank.
func (t *Trie) Step(node int32, c byte) int32 {
	return t.next.Find(node, int32(c))
}

// Longest gives the longest token at the start of text, and its number of bytes; 0 bytes if
// no token is there.
func (t *Trie) Longest(text string) (int32, int) {
	best, size := int32(NoToken), 0

	for i, node := 0, int32(0); i < len(text); i++ {
		if node = t.Step(node, text[i]); node == NoRank {
			break
		}

		if id := t.tokens[node]; id != NoToken {
			best, size = id, i+1
		}
	}

	return best, size
}

// Lattice finds the most probable split of a word into tokens (the Viterbi algorithm). For
// each position, it keeps the best split of the text before it.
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
type LatticeEnd struct {
	value float32
	start int
	id    int32
}

// NewLattice gives a lattice for the tokens of a trie.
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
func (l *Lattice) Split(word string) []LatticeEnd {
	l.Reset(len(word))

	for at := 0; at < len(word); {
		_, size := utf8.DecodeRuneInString(word[at:])
		known := false

		for i, node := at, int32(0); i < len(word); i++ {
			if node = l.trie.Step(node, word[i]); node == NoRank {
				break
			}

			if id := l.trie.tokens[node]; id != NoToken && id != l.skip {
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
func (l *Lattice) Path(end int) []LatticeEnd {
	l.path = l.path[:0]

	for at := end; at > 0; at = l.best[at].start {
		l.path = append(l.path, l.best[at])
	}

	slices.Reverse(l.path)

	return l.path
}
