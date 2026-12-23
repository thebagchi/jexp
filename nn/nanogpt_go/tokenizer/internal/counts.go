package internal

// The counts of all texts in the words, for the unigram trainer. The texts are a tree: a text
// is the child of the text without its last character. Thus one step to a longer text is one
// lookup with an integer key, and not the hash of the full text.

import (
	"math/bits"
	"unicode"
	"unicode/utf8"
)

// UnknownScript is the script of a character that no token can have.
//
// Revisions:
//   - 2026-12-20 22:14: initial creation
const (
	UnknownScript = -1
)

// WordChar is a character of a word: the end of its bytes, and its script.
//
// Revisions:
//   - 2026-12-20 22:14: initial creation
type WordChar struct {
	char   rune
	end    int
	script int
	space  bool
}

// TextNode is an entry of the hash table of TextCounts: the key is the text without the last
// character and this character. The node of an empty entry is 0.
//
// Revisions:
//   - 2026-12-20 22:14: initial creation
type TextNode struct {
	key  uint64
	node int
}

// TextCounts counts the valid texts (Scripts.Valid) of known characters. Node 0 is the empty
// text. It counts only the texts whose first character has the remainder part after a division
// by parts, thus more goroutines can share the work.
//
// Revisions:
//   - 2026-12-20 22:14: initial creation
//   - 2026-12-21 22:50: train the unigram tokenizer on several cores
type TextCounts struct {
	part    rune
	parts   rune
	scripts *Scripts
	known   map[string]bool
	word    []WordChar
	texts   []string
	counts  []int
	table   []TextNode
	shift   int
}

// The size of the first hash table: 2^FirstTable entries.
//
// Revisions:
//   - 2026-12-20 22:14: initial creation
const (
	FirstTable = 10
)

// NewTextCounts gives the counts of no words. known has the characters that a text can have.
// With part 0 of 1 it counts all texts.
//
// Benchmark: BenchmarkTrain.
//
// Revisions:
//   - 2026-12-20 22:14: initial creation
//   - 2026-12-21 22:50: train the unigram tokenizer on several cores
func NewTextCounts(known []string, part, parts int) *TextCounts {
	c := &TextCounts{
		part:    rune(part),  //nolint:gosec // less than parts
		parts:   rune(parts), //nolint:gosec // the number of goroutines
		scripts: NewScripts(),
		known:   make(map[string]bool, len(known)),
		word:    nil,
		texts:   []string{""},
		counts:  []int{0},
		table:   make([]TextNode, 1<<FirstTable),
		shift:   bits.UintSize - FirstTable,
	}

	for _, text := range known {
		c.known[text] = true
	}

	return c
}

// Add adds the count of a word to the count of each valid text in it.
//
// Benchmark: BenchmarkTrain.
//
// Revisions:
//   - 2026-12-20 22:14: initial creation
//   - 2026-12-21 22:50: train the unigram tokenizer on several cores
func (c *TextCounts) Add(w Word) {
	c.ReadChars(w.text)

	start := 0

	for i := range c.word {
		if c.word[i].char%c.parts == c.part {
			c.AddStarts(w, start, c.word[i:min(len(c.word), i+MaxChars)])
		}

		start = c.word[i].end
	}
}

// Pieces gives the texts that occur MinCount times and the characters. The value is the count
// times the length.
//
// Benchmark: BenchmarkTrain.
//
// Revisions:
//   - 2026-12-21 22:50: initial creation
func (c *TextCounts) Pieces() []Piece {
	var pieces []Piece

	for node, n := range c.counts {
		text := c.texts[node]
		if n >= MinCount || n > 0 && IsChar(text) {
			value := float64(n * utf8.RuneCountInString(text))
			pieces = append(pieces, Piece{text: text, value: value, rank: 0})
		}
	}

	return pieces
}

// ReadChars sets c.word to the characters of a text.
//
// Benchmark: BenchmarkTrain.
//
// Revisions:
//   - 2026-12-20 22:14: initial creation
func (c *TextCounts) ReadChars(text string) {
	c.word = c.word[:0]

	for at := 0; at < len(text); {
		var (
			r, size = utf8.DecodeRuneInString(text[at:])
			end     = at + size
			script  = UnknownScript
		)

		if c.known[text[at:end]] && (r != utf8.RuneError || size > 1) {
			script = c.scripts.ScriptOf(r)
		}

		c.word = append(c.word, WordChar{
			char:   r,
			end:    end,
			script: script,
			space:  r < utf8.RuneSelf && unicode.IsSpace(r),
		})
		at = end
	}
}

// AddStarts adds the count of a word to the texts that start at a byte of the word. chars are
// the characters from there. If a text is not valid, no longer text is valid.
//
// Benchmark: BenchmarkTrain.
//
// Revisions:
//   - 2026-12-20 22:14: initial creation
func (c *TextCounts) AddStarts(w Word, start int, chars []WordChar) {
	node, script := 0, UnknownScript

	for i, char := range chars {
		if char.script == UnknownScript {
			return
		}

		// A white space character at the start goes with all scripts.
		if i > 0 || !char.space {
			if script != UnknownScript && script != char.script {
				return
			}

			script = char.script
		}

		node = c.Child(node, char.char, w.text[start:char.end])
		c.counts[node] += w.count
	}
}

// Child gives the node of a text. Its parent is the node of the text without the last
// character r.
//
// Benchmark: BenchmarkTrain.
//
// Revisions:
//   - 2026-12-20 22:14: initial creation
func (c *TextCounts) Child(parent int, r rune, text string) int {
	var (
		key  = uint64(parent)<<IDBits | uint64(r) //nolint:gosec // both are >= 0
		mask = uint64(len(c.table)) - 1
	)

	for i := key * HashFactor >> c.shift; ; i = (i + 1) & mask {
		e := &c.table[i]
		if e.key == key && e.node != 0 {
			return e.node
		}

		if e.node == 0 {
			node := len(c.texts)
			*e = TextNode{key: key, node: node}

			c.texts = append(c.texts, text)
			c.counts = append(c.counts, 0)

			if 2*node > len(c.table) {
				c.Grow()
			}

			return node
		}
	}
}

// Grow makes the hash table two times larger.
//
// Benchmark: BenchmarkTrain.
//
// Revisions:
//   - 2026-12-20 22:14: initial creation
func (c *TextCounts) Grow() {
	old := c.table
	c.table = make([]TextNode, len(old)+len(old))
	c.shift--

	mask := uint64(len(c.table)) - 1

	for _, e := range old {
		if e.node == 0 {
			continue
		}

		i := e.key * HashFactor >> c.shift
		for c.table[i].node != 0 {
			i = (i + 1) & mask
		}

		c.table[i] = e
	}
}
