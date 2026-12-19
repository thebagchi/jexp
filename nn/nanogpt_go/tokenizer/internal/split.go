package internal

// The split of a text into pieces, as the split pattern of GPT-2, which Go regexp cannot
// do (it has no look-ahead):
//
//	'(?:[sdmt]|ll|ve|re)| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s
//
// Splitter finds the first byte of all pieces at once. The classify kernel gives one bit
// for each byte and each class, and the rules of the pattern become operations on 64 bits:
//
//   - A run of white space starts a piece at its first character, and at its last one if a
//     word follows: the last space goes with the word.
//   - A letter, a digit or another character starts a piece if the character before it has
//     a different class and is not the space character.
//
// Only characters that are not ASCII, and the contractions ('s, 'll), need a loop.

import (
	"math/bits"
	"slices"
	"strings"
	"unicode"
	"unicode/utf8"

	"github.com/thebagchi/jexp/nn/nanogpt_go/simd/algo"
)

// The positions of a byte in the bit masks: byte i is bit i&WordMask of word i>>WordShift.
const (
	WordShift = 6
	WordMask  = 1<<WordShift - 1
	TopBit    = algo.TextBlock - 1
)

// NoClass is the class of a character that is not a letter, a number or white space. It
// has no mask.
const (
	NoClass = -1
)

// Rule says where a piece starts.
type Rule int

// The split rules. RuleGPT2 is the split pattern of GPT-2. With RuleWords, each ASCII white
// space character starts a piece, and only these: thus a piece is a word with the space before
// it, as in SentencePiece. The other rules are forms of the pattern of GPT-4 (split_gpt4.go).
const (
	RuleGPT2 Rule = iota
	RuleWords
	RuleGPT4
	RuleQwen2
	RuleQwen35
)

// Wide is a white space character that is not ASCII: its bytes are at to end-1.
type Wide struct {
	at, end int
}

// Splitter has the start of each piece of a text: one bit for each byte. inner has the bytes
// of the characters that are not ASCII, without their first bytes; only the modern rules use
// it.
type Splitter struct {
	text    string
	rule    Rule
	kernels *algo.Kernels
	masks   []algo.ByteMasks
	starts  []uint64
	inner   []uint64
	wide    []Wide
}

// NewSplitter gives a splitter that uses the kernels and a split rule; Reset sets its
// text.
func NewSplitter(k *algo.Kernels, rule Rule) *Splitter {
	return &Splitter{
		text:    "",
		rule:    rule,
		kernels: k,
		masks:   nil,
		starts:  nil,
		inner:   nil,
		wide:    nil,
	}
}

// RuleOf gives the split rule of a kind of vocabulary.
func RuleOf(kind Kind) Rule {
	switch kind {
	case KindSentenceBPE, KindUnigram:
		return RuleWords
	case KindGPT4:
		return RuleGPT4
	case KindQwen2:
		return RuleQwen2
	case KindQwen35:
		return RuleQwen35
	case KindChars, KindBytes, KindWordPiece, KindSuperBPE:
	}

	return RuleGPT2
}

// ClassOf gives the mask of the class of a character that is not ASCII.
func ClassOf(r rune) int {
	switch {
	case unicode.IsLetter(r):
		return algo.MaskLetter
	case unicode.IsNumber(r):
		return algo.MaskNumber
	case unicode.IsSpace(r):
		return algo.MaskSpace
	}

	return NoClass
}

// Reset finds the pieces of a text.
func (s *Splitter) Reset(text string) {
	s.text = text

	var (
		full   = len(text) / algo.TextBlock
		blocks = (len(text) + algo.TextBlock - 1) / algo.TextBlock
	)

	s.masks = slices.Grow(s.masks[:0], blocks)[:blocks]
	s.starts = slices.Grow(s.starts[:0], blocks)[:blocks]
	s.kernels.Classify(s.masks[:full], text)

	if full < blocks {
		tail := text[full*algo.TextBlock:]
		tail += strings.Repeat(" ", algo.TextBlock-len(tail))
		s.kernels.Classify(s.masks[full:], tail)
	}

	if s.rule == RuleWords {
		for b := range s.masks {
			s.starts[b] = s.masks[b][algo.MaskSpace]
		}

		return
	}

	if s.rule.Modern() {
		s.inner = slices.Grow(s.inner[:0], blocks)[:blocks]
		clear(s.inner)
		s.MarkRunes()
		s.MarkModern()
		s.MoveWide()
		s.CutNewLines()
		s.CutNumbers()

		return
	}

	s.MarkRunes()
	s.MarkStarts()
	s.MoveWide()
}

// MoveWide corrects the start bits of the white space characters that are not ASCII.
//
// Benchmark: BenchmarkSplit.
func (s *Splitter) MoveWide() {
	// The rule for the last white space of a run gives its last byte: move the bit to the
	// first byte of the character.
	for _, w := range s.wide {
		var (
			last = &s.starts[(w.end-1)>>WordShift]
			bit  = *last >> ((w.end - 1) & WordMask) & 1
		)

		*last &^= bit << ((w.end - 1) & WordMask)
		s.starts[w.at>>WordShift] |= bit << (w.at & WordMask)
	}
}

// MarkRunes sets the class bits of the characters that are not ASCII, for all their bytes.
// A byte that is not UTF-8 is a character with no class.
//
// Benchmark: BenchmarkSplit.
func (s *Splitter) MarkRunes() {
	s.wide = s.wide[:0]
	next := 0

	for b := range s.masks {
		for high := s.masks[b][algo.MaskHigh]; high != 0; high &= high - 1 {
			at := b<<WordShift + bits.TrailingZeros64(high)
			if at < next {
				continue
			}

			r, size := utf8.DecodeRuneInString(s.text[at:])
			next = at + size

			s.MarkRune(r, at, next)
		}
	}
}

// MarkRune sets the bits of a character r with the bytes at to end-1.
//
// Benchmark: BenchmarkSplit.
func (s *Splitter) MarkRune(r rune, at, end int) {
	if s.rule.Modern() {
		for i := at + 1; i < end; i++ {
			s.inner[i>>WordShift] |= 1 << (i & WordMask)
		}
	}

	class := ClassOf(r)
	if s.rule == RuleQwen35 && unicode.IsMark(r) {
		class = algo.MaskLetter
	}

	if class == NoClass {
		return
	}

	for i := at; i < end; i++ {
		s.masks[i>>WordShift].Set(class, i&WordMask)
	}

	if class == algo.MaskSpace {
		s.wide = append(s.wide, Wide{at: at, end: end})
	}
}

// MarkStarts sets the start bits from the class bits.
//
// Benchmark: BenchmarkSplit.
func (s *Splitter) MarkStarts() {
	var letter, number, other, space, blank uint64 // the masks of the block before

	for b := range s.masks {
		m := &s.masks[b]
		l, n, sp := m[algo.MaskLetter], m[algo.MaskNumber], m[algo.MaskSpace]
		o := ^(l | n | sp)

		// After the text there is white space, thus a run at the end has no last space
		// for a word.
		after := uint64(1)
		if b+1 < len(s.masks) {
			after = s.masks[b+1][algo.MaskSpace]
		}

		var (
			same  = l&Shift(l, letter) | n&Shift(n, number) | o&Shift(o, other)
			word  = ^sp &^ same &^ Shift(m[algo.MaskBlank], blank)
			first = sp &^ Shift(sp, space)
			last  = sp &^ (sp>>1 | after<<TopBit)
		)

		s.starts[b] = word | first | last
		letter, number, other, space, blank = l, n, o, sp, m[algo.MaskBlank]
	}
}

// Shift gives the mask of the bytes that come after a byte of m; before is the mask of the
// block before m.
func Shift(m, before uint64) uint64 {
	return m<<1 | before>>TopBit
}

// ClassAt tells if the byte at pos is in a class of simd/algo, for example algo.MaskNumber.
func (s *Splitter) ClassAt(pos, class int) bool {
	return s.masks[pos>>WordShift][class]>>(pos&WordMask)&1 != 0
}

// Next gives the end of the piece that starts at pos: the start of the next piece, or the
// end of the text.
func (s *Splitter) Next(pos int) int {
	if s.text[pos] == '\'' && s.rule != RuleWords {
		length := ContractionLen
		if s.rule.Modern() {
			length = FoldedLen
		}

		if n := length(s.text[pos:]); n > 0 {
			return pos + n
		}
	}

	var (
		i = pos + 1
		w = i >> WordShift
	)

	if w >= len(s.starts) {
		return len(s.text)
	}

	word := s.starts[w] >> (i & WordMask) << (i & WordMask)
	for word == 0 {
		w++
		if w == len(s.starts) {
			return len(s.text)
		}

		word = s.starts[w]
	}

	return min(w<<WordShift+bits.TrailingZeros64(word), len(s.text))
}

// ContractionLen gives the number of bytes of an English word end ('s, 'll) at the start of
// text, or 0. Such a word end is a piece of its own.
//
// Benchmark: BenchmarkSplit.
func ContractionLen(text string) int {
	for _, c := range [...]string{"'s", "'d", "'m", "'t", "'ll", "'ve", "'re"} {
		if strings.HasPrefix(text, c) {
			return len(c)
		}
	}

	return 0
}
