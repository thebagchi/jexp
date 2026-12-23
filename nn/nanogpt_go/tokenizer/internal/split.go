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
	"iter"
	"math/bits"
	"slices"
	"strings"
	"unicode/utf8"

	"github.com/thebagchi/jexp/nn/nanogpt_go/simd/algo"
)

// The positions of a byte in the bit masks: byte i is bit i&WordMask of word i>>WordShift.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
const (
	WordShift = 6
	WordMask  = 1<<WordShift - 1
	TopBit    = algo.TextBlock - 1
)

// Rule says where a piece starts.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
type Rule int

// The split rules. RuleGPT2 is the split pattern of GPT-2. With RuleWords, each ASCII white
// space character starts a piece, and only these: thus a piece is a word with the space before
// it, as in SentencePiece. The other rules are forms of the pattern of GPT-4 (split_gpt4.go).
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
//   - 2026-12-18 00:17: Add SuperBPE and the GPT-4 and Qwen split rules
const (
	RuleGPT2 Rule = iota
	RuleWords
	RuleGPT4
	RuleQwen2
	RuleQwen35
)

// Wide is a white space character that is not ASCII: its bytes are at to end-1.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
type Wide struct {
	at, end int
}

// Splitter has the start of each piece of a text: one bit for each byte. inner has the bytes
// of the characters that are not ASCII, without their first bytes; only the modern rules use
// it.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
//   - 2026-12-18 00:17: Add SuperBPE and the GPT-4 and Qwen split rules
//   - 2026-12-20 21:44: split text with wide characters faster
type Splitter struct {
	text    string
	rule    Rule
	kernels *algo.Kernels
	classes func() *RuneClasses
	masks   []algo.ByteMasks
	starts  []uint64
	inner   []uint64
	wide    []Wide
}

// NewSplitter gives a splitter that uses the kernels, a split rule and the classes of
// LazyClasses (nil for RuleWords, which does not use them); Reset sets its text.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
//   - 2026-12-18 00:17: Add SuperBPE and the GPT-4 and Qwen split rules
//   - 2026-12-20 21:44: split text with wide characters faster
func NewSplitter(k *algo.Kernels, rule Rule, classes func() *RuneClasses) *Splitter {
	return &Splitter{
		text:    "",
		rule:    rule,
		kernels: k,
		classes: classes,
		masks:   nil,
		starts:  nil,
		inner:   nil,
		wide:    nil,
	}
}

// RuleOf gives the split rule of a kind of vocabulary.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
//   - 2026-12-18 00:17: Add SuperBPE and the GPT-4 and Qwen split rules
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

// Reset finds the pieces of a text; Pieces and Next give them.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
//   - 2026-12-18 00:17: Add SuperBPE and the GPT-4 and Qwen split rules
//   - 2026-12-19 10:31: quantized matrices, Q1_0, SWAR decoders, var blocks
//   - 2026-12-22 11:19: split the text into pieces faster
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
		s.MarkContractions()

		return
	}

	s.MarkRunes()
	s.MarkStarts()
	s.MoveWide()
	s.MarkContractions()
}

// MoveWide corrects the start bits of the white space characters that are not ASCII.
//
// Benchmark: BenchmarkSplit.
//
// Revisions:
//   - 2026-12-18 00:17: initial creation
//   - 2026-12-19 10:31: quantized matrices, Q1_0, SWAR decoders, var blocks
//   - 2026-12-19 21:41: a benchmark for each function, convention check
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
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
//   - 2026-12-18 00:17: Add SuperBPE and the GPT-4 and Qwen split rules
//   - 2026-12-19 21:41: a benchmark for each function, convention check
//   - 2026-12-20 21:44: split text with wide characters faster
func (s *Splitter) MarkRunes() {
	s.wide = s.wide[:0]

	for b := range s.masks {
		// The first bits can be the last bytes of a character of the block before. These
		// are not UTF-8 without their first byte, thus they change nothing.
		high := s.masks[b][algo.MaskHigh]
		if high == 0 {
			continue
		}

		for classes := s.classes(); high != 0; {
			var (
				i       = bits.TrailingZeros64(high)
				at      = b<<WordShift + i
				r, size = utf8.DecodeRuneInString(s.text[at:])
			)

			s.MarkRune(classes.Of(r), at, size)

			high = high >> (i + size) << (i + size)
		}
	}
}

// RunBits gives the bits of a run that starts at a position of the text: in the block of the
// position, and in the block after it.
//
// Revisions:
//   - 2026-12-20 21:44: initial creation
func RunBits(run uint64, at int) (uint64, uint64) {
	i := at & WordMask

	return run << i, run >> (algo.TextBlock - i)
}

// MarkRune sets the bits of a character at a position, with its value in RuneClasses and its
// number of bytes.
//
// Revisions:
//   - 2026-12-18 00:17: initial creation
//   - 2026-12-19 21:41: a benchmark for each function, convention check
//   - 2026-12-20 21:44: split text with wide characters faster
func (s *Splitter) MarkRune(value uint8, at, size int) {
	run := uint64(1)<<size - 1

	if s.rule.Modern() {
		low, high := RunBits(run-1, at)
		s.inner[at>>WordShift] |= low
		s.inner[(at+size-1)>>WordShift] |= high
	}

	if value == MarkValue && s.rule == RuleQwen35 {
		value = LetterValue
	}

	if value == NoValue || value == MarkValue {
		return
	}

	low, high := RunBits(run, at)
	s.masks[at>>WordShift][value-1] |= low
	s.masks[(at+size-1)>>WordShift][value-1] |= high

	if value == SpaceValue {
		s.wide = append(s.wide, Wide{at: at, end: at + size})
	}
}

// MarkStarts sets the start bits from the class bits.
//
// Benchmark: BenchmarkSplit.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
//   - 2026-12-19 10:31: quantized matrices, Q1_0, SWAR decoders, var blocks
//   - 2026-12-19 21:41: a benchmark for each function, convention check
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
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func Shift(m, before uint64) uint64 {
	return m<<1 | before>>TopBit
}

// ClassAt tells if the byte at pos is in a class of simd/algo, for example algo.MaskNumber.
//
// Revisions:
//   - 2026-12-18 00:17: initial creation
func (s *Splitter) ClassAt(pos, class int) bool {
	return s.masks[pos>>WordShift][class]>>(pos&WordMask)&1 != 0
}

// Pieces gives the start and the end of each piece of the text, in order.
//
// Benchmark: BenchmarkSplit.
//
// Revisions:
//   - 2026-12-22 11:19: initial creation
func (s *Splitter) Pieces() iter.Seq2[int, int] {
	return func(yield func(int, int) bool) {
		var (
			n    = len(s.text)
			at   = 0
			skip = uint64(1) // the first piece starts at 0
		)

		for w, word := range s.starts {
			for word &^= skip; word != 0; word &= word - 1 {
				end := w<<WordShift + bits.TrailingZeros64(word)
				if end >= n {
					break
				}

				if !yield(at, end) {
					return
				}

				at = end
			}

			skip = 0
		}

		if at < n {
			yield(at, n)
		}
	}
}

// Next gives the end of the piece that starts at pos: the start of the next piece, or the
// end of the text. Pieces is faster for a loop over all pieces.
//
// Benchmark: BenchmarkEncodeKind (unigram).
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
//   - 2026-12-18 00:17: Add SuperBPE and the GPT-4 and Qwen split rules
//   - 2026-12-19 10:31: quantized matrices, Q1_0, SWAR decoders, var blocks
//   - 2026-12-22 11:19: split the text into pieces faster
func (s *Splitter) Next(pos int) int {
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

// MarkContractions makes each English word end ('s, 'll) at the start of a piece a piece of
// its own: no piece starts inside it, and a piece starts after it. A word end has only
// letters after the quote, thus a quote is never inside the word end before it.
//
// Benchmark: BenchmarkSplit.
//
// Revisions:
//   - 2026-12-22 11:19: initial creation
func (s *Splitter) MarkContractions() {
	length := ContractionLen
	if s.rule.Modern() {
		length = FoldedLen
	}

	for at := strings.IndexByte(s.text, '\''); at >= 0; at = NextQuote(s.text, at) {
		if at > 0 && s.starts[at>>WordShift]>>(at&WordMask)&1 == 0 {
			continue
		}

		if n := length(s.text[at:]); n > 0 {
			s.CutPiece(at, at+n)
		}
	}
}

// NextQuote gives the position of the next quote after the one at at, or -1.
//
// Revisions:
//   - 2026-12-22 11:19: initial creation
func NextQuote(text string, at int) int {
	n := strings.IndexByte(text[at+1:], '\'')
	if n < 0 {
		return n
	}

	return at + 1 + n
}

// CutPiece makes text[at:end] one piece, for a piece that starts at at.
//
// Benchmark: BenchmarkSplit.
//
// Revisions:
//   - 2026-12-22 11:19: initial creation
func (s *Splitter) CutPiece(at, end int) {
	for i := at + 1; i < end; i++ {
		s.starts[i>>WordShift] &^= 1 << (i & WordMask)
	}

	if end < len(s.text) {
		s.starts[end>>WordShift] |= 1 << (end & WordMask)
	}
}

// ContractionLen gives the number of bytes of an English word end ('s, 'll) at the start of
// text, or 0. Such a word end is a piece of its own.
//
// Benchmark: BenchmarkSplit.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
//   - 2026-12-19 21:41: a benchmark for each function, convention check
func ContractionLen(text string) int {
	for _, c := range [...]string{"'s", "'d", "'m", "'t", "'ll", "'ve", "'re"} {
		if strings.HasPrefix(text, c) {
			return len(c)
		}
	}

	return 0
}
