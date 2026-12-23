package internal

// The split of a text into pieces as GPT-4 (cl100k_base) and Llama 3 do it:
//
//	(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}{1,3}|
//	 ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+
//
// The differences from the pattern of GPT-2 (split.go):
//
//   - A word can have any one character before it, not only a space: "(a", "\ta". The
//     character must not be in a longer piece, as the "!" in "!!a" and " !a".
//   - A number has at most 3 digits, and no space. Qwen uses 1 digit.
//   - New lines go with the other characters before them: ".\n\n". In white space, a piece
//     ends after the last new line.
//   - The contractions can have upper case letters.
//
// The tokenizer of Qwen 3.5 also has the combining marks (\p{M}) in the class of the letters.
//
// The rules for words are operations on 64 bits, as in split.go. New lines and numbers are
// rare in most texts, thus a loop corrects the start bits there.

import (
	"math/bits"
	"strings"
	"unicode/utf8"

	"github.com/thebagchi/jexp/nn/nanogpt_go/simd/algo"
)

// The largest number of digits in a piece.
//
// Revisions:
//   - 2026-12-18 00:17: initial creation
const (
	DigitsGPT4 = 3
	DigitsQwen = 1
)

// LowerBit makes an ASCII letter lower case.
//
// Revisions:
//   - 2026-12-18 00:17: initial creation
const (
	LowerBit = 0x20
)

// LongS is the contraction 's with the old letter "long s": it is equal to "s" if the case is
// not important.
//
// Revisions:
//   - 2026-12-18 00:17: initial creation
const (
	LongS = "'ſ"
)

// Modern tells if the rule is a form of the pattern of GPT-4.
//
// Revisions:
//   - 2026-12-18 00:17: initial creation
func (r Rule) Modern() bool {
	return r == RuleGPT4 || r == RuleQwen2 || r == RuleQwen35
}

// Digits gives the largest number of digits in a piece, for the modern rules.
//
// Revisions:
//   - 2026-12-18 00:17: initial creation
func (r Rule) Digits() int {
	if r == RuleGPT4 {
		return DigitsGPT4
	}

	return DigitsQwen
}

// MarkModern sets the start bits from the class bits. It does not cut the numbers, and it
// does not know the new lines.
//
// Benchmark: BenchmarkSplit.
//
// Revisions:
//   - 2026-12-18 00:17: initial creation
//   - 2026-12-19 10:31: quantized matrices, Q1_0, SWAR decoders, var blocks
//   - 2026-12-19 21:41: a benchmark for each function, convention check
func (s *Splitter) MarkModern() {
	var letter, number, other, space, blank, single uint64 // the masks of the block before

	for b := range s.masks {
		m := &s.masks[b]
		l, n, sp := m[algo.MaskLetter], m[algo.MaskNumber], m[algo.MaskSpace]
		o := ^(l | n | sp)

		after := uint64(1)
		if b+1 < len(s.masks) {
			after = s.masks[b+1][algo.MaskSpace]
		}

		// one has all bytes of a character that starts a piece and is not in a class. A
		// word after it goes with it.
		var (
			first = o &^ Shift(o, other) &^ Shift(m[algo.MaskBlank], blank)
			one   = first
		)

		for range utf8.UTFMax - 1 {
			one |= Shift(one, single) & s.inner[b]
		}

		var (
			word   = l &^ Shift(l, letter) &^ Shift(sp, space) &^ Shift(one, single)
			digit  = n &^ Shift(n, number)
			blanks = sp&^Shift(sp, space) | sp&^(sp>>1|after<<TopBit)
		)

		s.starts[b] = first | word | digit | blanks
		letter, number, other, space, blank, single = l, n, o, sp, m[algo.MaskBlank], one
	}
}

// SetStart sets the start bit of a position, if it is in the text.
//
// Revisions:
//   - 2026-12-18 00:17: initial creation
func (s *Splitter) SetStart(pos int) {
	if pos >= len(s.text) {
		return
	}

	s.starts[pos>>WordShift] |= 1 << (pos & WordMask)
}

// CutNewLines corrects the start bits in all white space that has a new line.
//
// Benchmark: BenchmarkSplit.
//
// Revisions:
//   - 2026-12-18 00:17: initial creation
//   - 2026-12-19 21:41: a benchmark for each function, convention check
func (s *Splitter) CutNewLines() {
	done := 0

	for b := range s.masks {
		m := &s.masks[b]

		rest := m[algo.MaskSpace] &^ (m[algo.MaskBlank] | m[algo.MaskHigh])
		for ; rest != 0; rest &= rest - 1 {
			at := b<<WordShift + bits.TrailingZeros64(rest)
			if at >= done && IsNewLine(s.text[at]) {
				done = s.CutSpace(at)
			}
		}
	}
}

// IsNewLine tells if a byte is one of the two new line characters.
//
// Revisions:
//   - 2026-12-18 00:17: initial creation
func IsNewLine(c byte) bool {
	return c == '\n' || c == '\r'
}

// CutSpace corrects the start bits of the white space around the position at. It gives the
// end of the white space.
//
// Benchmark: BenchmarkSplit.
//
// Revisions:
//   - 2026-12-18 00:17: initial creation
//   - 2026-12-19 21:41: a benchmark for each function, convention check
func (s *Splitter) CutSpace(at int) int {
	start, end := s.SpaceAround(at)

	for i := start; i < end; i++ {
		s.starts[i>>WordShift] &^= 1 << (i & WordMask)
	}

	// The new lines after other characters are in the piece of these.
	if s.OtherBefore(start) {
		for start < end && IsNewLine(s.text[start]) {
			start++
		}
	}

	// A piece goes up to the last new line, and the white space after it is a new piece.
	last := end
	for last > start && !IsNewLine(s.text[last-1]) {
		last--
	}

	s.SetStart(start)
	s.SetStart(last)

	// The last white space character can go with the word after it.
	if last < end && end < len(s.text) {
		_, size := utf8.DecodeLastRuneInString(s.text[:end])
		s.SetStart(end - size)
	}

	return end
}

// SpaceAround gives the start and the end of the white space around a position.
//
// Benchmark: BenchmarkSplit.
//
// Revisions:
//   - 2026-12-18 00:17: initial creation
//   - 2026-12-19 21:41: a benchmark for each function, convention check
func (s *Splitter) SpaceAround(at int) (int, int) {
	start, end := at, at+1

	for start > 0 && s.ClassAt(start-1, algo.MaskSpace) {
		start--
	}

	for end < len(s.text) && s.ClassAt(end, algo.MaskSpace) {
		end++
	}

	return start, end
}

// OtherBefore tells if the character before a position is not in a class.
//
// Revisions:
//   - 2026-12-18 00:17: initial creation
func (s *Splitter) OtherBefore(pos int) bool {
	return pos > 0 && !s.ClassAt(pos-1, algo.MaskLetter) &&
		!s.ClassAt(pos-1, algo.MaskNumber) && !s.ClassAt(pos-1, algo.MaskSpace)
}

// CutNumbers sets a start bit after each group of digits.
//
// Benchmark: BenchmarkSplit.
//
// Revisions:
//   - 2026-12-18 00:17: initial creation
//   - 2026-12-19 10:31: quantized matrices, Q1_0, SWAR decoders, var blocks
//   - 2026-12-19 21:41: a benchmark for each function, convention check
func (s *Splitter) CutNumbers() {
	var (
		group  = s.rule.Digits()
		before = uint64(0)
	)

	for b := range s.masks {
		n := s.masks[b][algo.MaskNumber]

		for first := n &^ Shift(n, before); first != 0; first &= first - 1 {
			s.CutNumber(b<<WordShift+bits.TrailingZeros64(first), group)
		}

		before = n
	}
}

// CutNumber sets the start bits in the number at a position.
//
// Benchmark: BenchmarkSplit.
//
// Revisions:
//   - 2026-12-18 00:17: initial creation
//   - 2026-12-19 21:41: a benchmark for each function, convention check
func (s *Splitter) CutNumber(at, group int) {
	for n := 0; at < len(s.text) && s.ClassAt(at, algo.MaskNumber); n++ {
		if n%group == 0 {
			s.SetStart(at)
		}

		_, size := utf8.DecodeRuneInString(s.text[at:])
		at += size
	}
}

// FoldedLen gives the number of bytes of a contraction at the start of text, or 0, as
// ContractionLen. The letters can be upper case.
//
// Revisions:
//   - 2026-12-18 00:17: initial creation
func FoldedLen(text string) int {
	const short, long = len("'s"), len("'ll")

	if len(text) < short {
		return 0
	}

	switch text[1] | LowerBit {
	case 's', 'd', 'm', 't':
		return short
	}

	if len(text) < long {
		return 0
	}

	switch string([]byte{text[1] | LowerBit, text[2] | LowerBit}) {
	case "ll", "ve", "re":
		return long
	}

	if strings.HasPrefix(text, LongS) {
		return len(LongS)
	}

	return 0
}
