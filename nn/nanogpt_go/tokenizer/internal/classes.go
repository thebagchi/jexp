package internal

// The classes of all characters in a table. The functions of package unicode search a list of
// ranges for each question, and the splitter has up to 4 questions for each character.

import (
	"sync"
	"unicode"

	"github.com/thebagchi/jexp/nn/nanogpt_go/simd/algo"
)

// The values in the table: a class of simd/algo plus 1, MarkValue for a combining mark, or
// NoValue for all other characters.
//
// Revisions:
//   - 2026-12-20 21:44: initial creation
const (
	NoValue     = 0
	LetterValue = algo.MaskLetter + 1
	NumberValue = algo.MaskNumber + 1
	SpaceValue  = algo.MaskSpace + 1
	MarkValue   = SpaceValue + 1
)

// The table has pages of RunePage characters.
//
// Revisions:
//   - 2026-12-20 21:44: initial creation
const (
	RuneShift = 8
	RunePage  = 1 << RuneShift
	RunePages = (unicode.MaxRune + 1) / RunePage
)

// RuneClasses has the value of each character. Most pages have no class: these are page 0.
//
// Revisions:
//   - 2026-12-20 21:44: initial creation
type RuneClasses struct {
	index [RunePages]uint16
	pages [][RunePage]uint8
}

// LazyClasses gives a function that makes the table at its first call, and then gives the same
// table. More than one goroutine can call it. A text that is only ASCII does not need the
// table.
//
// Revisions:
//   - 2026-12-20 21:44: initial creation
func LazyClasses() func() *RuneClasses {
	return sync.OnceValue(NewRuneClasses)
}

// NewRuneClasses makes the table from the ranges of package unicode.
//
// Benchmark: BenchmarkRuneClasses.
//
// Revisions:
//   - 2026-12-20 21:44: initial creation
func NewRuneClasses() *RuneClasses {
	c := &RuneClasses{
		index: [RunePages]uint16{},
		pages: make([][RunePage]uint8, 1),
	}

	c.Add(unicode.L, LetterValue)
	c.Add(unicode.N, NumberValue)
	c.Add(unicode.White_Space, SpaceValue)
	c.Add(unicode.M, MarkValue)

	return c
}

// Add sets the value of all characters in a table of ranges.
//
// Benchmark: BenchmarkRuneClasses.
//
// Revisions:
//   - 2026-12-20 21:44: initial creation
func (c *RuneClasses) Add(table *unicode.RangeTable, value uint8) {
	for _, r := range table.R16 {
		for i := rune(r.Lo); i <= rune(r.Hi); i += rune(r.Stride) {
			c.Set(i, value)
		}
	}

	for _, r := range table.R32 {
		for i := r.Lo; i <= r.Hi; i += r.Stride {
			c.Set(rune(i), value) //nolint:gosec // at most unicode.MaxRune
		}
	}
}

// Set sets the value of a character.
//
// Revisions:
//   - 2026-12-20 21:44: initial creation
func (c *RuneClasses) Set(r rune, value uint8) {
	page := &c.index[r>>RuneShift]
	if *page == 0 {
		*page = uint16(len(c.pages)) //nolint:gosec // at most RunePages
		c.pages = append(c.pages, [RunePage]uint8{})
	}

	c.pages[*page][r%RunePage] = value
}

// Of gives the value of a character.
//
// Revisions:
//   - 2026-12-20 21:44: initial creation
func (c *RuneClasses) Of(r rune) uint8 {
	return c.pages[c.index[r>>RuneShift]][r%RunePage]
}
