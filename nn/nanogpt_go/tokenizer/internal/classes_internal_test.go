package internal

import (
	"testing"
	"unicode"
)

// SlowValue gives the value of a character with the functions of package unicode.
func SlowValue(r rune) uint8 {
	switch {
	case unicode.IsLetter(r):
		return LetterValue
	case unicode.IsNumber(r):
		return NumberValue
	case unicode.IsSpace(r):
		return SpaceValue
	case unicode.IsMark(r):
		return MarkValue
	}

	return NoValue
}

// TestRuneClasses checks the value of all characters.
func TestRuneClasses(t *testing.T) {
	t.Parallel()

	classes := NewRuneClasses()

	for r := rune(0); r <= unicode.MaxRune; r++ {
		if got, want := classes.Of(r), SlowValue(r); got != want {
			t.Fatalf("%U: got %d, want %d", r, got, want)
		}
	}
}
