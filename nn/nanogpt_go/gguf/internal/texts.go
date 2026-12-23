package internal

// TextList: many short strings in one buffer. The vocabulary of a model has some 100,000
// tokens and merge rules; with one buffer they need two heap objects, not one for each.

// TextBytes is the space for each string of a new TextList: the tokens and the merge rules of
// 19 models of llama.cpp have 5 to 13 bytes on average.
//
// Revisions:
//   - 2026-12-21 06:37: initial creation
const (
	TextBytes = 12
)

// TextList collects strings. The bytes of the strings are one after the other in buf; ends
// has the end of each string.
//
// Revisions:
//   - 2026-12-21 06:37: initial creation
type TextList struct {
	buf  []byte
	ends []int
}

// NewTextList gives an empty list with space for count strings.
//
// Revisions:
//   - 2026-12-21 06:37: initial creation
func NewTextList(count int) *TextList {
	return &TextList{buf: make([]byte, 0, count*TextBytes), ends: make([]int, 0, count)}
}

// End ends a string: it has the bytes of buf after the end of the string before it.
//
// Revisions:
//   - 2026-12-21 06:37: initial creation
func (l *TextList) End() {
	l.ends = append(l.ends, len(l.buf))
}

// Strings gives the strings. They are parts of one string.
//
// Benchmark: BenchmarkOpen, BenchmarkVocab.
//
// Revisions:
//   - 2026-12-21 06:37: initial creation
func (l *TextList) Strings() []string {
	var (
		all  = string(l.buf)
		out  = make([]string, len(l.ends))
		from = 0
	)

	for i, end := range l.ends {
		out[i], from = all[from:end], end
	}

	return out
}
