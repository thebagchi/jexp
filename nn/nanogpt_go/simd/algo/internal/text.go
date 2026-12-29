package internal

// The text kernels of package tokenizer: the classes of the bytes of a text as bit masks
// (classify), and the position of the lowest value of a list (minIndex).

// TextBlock is the number of bytes of one ByteMasks value: one bit for each byte.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
const (
	TextBlock = 64
)

// The index of each class in ByteMasks: the ASCII letters, the ASCII digits, the ASCII
// white space (9 to 13 and 32), the space character (32) and the bytes from 128 on. The
// assembly code writes the masks in this order (text_*.s).
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
const (
	MaskLetter = iota
	MaskNumber
	MaskSpace
	MaskBlank
	MaskHigh
	MaskCount
)

// The limits of the byte classes.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
const (
	FirstHigh = 0x80
	FirstTab  = '\t'
	LastTab   = '\r'
)

// ByteMasks are the classes of TextBlock bytes of a text: bit i of mask c tells if byte i
// has class c.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
type ByteMasks [MaskCount]uint64

// Set sets the bit of byte i in mask c: c in 0..MaskCount-1 (else it panics) and i in
// 0..TextBlock-1 (a larger i sets no bit, a negative i panics).
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
//   - 2026-12-28 16:00: the preconditions
func (m *ByteMasks) Set(c, i int) {
	m[c] |= 1 << i
}

// CheckText panics if text has less than TextBlock bytes for each mask; the assembly code
// reads them without bounds checks.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func CheckText(masks []ByteMasks, text string) {
	_ = text[:len(masks)*TextBlock]
}

// ByteClass gives the mask of the class of a byte, or MaskCount if it has no class. The
// space character is also in MaskBlank.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func ByteClass(c byte) int {
	lower := c | ' '

	switch {
	case c >= FirstHigh:
		return MaskHigh
	case lower >= 'a' && lower <= 'z':
		return MaskLetter
	case c >= '0' && c <= '9':
		return MaskNumber
	case c == ' ' || (c >= FirstTab && c <= LastTab):
		return MaskSpace
	}

	return MaskCount
}

// ClassifyGo is classify in pure Go.
//
// Benchmark: BenchmarkClassify.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
//   - 2026-12-19 21:41: a benchmark for each function, convention check
func ClassifyGo(masks []ByteMasks, text string) {
	for b := range masks {
		m := ByteMasks{}

		for i, c := range []byte(text[b*TextBlock : (b+1)*TextBlock]) {
			if class := ByteClass(c); class < MaskCount {
				m.Set(class, i)
			}

			if c == ' ' {
				m.Set(MaskBlank, i)
			}
		}

		masks[b] = m
	}
}

// MinIndexGo is minIndex in pure Go.
//
// Benchmark: BenchmarkMinIndex.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
//   - 2026-12-19 21:41: a benchmark for each function, convention check
func MinIndexGo(x []int32) int {
	best := 0

	for i, v := range x {
		if v < x[best] {
			best = i
		}
	}

	return best
}

// MinIndexRest gives the position of the lowest value of x, where best is the position of
// the lowest of the first n values. The SIMD wrappers use it for the last values.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func MinIndexRest(x []int32, best, n int) int {
	if n == len(x) {
		return best
	}

	if i := n + MinIndexGo(x[n:]); x[i] < x[best] {
		return i
	}

	return best
}
