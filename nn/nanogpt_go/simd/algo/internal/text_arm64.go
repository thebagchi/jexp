//go:build arm64 && !purego

package internal

// The text kernels of the neon set: the assembly code is in text_arm64.s, and the byte
// classes are in text.h.

// MinLanes is the number of values in one step of minIndex.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
const (
	MinLanes = 4
)

// ClassifyNEONAsm is the assembly part of ClassifyNEON. The caller checks the bounds.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
//
//go:noescape
func ClassifyNEONAsm(masks []ByteMasks, text string)

// MinIndexNEONAsm is the assembly part of MinIndexNEON: len(x) is a multiple of 4, not 0.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
//
//go:noescape
func MinIndexNEONAsm(x []int32) int

// ClassifyNEON is classify with NEON.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func ClassifyNEON(masks []ByteMasks, text string) {
	CheckText(masks, text)
	ClassifyNEONAsm(masks, text)
}

// MinIndexNEON is minIndex with NEON, then Go for the rest.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func MinIndexNEON(x []int32) int {
	n := len(x) &^ (MinLanes - 1)
	if n == 0 {
		return MinIndexGo(x)
	}

	return MinIndexRest(x, MinIndexNEONAsm(x[:n]), n)
}
