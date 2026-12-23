//go:build amd64 && !purego

package internal

// The text kernels of the avx2 and sse sets, one source for the byte classes (text.h). The
// sse kernels use only SSE2.

// MinLanesAVX2 and MinLanesSSE are the numbers of values in one step of minIndex.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
const (
	MinLanesAVX2 = 8
	MinLanesSSE  = 4
)

// ClassifyAVX2Asm is the assembly part of ClassifyAVX2. The caller checks the bounds.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
//
//go:noescape
func ClassifyAVX2Asm(masks []ByteMasks, text string)

// ClassifySSEAsm is the assembly part of ClassifySSE. The caller checks the bounds.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
//
//go:noescape
func ClassifySSEAsm(masks []ByteMasks, text string)

// MinIndexAVX2Asm is the assembly part of MinIndexAVX2: len(x) is a multiple of 8, not 0.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
//
//go:noescape
func MinIndexAVX2Asm(x []int32) int

// MinIndexSSEAsm is the assembly part of MinIndexSSE: len(x) is a multiple of 4, not 0.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
//
//go:noescape
func MinIndexSSEAsm(x []int32) int

// ClassifyAVX2 is classify with AVX2.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func ClassifyAVX2(masks []ByteMasks, text string) {
	CheckText(masks, text)
	ClassifyAVX2Asm(masks, text)
}

// ClassifySSE is classify with SSE2.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func ClassifySSE(masks []ByteMasks, text string) {
	CheckText(masks, text)
	ClassifySSEAsm(masks, text)
}

// MinIndexAVX2 is minIndex with AVX2, then Go for the rest.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func MinIndexAVX2(x []int32) int {
	n := len(x) &^ (MinLanesAVX2 - 1)
	if n == 0 {
		return MinIndexGo(x)
	}

	return MinIndexRest(x, MinIndexAVX2Asm(x[:n]), n)
}

// MinIndexSSE is minIndex with SSE2, then Go for the rest.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func MinIndexSSE(x []int32) int {
	n := len(x) &^ (MinLanesSSE - 1)
	if n == 0 {
		return MinIndexGo(x)
	}

	return MinIndexRest(x, MinIndexSSEAsm(x[:n]), n)
}
