//go:build amd64 && !purego

package internal

// The text kernels of the avx512, avx2 and sse sets, one source for the byte classes
// (text.h). The sse kernels use only SSE2.

// MinLanesAVX512, MinLanesAVX2 and MinLanesSSE are the numbers of values in one step of
// minIndex.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
//   - 2026-12-25 12:30: the avx512 set (lanes_avx512_amd64.h)
const (
	MinLanesAVX512 = 16
	MinLanesAVX2   = 8
	MinLanesSSE    = 4
)

// ClassifyAVX512Asm is the assembly part of ClassifyAVX512. The caller checks the bounds.
//
// Revisions:
//   - 2026-12-25 12:30: initial creation
//
//go:noescape
func ClassifyAVX512Asm(masks []ByteMasks, text string)

// MinIndexAVX512Asm is the assembly part of MinIndexAVX512: len(x) is a multiple of 16,
// not 0.
//
// Revisions:
//   - 2026-12-25 12:30: initial creation
//
//go:noescape
func MinIndexAVX512Asm(x []int32) int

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

// ClassifyAVX512 is classify with AVX-512.
//
// Revisions:
//   - 2026-12-25 12:30: initial creation
func ClassifyAVX512(masks []ByteMasks, text string) {
	CheckText(masks, text)
	ClassifyAVX512Asm(masks, text)
}

// MinIndexAVX512 is minIndex with AVX-512, then Go for the rest (AVX2 for fewer than 16
// values).
//
// Revisions:
//   - 2026-12-25 12:30: initial creation
func MinIndexAVX512(x []int32) int {
	n := len(x) &^ (MinLanesAVX512 - 1)
	if n == 0 {
		return MinIndexAVX2(x)
	}

	return MinIndexRest(x, MinIndexAVX512Asm(x[:n]), n)
}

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
