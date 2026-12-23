//go:build amd64 && !purego

package internal

// The AdamW step of the avx2 and sse sets, one source (adamw.h) for 8 and 4 lanes. As in
// the GELU, avx2 does 8 values a step, then one SSE step of 4 values, then the last 0 to
// 3 values in Go; sse does 4 values a step, then the rest in Go.

// AdamLanesAVX2 and AdamLanesSSE are the numbers of values in one step of the kernels.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
const (
	AdamLanesAVX2 = 8
	AdamLanesSSE  = 4
)

// AdamWAVX2Asm is the assembly part of AdamWAVX2: len(a.p) values, a multiple of 8. The
// caller checks the bounds.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
//
//go:noescape
func AdamWAVX2Asm(a *AdamArgs)

// AdamWSSEAsm is the assembly part of AdamWSSE: len(a.p) values, a multiple of 4. The
// caller checks the bounds.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
//
//go:noescape
func AdamWSSEAsm(a *AdamArgs)

// AdamWAVX2 is AdamWGo with AVX2, then SSE and Go for the rest.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
//   - 2026-12-19 10:31: quantized matrices, Q1_0, SWAR decoders, var blocks
func AdamWAVX2(a *AdamArgs) {
	var (
		n  = len(a.p)
		n8 = n &^ (AdamLanesAVX2 - 1)
	)

	if n8 > 0 {
		part := a.Part(0, n8)
		AdamWAVX2Asm(&part)
	}

	rest := a.Part(n8, n)
	AdamWSSE(&rest)
}

// AdamWSSE is AdamWGo with SSE, then Go for the rest.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
//   - 2026-12-19 10:31: quantized matrices, Q1_0, SWAR decoders, var blocks
func AdamWSSE(a *AdamArgs) {
	var (
		n  = len(a.p)
		n4 = n &^ (AdamLanesSSE - 1)
	)

	if n4 > 0 {
		part := a.Part(0, n4)
		AdamWSSEAsm(&part)
	}

	rest := a.Part(n4, n)
	AdamWGo(&rest)
}
