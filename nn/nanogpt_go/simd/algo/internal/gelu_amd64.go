//go:build amd64 && !purego

package internal

// The GELU of the avx512, avx2 and sse sets, one source (gelu.h) for 16, 8 and 4 lanes.
// As in ISPC, each call steps down from the widest registers: avx512 does 16 floats a
// step, then the rest as avx2; avx2 does 8 floats a step, then one SSE step of 4 floats,
// then the last 0 to 3 floats in Go; sse does 4 floats a step, then the rest in Go.

// GeluLanesAVX512, GeluLanesAVX2 and GeluLanesSSE are the numbers of floats in one step
// of the kernels.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
//   - 2026-12-25 12:30: the avx512 set (lanes_avx512_amd64.h)
const (
	GeluLanesAVX512 = 16
	GeluLanesAVX2   = 8
	GeluLanesSSE    = 4
)

// GeluForwardAVX512Asm is the assembly part of GeluForwardAVX512: len(inp) floats, a
// multiple of 16. The caller checks the bounds.
//
// Revisions:
//   - 2026-12-25 12:30: initial creation
//
//go:noescape
func GeluForwardAVX512Asm(out, inp []float32)

// GeluBackwardAVX512Asm is the assembly part of GeluBackwardAVX512: len(inp) floats, a
// multiple of 16. The caller checks the bounds.
//
// Revisions:
//   - 2026-12-25 12:30: initial creation
//
//go:noescape
func GeluBackwardAVX512Asm(dinp, inp, dout []float32)

// GeluForwardAVX2Asm is the assembly part of GeluForwardAVX2: len(inp) floats, a multiple
// of 8. The caller checks the bounds.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
//
//go:noescape
func GeluForwardAVX2Asm(out, inp []float32)

// GeluBackwardAVX2Asm is the assembly part of GeluBackwardAVX2: len(inp) floats, a
// multiple of 8. The caller checks the bounds.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
//
//go:noescape
func GeluBackwardAVX2Asm(dinp, inp, dout []float32)

// GeluForwardSSEAsm is the assembly part of GeluForwardSSE: len(inp) floats, a multiple
// of 4. The caller checks the bounds.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
//
//go:noescape
func GeluForwardSSEAsm(out, inp []float32)

// GeluBackwardSSEAsm is the assembly part of GeluBackwardSSE: len(inp) floats, a multiple
// of 4. The caller checks the bounds.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
//
//go:noescape
func GeluBackwardSSEAsm(dinp, inp, dout []float32)

// GeluForwardAVX512 is GeluForwardGo with AVX-512, then AVX2, SSE and Go for the rest.
//
// Revisions:
//   - 2026-12-25 12:30: initial creation
func GeluForwardAVX512(out, inp []float32) {
	var (
		n   = len(inp)
		n16 = n &^ (GeluLanesAVX512 - 1)
	)

	if n16 > 0 {
		GeluForwardAVX512Asm(out[:n16], inp[:n16])
	}

	GeluForwardAVX2(out[n16:n], inp[n16:])
}

// GeluBackwardAVX512 is GeluBackwardGo with AVX-512, then AVX2, SSE and Go for the rest.
//
// Revisions:
//   - 2026-12-25 12:30: initial creation
func GeluBackwardAVX512(dinp, inp, dout []float32) {
	var (
		n   = len(inp)
		n16 = n &^ (GeluLanesAVX512 - 1)
	)

	if n16 > 0 {
		GeluBackwardAVX512Asm(dinp[:n16], inp[:n16], dout[:n16])
	}

	GeluBackwardAVX2(dinp[n16:n], inp[n16:], dout[n16:n])
}

// GeluForwardAVX2 is GeluForwardGo with AVX2, then SSE and Go for the rest.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
//   - 2026-12-19 10:31: quantized matrices, Q1_0, SWAR decoders, var blocks
func GeluForwardAVX2(out, inp []float32) {
	var (
		n  = len(inp)
		n8 = n &^ (GeluLanesAVX2 - 1)
	)

	if n8 > 0 {
		GeluForwardAVX2Asm(out[:n8], inp[:n8])
	}

	GeluForwardSSE(out[n8:n], inp[n8:])
}

// GeluBackwardAVX2 is GeluBackwardGo with AVX2, then SSE and Go for the rest.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
//   - 2026-12-19 10:31: quantized matrices, Q1_0, SWAR decoders, var blocks
func GeluBackwardAVX2(dinp, inp, dout []float32) {
	var (
		n  = len(inp)
		n8 = n &^ (GeluLanesAVX2 - 1)
	)

	if n8 > 0 {
		GeluBackwardAVX2Asm(dinp[:n8], inp[:n8], dout[:n8])
	}

	GeluBackwardSSE(dinp[n8:n], inp[n8:], dout[n8:n])
}

// GeluForwardSSE is GeluForwardGo with SSE, then Go for the rest.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
//   - 2026-12-19 10:31: quantized matrices, Q1_0, SWAR decoders, var blocks
func GeluForwardSSE(out, inp []float32) {
	var (
		n  = len(inp)
		n4 = n &^ (GeluLanesSSE - 1)
	)

	if n4 > 0 {
		GeluForwardSSEAsm(out[:n4], inp[:n4])
	}

	GeluForwardGo(out[n4:n], inp[n4:])
}

// GeluBackwardSSE is GeluBackwardGo with SSE, then Go for the rest.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
//   - 2026-12-19 10:31: quantized matrices, Q1_0, SWAR decoders, var blocks
func GeluBackwardSSE(dinp, inp, dout []float32) {
	var (
		n  = len(inp)
		n4 = n &^ (GeluLanesSSE - 1)
	)

	if n4 > 0 {
		GeluBackwardSSEAsm(dinp[:n4], inp[:n4], dout[:n4])
	}

	GeluBackwardGo(dinp[n4:n], inp[n4:], dout[n4:n])
}
