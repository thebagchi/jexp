//go:build arm64 && !purego

package internal

// The GELU of the neon set: the assembly code is in gelu_arm64.s (written with the lane
// macros of lanes_arm64.h). It does 4 floats at a time with the approximations of Expf
// and NormCDF; the backward pass uses one exp for erfc and for phi(x), because both have
// the argument -x*x/2.

// GeluLanes is the number of floats in one step of the GELU kernels.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
const (
	GeluLanes = 4
)

// GeluForwardNEONAsm is the assembly part of GeluForwardNEON: len(inp) floats, a multiple
// of 4. The caller checks the bounds.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
//
//go:noescape
func GeluForwardNEONAsm(out, inp []float32)

// GeluBackwardNEONAsm is the assembly part of GeluBackwardNEON: len(inp) floats, a
// multiple of 4. The caller checks the bounds.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
//
//go:noescape
func GeluBackwardNEONAsm(dinp, inp, dout []float32)

// GeluForwardNEON is GeluForwardGo with NEON.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
//   - 2026-12-19 10:31: quantized matrices, Q1_0, SWAR decoders, var blocks
func GeluForwardNEON(out, inp []float32) {
	var (
		n  = len(inp)
		n4 = n &^ (GeluLanes - 1)
	)

	if n4 > 0 {
		GeluForwardNEONAsm(out[:n4], inp[:n4])
	}

	GeluForwardGo(out[n4:n], inp[n4:])
}

// GeluBackwardNEON is GeluBackwardGo with NEON.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
//   - 2026-12-19 10:31: quantized matrices, Q1_0, SWAR decoders, var blocks
func GeluBackwardNEON(dinp, inp, dout []float32) {
	var (
		n  = len(inp)
		n4 = n &^ (GeluLanes - 1)
	)

	if n4 > 0 {
		GeluBackwardNEONAsm(dinp[:n4], inp[:n4], dout[:n4])
	}

	GeluBackwardGo(dinp[n4:n], inp[n4:], dout[n4:n])
}
