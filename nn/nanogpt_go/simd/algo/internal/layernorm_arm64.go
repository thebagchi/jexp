//go:build arm64 && !purego

package internal

// NormLanes is the number of floats in one step of the NEON layernorm kernels.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
const (
	NormLanes = 8
)

// NormForwardNEONAsm is the assembly part of NormForwardNEON: a row of a multiple of 8
// floats. The caller checks the bounds.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
//
//go:noescape
func NormForwardNEONAsm(a *NormArgs)

// NormBackwardNEONAsm is the assembly part of NormBackwardNEON: a row of a multiple of 8
// floats. The caller checks the bounds.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
//
//go:noescape
func NormBackwardNEONAsm(a *NormArgs)

// NormForwardNEON is NormForwardGo with NEON for rows of a multiple of 8 floats (else
// NormForwardGo); the mean and the variance are float32 sums of 8 lanes.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func NormForwardNEON(a *NormArgs) {
	n := len(a.x)
	if n == 0 || n%NormLanes != 0 {
		NormForwardGo(a)

		return
	}

	_ = a.out[n-1]
	_ = a.w[n-1]

	if len(a.b) > 0 {
		_ = a.b[n-1]
	}

	NormForwardNEONAsm(a)
}

// NormBackwardNEON is NormBackwardGo with NEON for rows of a multiple of 8 floats (else
// NormBackwardGo).
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func NormBackwardNEON(a *NormArgs) {
	n := len(a.x)
	if n == 0 || n%NormLanes != 0 {
		NormBackwardGo(a)

		return
	}

	_ = a.dout[n-1]
	_ = a.dinp[n-1]
	_ = a.w[n-1]
	_ = a.dw[n-1]
	_ = a.db[n-1]

	NormBackwardNEONAsm(a)
}
