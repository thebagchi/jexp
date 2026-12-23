//go:build arm64 && !purego

package internal

// The AdamW step of the neon set: the assembly code is in adamw_arm64.s (written with the
// lane macros of lanes_arm64.h). It does 4 values at a time with the formulas of
// AdamWGo.

// AdamLanes is the number of values in one step of the AdamW kernel.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
const (
	AdamLanes = 4
)

// AdamWNEONAsm is the assembly part of AdamWNEON: len(a.p) values, a multiple of 4. The
// caller checks the bounds.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
//
//go:noescape
func AdamWNEONAsm(a *AdamArgs)

// AdamWNEON is AdamWGo with NEON.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
//   - 2026-12-19 10:31: quantized matrices, Q1_0, SWAR decoders, var blocks
func AdamWNEON(a *AdamArgs) {
	var (
		n  = len(a.p)
		n4 = n &^ (AdamLanes - 1)
	)

	if n4 > 0 {
		part := a.Part(0, n4)
		AdamWNEONAsm(&part)
	}

	rest := a.Part(n4, n)
	AdamWGo(&rest)
}
