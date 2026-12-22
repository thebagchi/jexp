//go:build arm64 && !purego

package internal

// The quantized dot4 kernels of the neon set (quant_arm64.s). Dot4QArgs checks the
// bounds, and len(a.x) is a multiple of the block (32 or 128 values), thus the assembly
// has no tail.

// Dot4Q8NEONAsm is the assembly part of Dot4Q8NEON.
//
//go:noescape
func Dot4Q8NEONAsm(a *QDotArgs)

// Dot4Q4NEONAsm is the assembly part of Dot4Q4NEON.
//
//go:noescape
func Dot4Q4NEONAsm(a *QDotArgs)

// Dot4Q1NEONAsm is the assembly part of Dot4Q1NEON.
//
//go:noescape
func Dot4Q1NEONAsm(a *QDotArgs)

// Dot4Q8NEON is the Q8 dot4 kernel of the neon set.
func Dot4Q8NEON(a *QDotArgs) {
	if len(a.x) > 0 {
		Dot4Q8NEONAsm(a)
	}
}

// Dot4Q4NEON is the Q4 dot4 kernel of the neon set.
func Dot4Q4NEON(a *QDotArgs) {
	if len(a.x) > 0 {
		Dot4Q4NEONAsm(a)
	}
}

// Dot4Q1NEON is the Q1 dot4 kernel of the neon set.
func Dot4Q1NEON(a *QDotArgs) {
	if len(a.x) > 0 {
		Dot4Q1NEONAsm(a)
	}
}

// Dot4IntQ8NEONAsm is the assembly part of Dot4IntQ8NEON.
//
//go:noescape
func Dot4IntQ8NEONAsm(a *QDotArgs)

// Dot4IntQ4NEONAsm is the assembly part of Dot4IntQ4NEON.
//
//go:noescape
func Dot4IntQ4NEONAsm(a *QDotArgs)

// Dot4IntQ8NEON is the integer Q8 dot4 kernel of the neon set (SDOT of dotprod).
func Dot4IntQ8NEON(a *QDotArgs) {
	if len(a.xq) > 0 {
		Dot4IntQ8NEONAsm(a)
	}
}

// Dot4IntQ4NEON is the integer Q4 dot4 kernel of the neon set (SDOT of dotprod).
func Dot4IntQ4NEON(a *QDotArgs) {
	if len(a.xq) > 0 {
		Dot4IntQ4NEONAsm(a)
	}
}

// Dot4IntQ1NEONAsm is the assembly part of Dot4IntQ1NEON: len(a.xq) a multiple of 128, not
// 0.
//
//go:noescape
func Dot4IntQ1NEONAsm(a *QDotArgs)

// Dot4IntQ1NEON is the integer Q1 dot4 kernel of the neon set (TBL, CMTST and ORN make
// the signs +1 or -1, SDOT of dotprod adds the products).
func Dot4IntQ1NEON(a *QDotArgs) {
	if len(a.xq) > 0 {
		Dot4IntQ1NEONAsm(a)
	}
}
