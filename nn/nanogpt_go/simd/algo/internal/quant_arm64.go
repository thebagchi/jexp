//go:build arm64 && !purego

package internal

// The quantized dot4 kernels of the neon set (quant_arm64.s). Dot4QArgs checks the
// bounds, and len(a.x) is a multiple of the block (32 or 128 values), thus the assembly
// has no tail.

// Dot4Q8NEONAsm is the assembly part of Dot4Q8NEON.
//
// Revisions:
//   - 2026-12-19 10:31: initial creation
//
//go:noescape
func Dot4Q8NEONAsm(a *QDotArgs)

// Dot4Q4NEONAsm is the assembly part of Dot4Q4NEON.
//
// Revisions:
//   - 2026-12-19 10:31: initial creation
//
//go:noescape
func Dot4Q4NEONAsm(a *QDotArgs)

// Dot4Q1NEONAsm is the assembly part of Dot4Q1NEON.
//
// Revisions:
//   - 2026-12-19 10:31: initial creation
//
//go:noescape
func Dot4Q1NEONAsm(a *QDotArgs)

// Dot4Q8NEON is the Q8 dot4 kernel of the neon set.
//
// Revisions:
//   - 2026-12-19 10:31: initial creation
func Dot4Q8NEON(a *QDotArgs) {
	if len(a.x) > 0 {
		Dot4Q8NEONAsm(a)
	}
}

// Dot4Q4NEON is the Q4 dot4 kernel of the neon set.
//
// Revisions:
//   - 2026-12-19 10:31: initial creation
func Dot4Q4NEON(a *QDotArgs) {
	if len(a.x) > 0 {
		Dot4Q4NEONAsm(a)
	}
}

// Dot4Q1NEON is the Q1 dot4 kernel of the neon set.
//
// Revisions:
//   - 2026-12-19 10:31: initial creation
func Dot4Q1NEON(a *QDotArgs) {
	if len(a.x) > 0 {
		Dot4Q1NEONAsm(a)
	}
}

// Dot4IntQ8NEONAsm is the assembly part of Dot4IntQ8NEON.
//
// Revisions:
//   - 2026-12-22 13:32: initial creation
//   - 2026-12-23 23:21: VMOVI and FMOVS in the integer Q8 and Q4 kernels
//
//go:noescape
func Dot4IntQ8NEONAsm(a *QDotArgs)

// Dot4IntQ4NEONAsm is the assembly part of Dot4IntQ4NEON.
//
// Revisions:
//   - 2026-12-22 13:32: initial creation
//   - 2026-12-23 23:21: VMOVI and FMOVS in the integer Q8 and Q4 kernels
//
//go:noescape
func Dot4IntQ4NEONAsm(a *QDotArgs)

// Dot4IntQ8NEON is the integer Q8 dot4 kernel of the neon set (SDOT of dotprod).
//
// Revisions:
//   - 2026-12-22 13:32: initial creation
func Dot4IntQ8NEON(a *QDotArgs) {
	if len(a.xq) > 0 {
		Dot4IntQ8NEONAsm(a)
	}
}

// Dot4IntQ4NEON is the integer Q4 dot4 kernel of the neon set (SDOT of dotprod).
//
// Revisions:
//   - 2026-12-22 13:32: initial creation
func Dot4IntQ4NEON(a *QDotArgs) {
	if len(a.xq) > 0 {
		Dot4IntQ4NEONAsm(a)
	}
}

// Dot4IntQ4PackedNEONAsm is the assembly part of Dot4IntQ4PackedNEON.
//
// Revisions:
//   - 2026-12-23 22:08: initial creation
//
//go:noescape
func Dot4IntQ4PackedNEONAsm(a *QDotArgs)

// Dot4IntQ4PackedNEON is the integer Q4 dot4 kernel of the neon set for the packed layout
// (QMatrix.PackInt): SDOT by lane of dotprod.
//
// Revisions:
//   - 2026-12-23 22:08: initial creation
func Dot4IntQ4PackedNEON(a *QDotArgs) {
	if len(a.xq) > 0 {
		Dot4IntQ4PackedNEONAsm(a)
	}
}

// Dot4IntQ8PackedNEONAsm is the assembly part of Dot4IntQ8PackedNEON.
//
// Revisions:
//   - 2026-12-24 07:15: initial creation
//
//go:noescape
func Dot4IntQ8PackedNEONAsm(a *QDotArgs)

// Dot4IntQ8PackedNEON is the integer Q8 dot4 kernel of the neon set for the packed layout
// (QMatrix.PackInt): SDOT by lane of dotprod.
//
// Revisions:
//   - 2026-12-24 07:15: initial creation
func Dot4IntQ8PackedNEON(a *QDotArgs) {
	if len(a.xq) > 0 {
		Dot4IntQ8PackedNEONAsm(a)
	}
}

// Dot4IntQ1NEONAsm is the assembly part of Dot4IntQ1NEON: len(a.xq) a multiple of 128, not
// 0; a.xsums the sums of the blocks of x.
//
// Revisions:
//   - 2026-12-22 14:10: initial creation
//   - 2026-12-24 01:41: the 4 rows in the lanes, the sums of the blocks of x
//
//go:noescape
func Dot4IntQ1NEONAsm(a *QDotArgs)

// Dot4IntQ1NEON is the integer Q1 dot4 kernel of the neon set (TBL and CMTST make a mask
// of the sign bits, SDOT of dotprod adds the products, and the sums of the blocks of x
// give the products with the signs +1 or -1).
//
// Revisions:
//   - 2026-12-22 14:10: initial creation
//   - 2026-12-24 01:41: the 4 rows in the lanes, the sums of the blocks of x
func Dot4IntQ1NEON(a *QDotArgs) {
	if len(a.xq) > 0 {
		Dot4IntQ1NEONAsm(a)
	}
}

// Dot4RowsQ1NEONAsm is the assembly part of Dot4RowsQ1NEON: len(a.xq) a multiple of 64, not
// 0; a.xsums the sums of the blocks of x.
//
// Revisions:
//   - 2027-01-01 21:59: initial creation
//
//go:noescape
func Dot4RowsQ1NEONAsm(a *QDotArgs)

// Dot4RowsQ1NEON is dot4r1 of the neon set: Dot4IntQ1NEON for the Q1 rows of the KV cache
// (a scale for each 64 values, 2 parts of 32 values).
//
// Benchmark: BenchmarkDotRowsQ (q1, neon).
//
// Revisions:
//   - 2027-01-01 21:59: initial creation
func Dot4RowsQ1NEON(a *QDotArgs) {
	if len(a.xq) > 0 {
		Dot4RowsQ1NEONAsm(a)
	}
}

// DecodeQ8NEONAsm is the assembly part of DecodeQ8NEON: len(scales) blocks, not 0. The
// caller checks the bounds.
//
// Revisions:
//   - 2026-12-22 17:55: initial creation
//
//go:noescape
func DecodeQ8NEONAsm(y []float32, q []byte, scales []float32)

// DecodeQ4NEONAsm is DecodeQ8NEONAsm for Q4 blocks.
//
// Revisions:
//   - 2026-12-22 17:55: initial creation
//
//go:noescape
func DecodeQ4NEONAsm(y []float32, q []byte, scales []float32)

// DecodeQ1NEONAsm is DecodeQ8NEONAsm for Q1 blocks (decode_arm64.s, the steps of
// decode.h).
//
// Revisions:
//   - 2026-12-22 17:55: initial creation
//   - 2026-12-25 16:30: the steps of decode.h, 1.32 -> 0.96 ms on the Jetson Orin Nano
//
//go:noescape
func DecodeQ1NEONAsm(y []float32, q []byte, scales []float32)

// DecodeQ8NEON is the Q8 decode kernel of the neon set.
//
// Revisions:
//   - 2026-12-22 17:55: initial creation
func DecodeQ8NEON(y []float32, q []byte, scales []float32) {
	if DecodeCheck(QKindQ8, y, q, scales) {
		DecodeQ8NEONAsm(y, q, scales)
	}
}

// DecodeQ4NEON is the Q4 decode kernel of the neon set.
//
// Revisions:
//   - 2026-12-22 17:55: initial creation
func DecodeQ4NEON(y []float32, q []byte, scales []float32) {
	if DecodeCheck(QKindQ4, y, q, scales) {
		DecodeQ4NEONAsm(y, q, scales)
	}
}

// DecodeQ1NEON is the Q1 decode kernel of the neon set.
//
// Revisions:
//   - 2026-12-22 17:55: initial creation
func DecodeQ1NEON(y []float32, q []byte, scales []float32) {
	if DecodeCheck(QKindQ1, y, q, scales) {
		DecodeQ1NEONAsm(y, q, scales)
	}
}
