//go:build arm64 && !purego

package internal

// The quantized dot4 kernels of the neon set (quant_arm64.s), with the variants of the
// float Q8 and Q4 kernels (SimdQDotVariants, SimdDecodeVariants). Dot4QArgs checks the
// bounds, and len(a.x) is a multiple of the block (32 or 128 values), thus the assembly
// has no tail.

// Dot4Q8WidenNEONAsm is the widen variant of the Q8 dot4 kernel (quant_arm64.s): SSHLL
// widens the int8 values to int32, SCVTF makes them float32.
//
// Benchmark: BenchmarkQDotVariants (q8/widen/neon).
//
// Revisions:
//   - 2026-12-19 10:31: initial creation
//   - 2027-01-02 12:22: Dot4Q8NEONAsm is now a variant, Dot4Q8WidenNEONAsm
//
//go:noescape
func Dot4Q8WidenNEONAsm(a *QDotArgs)

// Dot4Q8TBLNEONAsm is the TBL variant of the Q8 dot4 kernel (quant_arm64.s): TBL puts each
// int8 value into the top byte of an int32 lane, SCVTF with 24 fraction bits makes it
// float32. The bits are those of Dot4Q8WidenNEONAsm.
//
// Benchmark: BenchmarkQDotVariants (q8/tbl/neon).
//
// Revisions:
//   - 2027-01-02 12:22: initial creation
//
//go:noescape
func Dot4Q8TBLNEONAsm(a *QDotArgs)

// Dot4Q4WidenNEONAsm is the widen variant of the Q4 dot4 kernel (quant_arm64.s): the 4-bit
// values minus 8 as int8 (Q4SPLIT), then as Dot4Q8WidenNEONAsm.
//
// Benchmark: BenchmarkQDotVariants (q4/widen/neon).
//
// Revisions:
//   - 2026-12-19 10:31: initial creation
//   - 2027-01-02 12:22: Dot4Q4NEONAsm is now a variant, Dot4Q4WidenNEONAsm
//
//go:noescape
func Dot4Q4WidenNEONAsm(a *QDotArgs)

// Dot4Q4TBLNEONAsm is the TBL variant of the Q4 dot4 kernel (quant_arm64.s): XOR 0x88,
// SHL 4 and AND 0xf0 give 16 times the values as int8, TBL and SCVTF with 28 fraction bits
// make them float32, without a subtraction of 8. The bits are those of Dot4Q4WidenNEONAsm.
//
// Benchmark: BenchmarkQDotVariants (q4/tbl/neon).
//
// Revisions:
//   - 2027-01-02 12:22: initial creation
//
//go:noescape
func Dot4Q4TBLNEONAsm(a *QDotArgs)

// Dot4Q1NEONAsm is the assembly part of Dot4Q1NEON.
//
// Revisions:
//   - 2026-12-19 10:31: initial creation
//
//go:noescape
func Dot4Q1NEONAsm(a *QDotArgs)

// Dot4Q8NEON is the Q8 dot4 kernel of the neon set: the TBL variant, 1.18 times as fast as
// the widen variant (BenchmarkQDotVariants on the Jetson Orin Nano: 887 against 1047 us).
//
// Revisions:
//   - 2026-12-19 10:31: initial creation
//   - 2027-01-02 12:22: the TBL variant (Dot4Q8TBLNEONAsm)
func Dot4Q8NEON(a *QDotArgs) {
	if len(a.x) > 0 {
		Dot4Q8TBLNEONAsm(a)
	}
}

// Dot4Q4NEON is the Q4 dot4 kernel of the neon set: the TBL variant, 1.19 times as fast as
// the widen variant (BenchmarkQDotVariants on the Jetson Orin Nano: 950 against 1129 us).
//
// Revisions:
//   - 2026-12-19 10:31: initial creation
//   - 2027-01-02 12:22: the TBL variant (Dot4Q4TBLNEONAsm)
func Dot4Q4NEON(a *QDotArgs) {
	if len(a.x) > 0 {
		Dot4Q4TBLNEONAsm(a)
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

// DecodeQ8WidenNEONAsm is the widen variant of the Q8 decode kernel (DEC16, SSHLL and
// SCVTF): len(scales) blocks, not 0. The caller checks the bounds.
//
// Benchmark: BenchmarkDecodeVariants (q8/widen/neon).
//
// Revisions:
//   - 2026-12-22 17:55: initial creation
//   - 2027-01-02 12:22: DecodeQ8NEONAsm is now a variant, DecodeQ8WidenNEONAsm
//
//go:noescape
func DecodeQ8WidenNEONAsm(y []float32, q []byte, scales []float32)

// DecodeQ8TBLNEONAsm is the TBL variant of the Q8 decode kernel (DEC16T: TBL and SCVTF
// with 24 fraction bits), as DecodeQ8WidenNEONAsm, with the same bits.
//
// Benchmark: BenchmarkDecodeVariants (q8/tbl/neon).
//
// Revisions:
//   - 2027-01-02 12:22: initial creation
//
//go:noescape
func DecodeQ8TBLNEONAsm(y []float32, q []byte, scales []float32)

// DecodeQ4WidenNEONAsm is DecodeQ8WidenNEONAsm for Q4 blocks (Q4INTSPLIT, then DEC16).
//
// Benchmark: BenchmarkDecodeVariants (q4/widen/neon).
//
// Revisions:
//   - 2026-12-22 17:55: initial creation
//   - 2027-01-02 12:22: DecodeQ4NEONAsm is now a variant, DecodeQ4WidenNEONAsm
//
//go:noescape
func DecodeQ4WidenNEONAsm(y []float32, q []byte, scales []float32)

// DecodeQ4TBLNEONAsm is DecodeQ8TBLNEONAsm for Q4 blocks (Q4T: XOR 0x88, SHL 4, AND 0xf0,
// then DEC16T with 28 fraction bits), with the bits of DecodeQ4WidenNEONAsm.
//
// Benchmark: BenchmarkDecodeVariants (q4/tbl/neon).
//
// Revisions:
//   - 2027-01-02 12:22: initial creation
//
//go:noescape
func DecodeQ4TBLNEONAsm(y []float32, q []byte, scales []float32)

// DecodeQ1NEONAsm is DecodeQ8NEONAsm for Q1 blocks (decode_arm64.s, the steps of
// decode.h).
//
// Revisions:
//   - 2026-12-22 17:55: initial creation
//   - 2026-12-25 16:30: the steps of decode.h, 1.32 -> 0.96 ms on the Jetson Orin Nano
//
//go:noescape
func DecodeQ1NEONAsm(y []float32, q []byte, scales []float32)

// DecodeQ8NEON is the Q8 decode kernel of the neon set: the TBL variant, 1.21 times as fast
// as the widen variant (BenchmarkDecodeVariants on the Jetson Orin Nano: 867 against
// 1053 us).
//
// Revisions:
//   - 2026-12-22 17:55: initial creation
//   - 2027-01-02 12:22: the TBL variant (DecodeQ8TBLNEONAsm)
func DecodeQ8NEON(y []float32, q []byte, scales []float32) {
	if DecodeCheck(QKindQ8, y, q, scales) {
		DecodeQ8TBLNEONAsm(y, q, scales)
	}
}

// DecodeQ4NEON is the Q4 decode kernel of the neon set: the TBL variant, 1.26 times as fast
// as the widen variant (BenchmarkDecodeVariants on the Jetson Orin Nano: 934 against
// 1177 us).
//
// Revisions:
//   - 2026-12-22 17:55: initial creation
//   - 2027-01-02 12:22: the TBL variant (DecodeQ4TBLNEONAsm)
func DecodeQ4NEON(y []float32, q []byte, scales []float32) {
	if DecodeCheck(QKindQ4, y, q, scales) {
		DecodeQ4TBLNEONAsm(y, q, scales)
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

// The names of the variants of the neon kernels that widen the weights: with two SXTL steps or
// with one TBL.
//
// Revisions:
//   - 2027-01-02 13:21: initial creation
const (
	NameQ8Widen = "q8/widen/neon"
	NameQ8TBL   = "q8/tbl/neon"
	NameQ4Widen = "q4/widen/neon"
	NameQ4TBL   = "q4/tbl/neon"
)

// SimdQDotVariants gives the variants of the neon float dot4 kernels: widen and TBL, with
// the same bits.
//
// No benchmark: a list.
//
// Revisions:
//   - 2027-01-02 12:22: initial creation
func SimdQDotVariants() []QDotVariant {
	return []QDotVariant{
		{NameQ8Widen, QKindQ8, "", AsmQDot(Dot4Q8WidenNEONAsm)},
		{NameQ8TBL, QKindQ8, NameQ8Widen, AsmQDot(Dot4Q8TBLNEONAsm)},
		{NameQ4Widen, QKindQ4, "", AsmQDot(Dot4Q4WidenNEONAsm)},
		{NameQ4TBL, QKindQ4, NameQ4Widen, AsmQDot(Dot4Q4TBLNEONAsm)},
	}
}

// SimdDecodeVariants gives the variants of the neon decode kernels: widen and TBL, with
// the bits of the go decoders.
//
// No benchmark: a list.
//
// Revisions:
//   - 2027-01-02 12:22: initial creation
func SimdDecodeVariants() []DecodeVariant {
	return []DecodeVariant{
		{
			NameQ8Widen,
			QKindQ8,
			SameDecodeQ8Go,
			AsmDecode(QKindQ8, DecodeQ8WidenNEONAsm),
		},
		{NameQ8TBL, QKindQ8, SameDecodeQ8Go, AsmDecode(QKindQ8, DecodeQ8TBLNEONAsm)},
		{
			NameQ4Widen,
			QKindQ4,
			SameDecodeQ4Go,
			AsmDecode(QKindQ4, DecodeQ4WidenNEONAsm),
		},
		{NameQ4TBL, QKindQ4, SameDecodeQ4Go, AsmDecode(QKindQ4, DecodeQ4TBLNEONAsm)},
	}
}

// AsmQDot gives the function of QDotVariant for an assembly dot4 kernel: nothing for an
// empty x (as Dot4Q8NEON).
//
// No benchmark: a closure.
//
// Revisions:
//   - 2027-01-02 12:22: initial creation
func AsmQDot(asm func(a *QDotArgs)) func(a *QDotArgs) {
	return func(a *QDotArgs) {
		if len(a.x) > 0 {
			asm(a)
		}
	}
}

// AsmDecode gives the function of DecodeVariant for an assembly decode kernel: it checks
// the bounds (DecodeCheck).
//
// No benchmark: a closure.
//
// Revisions:
//   - 2027-01-02 12:22: initial creation
func AsmDecode(kind QKind, asm func(y []float32, q []byte, scales []float32)) func(
	y []float32, q []byte, scales []float32) {
	return func(y []float32, q []byte, scales []float32) {
		if DecodeCheck(kind, y, q, scales) {
			asm(y, q, scales)
		}
	}
}
