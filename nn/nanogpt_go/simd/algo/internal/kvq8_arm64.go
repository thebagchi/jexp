//go:build arm64 && !purego

package internal

// The values kernels of the neon set (kvq8.go, kvq.go): Q8, Q4 and Q1 rows, with all
// variants (SimdAxpyVariants). The assembly code is in kvq8_arm64.s (64 values of a row in
// one step) and kvq_arm64.s (the steps of kvq8.h). The set uses the fastest variant of
// each kind: biastbl for Q8 and Q4, bias for Q1.

// AxpyRowsQ8WidenNEONAsm is the widen variant of the neon Q8 values kernel (kvq8_arm64.s):
// SXTL and SADDL widen the int8 values, len(o) a multiple of QChunkNEON, the rows len(o)
// bytes apart. The caller checks the bounds.
//
// Benchmark: BenchmarkAxpyVariants (q8/widen/neon).
//
// Revisions:
//   - 2026-12-27 06:00: initial creation
//   - 2027-01-01 22:31: AxpyRowsQ8NEONAsm is now a variant, AxpyRowsQ8WidenNEONAsm
//
//go:noescape
func AxpyRowsQ8WidenNEONAsm(o []float32, q []byte, scales, p []float32)

// AxpyRowsQ8BiasTBLNEONAsm is the bias and TBL variant of the neon Q8 values kernel
// (kvq8_arm64.s): the unsigned values v + 128, widened by TBL, and -128 times the sum of
// the factors of the rows at the end of a chunk. As AxpyRowsQ8WidenNEONAsm for the rest.
//
// Benchmark: BenchmarkAxpyVariants (q8/biastbl/neon).
//
// Revisions:
//   - 2027-01-01 22:31: initial creation
//
//go:noescape
func AxpyRowsQ8BiasTBLNEONAsm(o []float32, q []byte, scales, p []float32)

// AxpyRowsQ4StepsNEONAsm is the steps variant of the neon Q4 values kernel (QO4_ROW of
// kvq8.h, kvq_arm64.s): the rows len(o)/2 bytes apart, len(o) a multiple of QBlock4. The
// caller checks the bounds.
//
// Benchmark: BenchmarkAxpyVariants (q4/steps/neon).
//
// Revisions:
//   - 2027-01-01 22:31: initial creation
//
//go:noescape
func AxpyRowsQ4StepsNEONAsm(o []float32, q []byte, scales, p []float32)

// AxpyRowsQ4SplitNEONAsm is the split variant of the neon Q4 values kernel (kvq8_arm64.s):
// the int8 values v - 8 from an XOR and 3 shifts, as the widen variant of Q8; the rows
// len(o)/2 bytes apart, len(o) a multiple of QChunkNEON. The caller checks the bounds.
//
// Benchmark: BenchmarkAxpyVariants (q4/split/neon).
//
// Revisions:
//   - 2027-01-01 21:59: initial creation
//   - 2027-01-01 22:31: AxpyRowsQ4NEONAsm is now a variant, AxpyRowsQ4SplitNEONAsm
//
//go:noescape
func AxpyRowsQ4SplitNEONAsm(o []float32, q []byte, scales, p []float32)

// AxpyRowsQ4BiasNEONAsm is the bias variant of the neon Q4 values kernel (kvq8_arm64.s):
// the unsigned 4-bit values, UXTL and UADDL, and -8 times the sum of the factors of the
// rows at the end of a chunk. As AxpyRowsQ4SplitNEONAsm for the rest.
//
// Benchmark: BenchmarkAxpyVariants (q4/bias/neon).
//
// Revisions:
//   - 2027-01-01 22:31: initial creation
//
//go:noescape
func AxpyRowsQ4BiasNEONAsm(o []float32, q []byte, scales, p []float32)

// AxpyRowsQ4BiasTBLNEONAsm is the bias and TBL variant of the neon Q4 values kernel
// (kvq8_arm64.s): AxpyRowsQ4BiasNEONAsm with TBL in place of UXTL and UADDL.
//
// Benchmark: BenchmarkAxpyVariants (q4/biastbl/neon).
//
// Revisions:
//   - 2027-01-01 22:31: initial creation
//
//go:noescape
func AxpyRowsQ4BiasTBLNEONAsm(o []float32, q []byte, scales, p []float32)

// AxpyRowsQ4TBLNEONAsm is the TBL variant of the neon Q4 values kernel (kvq8_arm64.s): the
// int8 values of AxpyRowsQ4SplitNEONAsm, TBL to the top byte of each lane and SSHR by 24.
//
// Benchmark: BenchmarkAxpyVariants (q4/tbl/neon).
//
// Revisions:
//   - 2027-01-01 22:31: initial creation
//
//go:noescape
func AxpyRowsQ4TBLNEONAsm(o []float32, q []byte, scales, p []float32)

// AxpyRowsQ1StepsNEONAsm is the steps variant of the neon Q1 values kernel (QO1_ROW of
// kvq8.h, kvq_arm64.s): the rows len(o)/8 bytes apart, len(o) a multiple of QRowBlock1;
// the same bits as AxpyRowsQ1Go. The caller checks the bounds.
//
// Benchmark: BenchmarkAxpyVariants (q1/steps/neon).
//
// Revisions:
//   - 2027-01-01 21:59: initial creation
//   - 2027-01-01 22:31: AxpyRowsQ1NEONAsm is now a variant, AxpyRowsQ1StepsNEONAsm
//
//go:noescape
func AxpyRowsQ1StepsNEONAsm(o []float32, q []byte, scales, p []float32)

// AxpyRowsQ1TestNEONAsm is the test variant of the neon Q1 values kernel (kvq8_arm64.s):
// CMTST, BIC and EOR give +f or -f for 64 values a step; the same bits as AxpyRowsQ1Go.
// As AxpyRowsQ1StepsNEONAsm for the rest.
//
// Benchmark: BenchmarkAxpyVariants (q1/test/neon).
//
// Revisions:
//   - 2027-01-01 22:31: initial creation
//
//go:noescape
func AxpyRowsQ1TestNEONAsm(o []float32, q []byte, scales, p []float32)

// AxpyRowsQ1BiasNEONAsm is the bias variant of the neon Q1 values kernel (kvq8_arm64.s):
// CMTST and AND give 2f or 0, and the sum of the factors of the rows is subtracted at the
// end of a chunk; the same bits as AxpyRowsQ1BiasGo. As AxpyRowsQ1StepsNEONAsm for the
// rest.
//
// Benchmark: BenchmarkAxpyVariants (q1/bias/neon).
//
// Revisions:
//   - 2027-01-01 22:31: initial creation
//
//go:noescape
func AxpyRowsQ1BiasNEONAsm(o []float32, q []byte, scales, p []float32)

// AxpyRowsQ8NEON is axpyrq8 with NEON (AxpyRowsQ8BiasTBLNEONAsm) for rows of a multiple of
// QChunkNEON values, else AxpyRowsQ8Go.
//
// Benchmark: BenchmarkAxpyRowsQ8 (neon).
//
// Revisions:
//   - 2026-12-27 06:00: initial creation
//   - 2027-01-01 22:31: the biastbl variant (22.3 -> 21.2 us)
func AxpyRowsQ8NEON(o []float32, r QRows, p []float32) {
	if r.n%QChunkNEON != 0 {
		AxpyRowsQ8Go(o, r, p)

		return
	}

	if CheckQRows(r, len(p)) {
		AxpyRowsQ8BiasTBLNEONAsm(o[:r.n], r.q, r.scales, p)
	}
}

// AxpyRowsQ4NEON is axpyrq4 with NEON (AxpyRowsQ4BiasTBLNEONAsm) for rows of a multiple of
// QChunkNEON values, else AxpyRowsQ4BiasGo.
//
// Benchmark: BenchmarkAxpyRowsQ (q4, neon).
//
// Revisions:
//   - 2027-01-01 21:59: initial creation
//   - 2027-01-01 22:31: the biastbl variant (27.6 -> 21.1 us)
func AxpyRowsQ4NEON(o []float32, r QRows, p []float32) {
	if r.n%QChunkNEON != 0 {
		AxpyRowsQ4BiasGo(o, r, p)

		return
	}

	if CheckQRows(r, len(p)) {
		AxpyRowsQ4BiasTBLNEONAsm(o[:r.n], r.q, r.scales, p)
	}
}

// AxpyRowsQ1NEON is axpyrq1 with NEON (AxpyRowsQ1BiasNEONAsm).
//
// Benchmark: BenchmarkAxpyRowsQ (q1, neon).
//
// Revisions:
//   - 2027-01-01 21:59: initial creation
//   - 2027-01-01 22:31: the bias variant (27.7 -> 16.6 us)
func AxpyRowsQ1NEON(o []float32, r QRows, p []float32) {
	if CheckQRows(r, len(p)) {
		AxpyRowsQ1BiasNEONAsm(o[:r.n], r.q, r.scales, p)
	}
}

// SimdAxpyVariants gives the variants of the values kernels of the neon set
// (AxpyVariants).
//
// No benchmark: a list.
//
// Revisions:
//   - 2027-01-01 22:31: initial creation
func SimdAxpyVariants() []AxpyVariant {
	const q1 = QRowBlock1

	return []AxpyVariant{
		{"q8/widen/neon", QKindQ8, QChunkNEON, "", AsmAxpy(AxpyRowsQ8WidenNEONAsm)},
		{"q8/biastbl/neon", QKindQ8, QChunkNEON, "", AsmAxpy(AxpyRowsQ8BiasTBLNEONAsm)},
		{"q4/steps/neon", QKindQ4, QBlock4, "", AsmAxpy(AxpyRowsQ4StepsNEONAsm)},
		{"q4/split/neon", QKindQ4, QChunkNEON, "", AsmAxpy(AxpyRowsQ4SplitNEONAsm)},
		{"q4/bias/neon", QKindQ4, QChunkNEON, "", AsmAxpy(AxpyRowsQ4BiasNEONAsm)},
		{"q4/biastbl/neon", QKindQ4, QChunkNEON, "", AsmAxpy(AxpyRowsQ4BiasTBLNEONAsm)},
		{"q4/tbl/neon", QKindQ4, QChunkNEON, "", AsmAxpy(AxpyRowsQ4TBLNEONAsm)},
		{"q1/steps/neon", QKindQ1, q1, SameQ1Go, AsmAxpy(AxpyRowsQ1StepsNEONAsm)},
		{"q1/test/neon", QKindQ1, q1, SameQ1Go, AsmAxpy(AxpyRowsQ1TestNEONAsm)},
		{"q1/bias/neon", QKindQ1, q1, SameQ1BiasGo, AsmAxpy(AxpyRowsQ1BiasNEONAsm)},
	}
}

// EncodeRowQ4NEONAsm is the Q4 encoder of the neon set (kvq8.h, kvq_arm64.s): the
// len(scales) blocks of x into q; it gives the number of blocks before a block for
// EncodeQ4 (AsmEncodeQ4). The caller checks the bounds.
//
// Benchmark: BenchmarkEncodeRowQ (Q4, neon).
//
// Revisions:
//   - 2027-01-01 23:36: initial creation
//
//go:noescape
func EncodeRowQ4NEONAsm(q []byte, scales, x []float32) int

// EncodeRowQ1NEONAsm is the Q1 encoder of the neon set (kvq8.h, kvq_arm64.s): the
// len(scales) blocks of x into q. The caller checks the bounds.
//
// Benchmark: BenchmarkEncodeRowQ (Q1, neon).
//
// Revisions:
//   - 2027-01-01 23:41: initial creation
//
//go:noescape
func EncodeRowQ1NEONAsm(q []byte, scales, x []float32)
