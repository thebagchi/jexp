//go:build amd64 && !purego

package internal

// The values kernels of the avx512, avx2 and sse sets (kvq8.go, kvq.go): Q8, Q4 and Q1
// rows. The assembly code is in kvq8_avx512_amd64.s, kvq8_avx2_amd64.s and
// kvq8_sse_amd64.s, with the steps of kvq8.h.

// AxpyRowsQ8AVX512Asm is the assembly part of AxpyRowsQ8AVX512: the rows len(o) bytes apart
// (len(o) a multiple of QBlock8). The caller checks the bounds.
//
// Revisions:
//   - 2026-12-27 06:00: initial creation
//
//go:noescape
func AxpyRowsQ8AVX512Asm(o []float32, q []byte, scales, p []float32)

// AxpyRowsQ8AVX512 is axpyrq8 with AVX512F.
//
// Benchmark: BenchmarkAxpyRowsQ8 (avx512).
//
// Revisions:
//   - 2026-12-27 06:00: initial creation
func AxpyRowsQ8AVX512(o []float32, r QRows, p []float32) {
	if CheckQRows(r, len(p)) {
		AxpyRowsQ8AVX512Asm(o[:r.n], r.q, r.scales, p)
	}
}

// AxpyRowsQ8AVX2Asm is the assembly part of AxpyRowsQ8AVX2: the rows len(o) bytes apart
// (len(o) a multiple of QBlock8). The caller checks the bounds.
//
// Revisions:
//   - 2026-12-27 06:00: initial creation
//
//go:noescape
func AxpyRowsQ8AVX2Asm(o []float32, q []byte, scales, p []float32)

// AxpyRowsQ8AVX2 is axpyrq8 with AVX2.
//
// Benchmark: BenchmarkAxpyRowsQ8 (avx2).
//
// Revisions:
//   - 2026-12-27 06:00: initial creation
func AxpyRowsQ8AVX2(o []float32, r QRows, p []float32) {
	if CheckQRows(r, len(p)) {
		AxpyRowsQ8AVX2Asm(o[:r.n], r.q, r.scales, p)
	}
}

// AxpyRowsQ8SSEAsm is the assembly part of AxpyRowsQ8SSE: the rows len(o) bytes apart
// (len(o) a multiple of QBlock8). The caller checks the bounds.
//
// Revisions:
//   - 2026-12-27 06:00: initial creation
//
//go:noescape
func AxpyRowsQ8SSEAsm(o []float32, q []byte, scales, p []float32)

// AxpyRowsQ8SSE is axpyrq8 with SSE2.
//
// Benchmark: BenchmarkAxpyRowsQ8 (sse).
//
// Revisions:
//   - 2026-12-27 06:00: initial creation
func AxpyRowsQ8SSE(o []float32, r QRows, p []float32) {
	if CheckQRows(r, len(p)) {
		AxpyRowsQ8SSEAsm(o[:r.n], r.q, r.scales, p)
	}
}

// AxpyRowsQ4AVX512Asm is the assembly part of AxpyRowsQ4AVX512: the rows len(o)/2 bytes apart
// (len(o) a multiple of 32). The caller checks the bounds.
//
// Revisions:
//   - 2027-01-01 21:59: initial creation
//
//go:noescape
func AxpyRowsQ4AVX512Asm(o []float32, q []byte, scales, p []float32)

// AxpyRowsQ4AVX512 is axpyrq4 with AVX512F (the bias variant, AxpyRowsQ4BiasAVX512Asm).
//
// Benchmark: BenchmarkAxpyRowsQ (q4, avx512).
//
// Revisions:
//   - 2027-01-01 21:59: initial creation
//   - 2027-01-01 22:32: the bias variant (as avx2)
func AxpyRowsQ4AVX512(o []float32, r QRows, p []float32) {
	if CheckQRows(r, len(p)) {
		AxpyRowsQ4BiasAVX512Asm(o[:r.n], r.q, r.scales, p)
	}
}

// AxpyRowsQ1AVX512Asm is the assembly part of AxpyRowsQ1AVX512: the rows len(o)/8 bytes apart
// (len(o) a multiple of 64). The caller checks the bounds.
//
// Revisions:
//   - 2027-01-01 21:59: initial creation
//
//go:noescape
func AxpyRowsQ1AVX512Asm(o []float32, q []byte, scales, p []float32)

// AxpyRowsQ1AVX512 is axpyrq1 with AVX512F (the bias variant, AxpyRowsQ1BiasAVX512Asm).
//
// Benchmark: BenchmarkAxpyRowsQ (q1, avx512).
//
// Revisions:
//   - 2027-01-01 21:59: initial creation
//   - 2027-01-01 22:32: the bias variant (as avx2)
func AxpyRowsQ1AVX512(o []float32, r QRows, p []float32) {
	if CheckQRows(r, len(p)) {
		AxpyRowsQ1BiasAVX512Asm(o[:r.n], r.q, r.scales, p)
	}
}

// AxpyRowsQ4AVX2Asm is the assembly part of AxpyRowsQ4AVX2: the rows len(o)/2 bytes apart
// (len(o) a multiple of 32). The caller checks the bounds.
//
// Revisions:
//   - 2027-01-01 21:59: initial creation
//
//go:noescape
func AxpyRowsQ4AVX2Asm(o []float32, q []byte, scales, p []float32)

// AxpyRowsQ4AVX2 is axpyrq4 with AVX2 (the bias variant, AxpyRowsQ4BiasAVX2Asm).
//
// Benchmark: BenchmarkAxpyRowsQ (q4, avx2).
//
// Revisions:
//   - 2027-01-01 21:59: initial creation
//   - 2027-01-01 22:32: the bias variant (5.48 -> 4.29 us)
func AxpyRowsQ4AVX2(o []float32, r QRows, p []float32) {
	if CheckQRows(r, len(p)) {
		AxpyRowsQ4BiasAVX2Asm(o[:r.n], r.q, r.scales, p)
	}
}

// AxpyRowsQ1AVX2Asm is the assembly part of AxpyRowsQ1AVX2: the rows len(o)/8 bytes apart
// (len(o) a multiple of 64). The caller checks the bounds.
//
// Revisions:
//   - 2027-01-01 21:59: initial creation
//
//go:noescape
func AxpyRowsQ1AVX2Asm(o []float32, q []byte, scales, p []float32)

// AxpyRowsQ1AVX2 is axpyrq1 with AVX2 (the bias variant, AxpyRowsQ1BiasAVX2Asm).
//
// Benchmark: BenchmarkAxpyRowsQ (q1, avx2).
//
// Revisions:
//   - 2027-01-01 21:59: initial creation
//   - 2027-01-01 22:32: the bias variant (5.63 -> 5.17 us)
func AxpyRowsQ1AVX2(o []float32, r QRows, p []float32) {
	if CheckQRows(r, len(p)) {
		AxpyRowsQ1BiasAVX2Asm(o[:r.n], r.q, r.scales, p)
	}
}

// AxpyRowsQ4SSEAsm is the assembly part of AxpyRowsQ4SSE: the rows len(o)/2 bytes apart
// (len(o) a multiple of 32). The caller checks the bounds.
//
// Revisions:
//   - 2027-01-01 21:59: initial creation
//
//go:noescape
func AxpyRowsQ4SSEAsm(o []float32, q []byte, scales, p []float32)

// AxpyRowsQ4SSE is axpyrq4 with SSE2 (the bias variant, AxpyRowsQ4BiasSSEAsm).
//
// Benchmark: BenchmarkAxpyRowsQ (q4, sse).
//
// Revisions:
//   - 2027-01-01 21:59: initial creation
//   - 2027-01-01 22:32: the bias variant (18.54 -> 14.13 us)
func AxpyRowsQ4SSE(o []float32, r QRows, p []float32) {
	if CheckQRows(r, len(p)) {
		AxpyRowsQ4BiasSSEAsm(o[:r.n], r.q, r.scales, p)
	}
}

// AxpyRowsQ1SSEAsm is the assembly part of AxpyRowsQ1SSE: the rows len(o)/8 bytes apart
// (len(o) a multiple of 64). The caller checks the bounds.
//
// Revisions:
//   - 2027-01-01 21:59: initial creation
//
//go:noescape
func AxpyRowsQ1SSEAsm(o []float32, q []byte, scales, p []float32)

// AxpyRowsQ1SSE is axpyrq1 with SSE2 (the bias variant, AxpyRowsQ1BiasSSEAsm).
//
// Benchmark: BenchmarkAxpyRowsQ (q1, sse).
//
// Revisions:
//   - 2027-01-01 21:59: initial creation
//   - 2027-01-01 22:32: the bias variant (19.89 -> 16.45 us)
func AxpyRowsQ1SSE(o []float32, r QRows, p []float32) {
	if CheckQRows(r, len(p)) {
		AxpyRowsQ1BiasSSEAsm(o[:r.n], r.q, r.scales, p)
	}
}

// AxpyRowsQ4BiasAVX512Asm is the bias variant of AxpyRowsQ4AVX512Asm (QO4B_ROW, kvq8.h):
// the same bits as AxpyRowsQ4BiasGo.
//
// Benchmark: BenchmarkAxpyVariants (q4/bias/avx512).
//
// Revisions:
//   - 2027-01-01 22:22: initial creation
//
//go:noescape
func AxpyRowsQ4BiasAVX512Asm(o []float32, q []byte, scales, p []float32)

// AxpyRowsQ1BiasAVX512Asm is the bias variant of AxpyRowsQ1AVX512Asm (QO1B_ROW, kvq8.h):
// the same bits as AxpyRowsQ1BiasGo (no FMA in Q1).
//
// Benchmark: BenchmarkAxpyVariants (q1/bias/avx512).
//
// Revisions:
//   - 2027-01-01 22:22: initial creation
//
//go:noescape
func AxpyRowsQ1BiasAVX512Asm(o []float32, q []byte, scales, p []float32)

// AxpyRowsQ4BiasAVX2Asm is the bias variant of AxpyRowsQ4AVX2Asm (QO4B_ROW, kvq8.h):
// the same bits as AxpyRowsQ4BiasGo.
//
// Benchmark: BenchmarkAxpyVariants (q4/bias/avx2).
//
// Revisions:
//   - 2027-01-01 22:22: initial creation
//
//go:noescape
func AxpyRowsQ4BiasAVX2Asm(o []float32, q []byte, scales, p []float32)

// AxpyRowsQ1BiasAVX2Asm is the bias variant of AxpyRowsQ1AVX2Asm (QO1B_ROW, kvq8.h):
// the same bits as AxpyRowsQ1BiasGo (no FMA in Q1).
//
// Benchmark: BenchmarkAxpyVariants (q1/bias/avx2).
//
// Revisions:
//   - 2027-01-01 22:22: initial creation
//
//go:noescape
func AxpyRowsQ1BiasAVX2Asm(o []float32, q []byte, scales, p []float32)

// AxpyRowsQ4BiasSSEAsm is the bias variant of AxpyRowsQ4SSEAsm (QO4B_ROW, kvq8.h):
// the same bits as AxpyRowsQ4BiasGo.
//
// Benchmark: BenchmarkAxpyVariants (q4/bias/sse).
//
// Revisions:
//   - 2027-01-01 22:22: initial creation
//
//go:noescape
func AxpyRowsQ4BiasSSEAsm(o []float32, q []byte, scales, p []float32)

// AxpyRowsQ1BiasSSEAsm is the bias variant of AxpyRowsQ1SSEAsm (QO1B_ROW, kvq8.h):
// the same bits as AxpyRowsQ1BiasGo (no FMA in Q1).
//
// Benchmark: BenchmarkAxpyVariants (q1/bias/sse).
//
// Revisions:
//   - 2027-01-01 22:22: initial creation
//
//go:noescape
func AxpyRowsQ1BiasSSEAsm(o []float32, q []byte, scales, p []float32)

// SimdAxpyVariants gives the variants of the values kernels of the sets of this CPU
// (AxpyVariants): for avx512, avx2 and sse the kernels of kvq8.h (steps, bias; the sets
// use bias for Q4 and Q1).
//
// No benchmark: a list.
//
// Revisions:
//   - 2027-01-01 22:22: initial creation
func SimdAxpyVariants() []AxpyVariant {
	var v []AxpyVariant

	for _, k := range SimdKernels() {
		switch k.name {
		case "avx512":
			v = append(v, SetAxpyVariants(k.name, AxpyAsms{
				q8:  AxpyRowsQ8AVX512Asm,
				q4:  AxpyRowsQ4AVX512Asm,
				q4b: AxpyRowsQ4BiasAVX512Asm,
				q1:  AxpyRowsQ1AVX512Asm,
				q1b: AxpyRowsQ1BiasAVX512Asm,
			})...)
		case "avx2":
			v = append(v, SetAxpyVariants(k.name, AxpyAsms{
				q8:  AxpyRowsQ8AVX2Asm,
				q4:  AxpyRowsQ4AVX2Asm,
				q4b: AxpyRowsQ4BiasAVX2Asm,
				q1:  AxpyRowsQ1AVX2Asm,
				q1b: AxpyRowsQ1BiasAVX2Asm,
			})...)
		case "sse":
			v = append(v, SetAxpyVariants(k.name, AxpyAsms{
				q8:  AxpyRowsQ8SSEAsm,
				q4:  AxpyRowsQ4SSEAsm,
				q4b: AxpyRowsQ4BiasSSEAsm,
				q1:  AxpyRowsQ1SSEAsm,
				q1b: AxpyRowsQ1BiasSSEAsm,
			})...)
		}
	}

	return v
}

// AxpyAsms are the assembly values kernels of one amd64 set (kvq8_amd64.h): Q8, Q4 and Q1,
// with the bias variants of Q4 (q4b) and Q1 (q1b).
//
// Revisions:
//   - 2027-01-01 22:22: initial creation
type AxpyAsms struct {
	q8, q4, q4b, q1, q1b func(o []float32, q []byte, scales, p []float32)
}

// SetAxpyVariants gives the variants of one amd64 set.
//
// No benchmark: a list.
//
// Revisions:
//   - 2027-01-01 22:22: initial creation
func SetAxpyVariants(set string, a AxpyAsms) []AxpyVariant {
	return []AxpyVariant{
		{"q8/steps/" + set, QKindQ8, QBlock8, "", AsmAxpy(a.q8)},
		{"q4/steps/" + set, QKindQ4, QBlock4, "", AsmAxpy(a.q4)},
		{"q4/bias/" + set, QKindQ4, QBlock4, "", AsmAxpy(a.q4b)},
		{"q1/steps/" + set, QKindQ1, QRowBlock1, SameQ1Go, AsmAxpy(a.q1)},
		{"q1/bias/" + set, QKindQ1, QRowBlock1, SameQ1BiasGo, AsmAxpy(a.q1b)},
	}
}

// EncodeRowQ4AVX512Asm is the Q4 encoder of the avx512 set (NAME_QENC4 of kvq8_amd64.h,
// AVX512F): the len(scales) blocks of x into q; it gives the number of blocks before a block
// for EncodeQ4 (AsmEncodeQ4). The caller checks the bounds.
//
// Benchmark: BenchmarkEncodeRowQ (Q4, avx512).
//
// Revisions:
//   - 2027-01-01 23:36: initial creation
//
//go:noescape
func EncodeRowQ4AVX512Asm(q []byte, scales, x []float32) int

// EncodeRowQ4AVX2Asm is the Q4 encoder of the avx2 set (NAME_QENC4 of kvq8_amd64.h,
// AVX2): the len(scales) blocks of x into q; it gives the number of blocks before a block
// for EncodeQ4 (AsmEncodeQ4). The caller checks the bounds.
//
// Benchmark: BenchmarkEncodeRowQ (Q4, avx2).
//
// Revisions:
//   - 2027-01-01 23:36: initial creation
//
//go:noescape
func EncodeRowQ4AVX2Asm(q []byte, scales, x []float32) int

// EncodeRowQ4SSEAsm is the Q4 encoder of the sse set (NAME_QENC4 of kvq8_amd64.h,
// SSE2): the len(scales) blocks of x into q; it gives the number of blocks before a block
// for EncodeQ4 (AsmEncodeQ4). The caller checks the bounds.
//
// Benchmark: BenchmarkEncodeRowQ (Q4, sse).
//
// Revisions:
//   - 2027-01-01 23:36: initial creation
//
//go:noescape
func EncodeRowQ4SSEAsm(q []byte, scales, x []float32) int

// EncodeRowQ1AVX512Asm is the Q1 encoder of the avx512 set (NAME_QENC1 of kvq8_amd64.h,
// AVX512F): the len(scales) blocks of x into q. The caller checks the bounds.
//
// Benchmark: BenchmarkEncodeRowQ (Q1, avx512).
//
// Revisions:
//   - 2027-01-01 23:41: initial creation
//
//go:noescape
func EncodeRowQ1AVX512Asm(q []byte, scales, x []float32)

// EncodeRowQ1AVX2Asm is the Q1 encoder of the avx2 set (NAME_QENC1 of kvq8_amd64.h,
// AVX2): the len(scales) blocks of x into q. The caller checks the bounds.
//
// Benchmark: BenchmarkEncodeRowQ (Q1, avx2).
//
// Revisions:
//   - 2027-01-01 23:41: initial creation
//
//go:noescape
func EncodeRowQ1AVX2Asm(q []byte, scales, x []float32)

// EncodeRowQ1SSEAsm is the Q1 encoder of the sse set (NAME_QENC1 of kvq8_amd64.h,
// SSE2): the len(scales) blocks of x into q. The caller checks the bounds.
//
// Benchmark: BenchmarkEncodeRowQ (Q1, sse).
//
// Revisions:
//   - 2027-01-01 23:41: initial creation
//
//go:noescape
func EncodeRowQ1SSEAsm(q []byte, scales, x []float32)
