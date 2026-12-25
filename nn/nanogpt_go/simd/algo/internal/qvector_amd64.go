//go:build amd64 && !purego

package internal

// The Q8 encoders of the activations of the avx512, the avx2 and the sse sets (qencode.h,
// qvector_avx512_amd64.s, qvector_avx2_amd64.s and qvector_sse_amd64.s).

// EncodeBlocksAVX512Asm is the assembly part of EncodeBlocksAVX512: the len(scales) blocks
// of x. The caller checks the bounds.
//
// Revisions:
//   - 2026-12-25 12:30: initial creation
//
//go:noescape
func EncodeBlocksAVX512Asm(q []byte, scales []float32, sums []int32, x []float32)

// EncodeBlocksAVX2Asm is the assembly part of EncodeBlocksAVX2: the len(scales) blocks of
// x. The caller checks the bounds.
//
// Revisions:
//   - 2026-12-25 12:00: initial creation
//
//go:noescape
func EncodeBlocksAVX2Asm(q []byte, scales []float32, sums []int32, x []float32)

// EncodeBlocksSSEAsm is the assembly part of EncodeBlocksSSE: the len(scales) blocks of x.
// The caller checks the bounds.
//
// Revisions:
//   - 2026-12-25 12:00: initial creation
//
//go:noescape
func EncodeBlocksSSEAsm(q []byte, scales []float32, sums []int32, x []float32)

// EncodeBlocksAVX512 is EncodeBlocksGo with AVX-512, with the same bits for all x.
//
// Benchmark: BenchmarkEncodeBlocks.
//
// Revisions:
//   - 2026-12-25 12:30: initial creation
func EncodeBlocksAVX512(q []byte, scales []float32, sums []int32, x []float32) {
	if nb := len(scales); nb > 0 {
		var (
			_ = q[nb*QBlock8-1]
			_ = sums[nb-1]
			_ = x[nb*QBlock8-1]
		)

		EncodeBlocksAVX512Asm(q, scales, sums, x)
	}
}

// EncodeBlocksAVX2 is EncodeBlocksGo with AVX2, with the same bits for all x.
//
// Benchmark: BenchmarkEncodeBlocks.
//
// Revisions:
//   - 2026-12-25 12:00: initial creation
func EncodeBlocksAVX2(q []byte, scales []float32, sums []int32, x []float32) {
	if nb := len(scales); nb > 0 {
		var (
			_ = q[nb*QBlock8-1]
			_ = sums[nb-1]
			_ = x[nb*QBlock8-1]
		)

		EncodeBlocksAVX2Asm(q, scales, sums, x)
	}
}

// EncodeBlocksSSE is EncodeBlocksGo with SSE2, with the same bits for all x.
//
// Benchmark: BenchmarkEncodeBlocks.
//
// Revisions:
//   - 2026-12-25 12:00: initial creation
func EncodeBlocksSSE(q []byte, scales []float32, sums []int32, x []float32) {
	if nb := len(scales); nb > 0 {
		var (
			_ = q[nb*QBlock8-1]
			_ = sums[nb-1]
			_ = x[nb*QBlock8-1]
		)

		EncodeBlocksSSEAsm(q, scales, sums, x)
	}
}
