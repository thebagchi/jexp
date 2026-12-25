//go:build amd64 && !purego

package internal

// The decode kernels of the avx512, the avx2 and the sse sets (decode.h,
// decode_avx512_amd64.s, decode_avx2_amd64.s and decode_sse_amd64.s): y = d times the
// values of len(scales) blocks of q, the same bits as DecodeBlocksGo. DecodeCheck checks
// the bounds; the assembly has no tail.

// DecodeQ8AVX512Asm is the assembly part of DecodeQ8AVX512: len(scales) Q8 blocks.
//
// Benchmark: BenchmarkDecodeRow.
//
// Revisions:
//   - 2026-12-25 13:00: initial creation
//
//go:noescape
func DecodeQ8AVX512Asm(y []float32, q []byte, scales []float32)

// DecodeQ4AVX512Asm is the assembly part of DecodeQ4AVX512: len(scales) Q4 blocks.
//
// Benchmark: BenchmarkDecodeRow.
//
// Revisions:
//   - 2026-12-25 13:00: initial creation
//
//go:noescape
func DecodeQ4AVX512Asm(y []float32, q []byte, scales []float32)

// DecodeQ1AVX512Asm is the assembly part of DecodeQ1AVX512: len(scales) Q1 blocks.
//
// Benchmark: BenchmarkDecodeRow.
//
// Revisions:
//   - 2026-12-25 13:00: initial creation
//
//go:noescape
func DecodeQ1AVX512Asm(y []float32, q []byte, scales []float32)

// DecodeQ8AVX2Asm is the assembly part of DecodeQ8AVX2: len(scales) Q8 blocks.
//
// Benchmark: BenchmarkDecodeRow.
//
// Revisions:
//   - 2026-12-25 13:00: initial creation
//
//go:noescape
func DecodeQ8AVX2Asm(y []float32, q []byte, scales []float32)

// DecodeQ4AVX2Asm is the assembly part of DecodeQ4AVX2: len(scales) Q4 blocks.
//
// Benchmark: BenchmarkDecodeRow.
//
// Revisions:
//   - 2026-12-25 13:00: initial creation
//
//go:noescape
func DecodeQ4AVX2Asm(y []float32, q []byte, scales []float32)

// DecodeQ1AVX2Asm is the assembly part of DecodeQ1AVX2: len(scales) Q1 blocks.
//
// Benchmark: BenchmarkDecodeRow.
//
// Revisions:
//   - 2026-12-25 13:00: initial creation
//
//go:noescape
func DecodeQ1AVX2Asm(y []float32, q []byte, scales []float32)

// DecodeQ8SSEAsm is the assembly part of DecodeQ8SSE: len(scales) Q8 blocks.
//
// Benchmark: BenchmarkDecodeRow.
//
// Revisions:
//   - 2026-12-25 13:00: initial creation
//
//go:noescape
func DecodeQ8SSEAsm(y []float32, q []byte, scales []float32)

// DecodeQ4SSEAsm is the assembly part of DecodeQ4SSE: len(scales) Q4 blocks.
//
// Benchmark: BenchmarkDecodeRow.
//
// Revisions:
//   - 2026-12-25 13:00: initial creation
//
//go:noescape
func DecodeQ4SSEAsm(y []float32, q []byte, scales []float32)

// DecodeQ1SSEAsm is the assembly part of DecodeQ1SSE: len(scales) Q1 blocks.
//
// Benchmark: BenchmarkDecodeRow.
//
// Revisions:
//   - 2026-12-25 13:00: initial creation
//
//go:noescape
func DecodeQ1SSEAsm(y []float32, q []byte, scales []float32)

// DecodeQ8AVX512 is the Q8 decode kernel of the avx512 set (AVX-512).
//
// Revisions:
//   - 2026-12-25 13:00: initial creation
func DecodeQ8AVX512(y []float32, q []byte, scales []float32) {
	if DecodeCheck(QKindQ8, y, q, scales) {
		DecodeQ8AVX512Asm(y, q, scales)
	}
}

// DecodeQ4AVX512 is the Q4 decode kernel of the avx512 set (AVX-512).
//
// Revisions:
//   - 2026-12-25 13:00: initial creation
func DecodeQ4AVX512(y []float32, q []byte, scales []float32) {
	if DecodeCheck(QKindQ4, y, q, scales) {
		DecodeQ4AVX512Asm(y, q, scales)
	}
}

// DecodeQ1AVX512 is the Q1 decode kernel of the avx512 set (AVX-512).
//
// Revisions:
//   - 2026-12-25 13:00: initial creation
func DecodeQ1AVX512(y []float32, q []byte, scales []float32) {
	if DecodeCheck(QKindQ1, y, q, scales) {
		DecodeQ1AVX512Asm(y, q, scales)
	}
}

// DecodeQ8AVX2 is the Q8 decode kernel of the avx2 set (AVX2).
//
// Revisions:
//   - 2026-12-25 13:00: initial creation
func DecodeQ8AVX2(y []float32, q []byte, scales []float32) {
	if DecodeCheck(QKindQ8, y, q, scales) {
		DecodeQ8AVX2Asm(y, q, scales)
	}
}

// DecodeQ4AVX2 is the Q4 decode kernel of the avx2 set (AVX2).
//
// Revisions:
//   - 2026-12-25 13:00: initial creation
func DecodeQ4AVX2(y []float32, q []byte, scales []float32) {
	if DecodeCheck(QKindQ4, y, q, scales) {
		DecodeQ4AVX2Asm(y, q, scales)
	}
}

// DecodeQ1AVX2 is the Q1 decode kernel of the avx2 set (AVX2).
//
// Revisions:
//   - 2026-12-25 13:00: initial creation
func DecodeQ1AVX2(y []float32, q []byte, scales []float32) {
	if DecodeCheck(QKindQ1, y, q, scales) {
		DecodeQ1AVX2Asm(y, q, scales)
	}
}

// DecodeQ8SSE is the Q8 decode kernel of the sse set (SSE2).
//
// Revisions:
//   - 2026-12-25 13:00: initial creation
func DecodeQ8SSE(y []float32, q []byte, scales []float32) {
	if DecodeCheck(QKindQ8, y, q, scales) {
		DecodeQ8SSEAsm(y, q, scales)
	}
}

// DecodeQ4SSE is the Q4 decode kernel of the sse set (SSE2).
//
// Revisions:
//   - 2026-12-25 13:00: initial creation
func DecodeQ4SSE(y []float32, q []byte, scales []float32) {
	if DecodeCheck(QKindQ4, y, q, scales) {
		DecodeQ4SSEAsm(y, q, scales)
	}
}

// DecodeQ1SSE is the Q1 decode kernel of the sse set (SSE2).
//
// Revisions:
//   - 2026-12-25 13:00: initial creation
func DecodeQ1SSE(y []float32, q []byte, scales []float32) {
	if DecodeCheck(QKindQ1, y, q, scales) {
		DecodeQ1SSEAsm(y, q, scales)
	}
}
