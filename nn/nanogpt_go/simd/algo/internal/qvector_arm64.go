//go:build arm64 && !purego

package internal

// EncodeBlocksNEONAsm is the assembly part of EncodeBlocksNEON: it writes the blocks of x
// until a block with a scale that is 0 or subnormal, and gives the number of blocks done.
// The caller checks the bounds.
//
// Revisions:
//   - 2026-12-25 00:30: initial creation
//
//go:noescape
func EncodeBlocksNEONAsm(q []byte, scales []float32, sums []int32, x []float32) int

// EncodeBlocksNEON is EncodeBlocksGo with NEON, with the same bits. A block with a scale
// that is 0 or subnormal (all |x| < 127 * 2^-126) goes to EncodeQ8 and SumQ8.
//
// Benchmark: BenchmarkEncodeBlocks.
//
// Revisions:
//   - 2026-12-25 00:30: initial creation
func EncodeBlocksNEON(q []byte, scales []float32, sums []int32, x []float32) {
	nb := len(scales)
	if nb == 0 {
		return
	}

	var (
		_ = q[nb*QBlock8-1]
		_ = sums[nb-1]
		_ = x[nb*QBlock8-1]
	)

	for b := 0; b < nb; {
		b += EncodeBlocksNEONAsm(q[b*QBlock8:], scales[b:nb], sums[b:], x[b*QBlock8:])
		if b < nb {
			block := q[b*QBlock8 : (b+1)*QBlock8]
			scales[b] = EncodeQ8(x[b*QBlock8:(b+1)*QBlock8], block)
			sums[b] = SumQ8(block)
			b++
		}
	}
}
