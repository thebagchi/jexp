package internal

import "math"

// Q1Abs gives |v| for EncodeQ1Lanes on amd64: the sign bit cleared, faster here than
// math.Abs.
//
// Revisions:
//   - 2027-01-02 06:51: initial creation
func Q1Abs(v float32) float32 {
	return math.Float32frombits(math.Float32bits(v) & AbsMask)
}

// Q1FusedBits tells whether EncodeQ1Lanes gives the bits of each 16 values in the loop of
// the sums (Q1Bits of 16 values) or after it (Q1Bits of the 64 values). On amd64 the loop
// after the sums is faster (BenchmarkEncodeRowQ, Q1, go: 715 against 829 ns on the PC; the
// sequential EncodeQ1 824 ns).
//
// Revisions:
//   - 2027-01-02 06:54: initial creation
const (
	Q1FusedBits = false
)

// Q1Bits gives the sign bits of x (at most 64 values) for EncodeQ1Lanes on amd64: bit i is
// 1 where x[i] >= 0 (NaN gives 0, -0 gives 1). The branch is faster here than a shifted 0
// or 1 (with the bits in the loop of the sums: 829 against 1040 ns).
//
// Benchmark: BenchmarkEncodeRowQ (Q1, go), inlined in EncodeQ1Lanes.
//
// Revisions:
//   - 2027-01-02 06:51: initial creation
//   - 2027-01-02 06:54: x of any length up to 64 (Q1FusedBits)
func Q1Bits(x []float32) uint64 {
	var w uint64

	for i, v := range x {
		if v >= 0 {
			w |= 1 << i
		}
	}

	return w
}
