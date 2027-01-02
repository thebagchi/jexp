//go:build !amd64

package internal

import "math"

// Q1Abs gives |v| for EncodeQ1Lanes on arm64 and the other GOARCH: math.Abs, one FABS on
// arm64, faster there than the cleared sign bit. The bits are the same.
//
// Revisions:
//   - 2027-01-02 06:51: initial creation
func Q1Abs(v float32) float32 {
	return float32(math.Abs(float64(v)))
}

// Q1FusedBits tells whether EncodeQ1Lanes gives the bits of each 16 values in the loop of
// the sums (Q1Bits of 16 values) or after it (Q1Bits of the 64 values). On arm64 the bits
// in the loop of the sums are faster (BenchmarkEncodeRowQ, Q1, go: 1211 against 1413 ns on
// the kit; the sequential EncodeQ1 1326 ns).
//
// Revisions:
//   - 2027-01-02 06:54: initial creation
const (
	Q1FusedBits = true
)

// Q1Bits gives the sign bits of x (at most 64 values) for EncodeQ1Lanes on arm64 and the
// other GOARCH: bit i is 1 where x[i] >= 0 (NaN gives 0, -0 gives 1). A shifted 0 or 1
// without a branch (CSET) is faster on the kit than the branch of kvq1_amd64.go.
//
// Benchmark: BenchmarkEncodeRowQ (Q1, go), inlined in EncodeQ1Lanes.
//
// Revisions:
//   - 2027-01-02 06:51: initial creation
//   - 2027-01-02 06:54: x of any length up to 64 (Q1FusedBits)
func Q1Bits(x []float32) uint64 {
	var w uint64

	for i, v := range x {
		var b uint64

		if v >= 0 {
			b = 1
		}

		w |= b << i
	}

	return w
}
