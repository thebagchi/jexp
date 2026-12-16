//go:build arm64 && !purego

package internal

// ExpSumLanes is the number of floats in one step of ExpSumNEONAsm.
const (
	ExpSumLanes = 4
)

// ExpSumNEONAsm is the assembly part of ExpSumNEON: len(x) floats, a multiple of 4, all
// at most m. The caller checks the length.
//
//go:noescape
func ExpSumNEONAsm(x []float32, m, scale float32) float32

// ExpSumNEON is ExpSumGo with NEON for x[j] <= m and scale > 0 (the softmax): 4 floats a
// step, with the method of Expf.
func ExpSumNEON(x []float32, m, scale float32) float32 {
	n4 := len(x) &^ (ExpSumLanes - 1)

	var sum float32
	if n4 > 0 {
		sum = ExpSumNEONAsm(x[:n4], m, scale)
	}

	return sum + ExpSumGo(x[n4:], m, scale)
}
