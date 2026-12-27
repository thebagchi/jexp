//go:build arm64 && !purego

package internal

// The Q8 values kernel of the neon set (kvq8.go). The assembly code is in kvq8_arm64.s.

// AxpyRowsQ8NEONAsm is the assembly part of AxpyRowsQ8NEON: len(o) a multiple of
// QChunkNEON, the rows len(o) bytes apart. The caller checks the bounds.
//
// Revisions:
//   - 2026-12-27 06:00: initial creation
//
//go:noescape
func AxpyRowsQ8NEONAsm(o []float32, q []byte, scales, p []float32)

// AxpyRowsQ8NEON is axpyrq8 with NEON for rows of a multiple of QChunkNEON values, else
// AxpyRowsQ8Go.
//
// Benchmark: BenchmarkAxpyRowsQ8 (neon).
//
// Revisions:
//   - 2026-12-27 06:00: initial creation
func AxpyRowsQ8NEON(o []float32, r QRows, p []float32) {
	if r.n%QChunkNEON != 0 {
		AxpyRowsQ8Go(o, r, p)

		return
	}

	if CheckQRows(r, len(p)) {
		AxpyRowsQ8NEONAsm(o[:r.n], r.q, r.scales, p)
	}
}
