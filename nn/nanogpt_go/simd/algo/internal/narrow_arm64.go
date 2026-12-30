//go:build arm64 && !purego

package internal

// NarrowU16NEONAsm is the assembly part of NarrowU16NEON: len(src) is a multiple of
// NarrowBlock, dst has 2*len(src) bytes.
//
// Revisions:
//   - 2026-12-30 18:32: initial creation
//
//go:noescape
func NarrowU16NEONAsm(dst []byte, src []int32) bool

// NarrowU16NEON is narrowU16 with NEON, then Go for the last values.
//
// Benchmark: BenchmarkNarrowU16 (neon).
//
// Revisions:
//   - 2026-12-30 18:32: initial creation
func NarrowU16NEON(dst []byte, src []int32) bool {
	CheckNarrow(dst, src)

	var (
		n  = len(src) &^ (NarrowBlock - 1)
		ok = n == 0 || NarrowU16NEONAsm(dst[:U16Bytes*n], src[:n])
	)

	return NarrowU16Go(dst[U16Bytes*n:], src[n:]) && ok
}
