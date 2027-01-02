//go:build amd64 && !purego

package internal

// The quantized dot4 kernels of the avx2 set (quant_avx2_amd64.s). Dot4QArgs checks the
// bounds, and len(a.x) is a multiple of the block (32 or 128 values), thus the assembly
// has no tail.

// Dot4Q8AVX2Asm is the assembly part of Dot4Q8AVX2.
//
// Revisions:
//   - 2026-12-19 10:31: initial creation
//
//go:noescape
func Dot4Q8AVX2Asm(a *QDotArgs)

// Dot4Q4AVX2Asm is the assembly part of Dot4Q4AVX2.
//
// Revisions:
//   - 2026-12-19 10:31: initial creation
//
//go:noescape
func Dot4Q4AVX2Asm(a *QDotArgs)

// Dot4Q1AVX2Asm is the assembly part of Dot4Q1AVX2.
//
// Revisions:
//   - 2026-12-19 10:31: initial creation
//
//go:noescape
func Dot4Q1AVX2Asm(a *QDotArgs)

// Dot4Q8AVX2 is the Q8 dot4 kernel of the avx2 set.
//
// Revisions:
//   - 2026-12-19 10:31: initial creation
func Dot4Q8AVX2(a *QDotArgs) {
	if len(a.x) > 0 {
		Dot4Q8AVX2Asm(a)
	}
}

// Dot4Q4AVX2 is the Q4 dot4 kernel of the avx2 set.
//
// Revisions:
//   - 2026-12-19 10:31: initial creation
func Dot4Q4AVX2(a *QDotArgs) {
	if len(a.x) > 0 {
		Dot4Q4AVX2Asm(a)
	}
}

// Dot4Q1AVX2 is the Q1 dot4 kernel of the avx2 set.
//
// Revisions:
//   - 2026-12-19 10:31: initial creation
func Dot4Q1AVX2(a *QDotArgs) {
	if len(a.x) > 0 {
		Dot4Q1AVX2Asm(a)
	}
}

// SimdQDotVariants gives no variants on amd64: VPMOVSXBD (PMOVSXBD) widens 4 or 8 int8
// values to int32 in one instruction, thus TBL has nothing to save.
//
// No benchmark: a list.
//
// Revisions:
//   - 2027-01-02 12:22: initial creation
func SimdQDotVariants() []QDotVariant {
	return nil
}

// SimdDecodeVariants gives no variants on amd64 (as SimdQDotVariants).
//
// No benchmark: a list.
//
// Revisions:
//   - 2027-01-02 12:22: initial creation
func SimdDecodeVariants() []DecodeVariant {
	return nil
}
