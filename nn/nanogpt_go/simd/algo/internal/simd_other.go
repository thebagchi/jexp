//go:build (!amd64 && !arm64) || purego

package internal

// SimdKernels gives no assembly kernels: other platforms and the purego build tag use
// only the pure-Go kernels.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func SimdKernels() []*Kernels {
	return nil
}

// SimdAxpyVariants gives no variants: no assembly kernels.
//
// Revisions:
//   - 2027-01-01 22:22: initial creation
func SimdAxpyVariants() []AxpyVariant {
	return nil
}

// SimdQDotVariants gives no variants: no assembly kernels.
//
// Revisions:
//   - 2027-01-02 12:22: initial creation
func SimdQDotVariants() []QDotVariant {
	return nil
}

// SimdDecodeVariants gives no variants: no assembly kernels.
//
// Revisions:
//   - 2027-01-02 12:22: initial creation
func SimdDecodeVariants() []DecodeVariant {
	return nil
}
