//go:build (!amd64 && !arm64) || purego

package internal

// SimdKernels gives no assembly kernels: other platforms and the purego build tag use
// only the pure-Go kernels.
func SimdKernels() []*Kernels {
	return nil
}
