// Package algo has the optimized algorithms of package simd: kernels written with the
// macros of simd/arch, with a pure-Go set for every platform. A kernel set has the inner
// loops of a matmul (dot4, axpy4, ger4, tile), the GELU and the AdamW step of nanoGPT, and
// the text loops of package tokenizer.
package algo

import "github.com/thebagchi/jexp/nn/nanogpt_go/simd/algo/internal"

// TileRows is the number of rows that the dot4, axpy4 and ger4 kernels use.
const (
	TileRows = internal.TileRows
)

// TextBlock is the number of bytes of text of one ByteMasks value.
const (
	TextBlock = internal.TextBlock
)

// The masks of ByteMasks: ASCII letters, digits and white space, the space character, and
// the bytes that are not ASCII.
const (
	MaskLetter = internal.MaskLetter
	MaskNumber = internal.MaskNumber
	MaskSpace  = internal.MaskSpace
	MaskBlank  = internal.MaskBlank
	MaskHigh   = internal.MaskHigh
)

// The names of the kernel sets: KernelsGo is the pure-Go set.
const (
	KernelsGo = internal.KernelsGo
)

// ErrKernels is the error for a kernel set name that this CPU or build does not have.
var (
	ErrKernels = internal.ErrKernels
)

// Kernels is a set of kernels.
type Kernels = internal.Kernels

// TileArgs are the arguments of the tile kernel of a set.
type TileArgs = internal.TileArgs

// NormArgs are the arguments of the layernorm kernels of a set.
type NormArgs = internal.NormArgs

// AdamArgs are the arguments of the AdamW kernel of a set.
type AdamArgs = internal.AdamArgs

// ByteMasks are the classes of TextBlock bytes of a text, one bit for each byte.
type ByteMasks = internal.ByteMasks

// KernelNames gives the names of the kernel sets of this CPU and build, best first.
//
// Example:
//
//	fmt.Println(algo.KernelNames()) // [avx2 sse go] on an amd64 CPU with AVX2
func KernelNames() []string {
	return internal.KernelNames()
}

// AllKernels gives the kernel sets of this CPU and build, best first; the last is go.
//
// Example:
//
//	ranks := []int32{7, 3, 9, 3}
//	for _, k := range algo.AllKernels() {
//		fmt.Println(k.Name(), k.MinIndex(ranks)) // 1 for each set
//	}
func AllKernels() []*Kernels {
	return internal.AllKernels()
}

// FindKernels gives the kernel set with this name; "" gives the best set.
//
// Example:
//
//	k, err := algo.FindKernels("") // the best set
//	if err != nil {
//		return err
//	}
//
//	x := []float32{-1, 0, 1}
//	k.GeluForward(x, x)
func FindKernels(name string) (*Kernels, error) {
	return internal.FindKernels(name)
}

// GoKernels gives the pure-Go kernel set.
//
// Example:
//
//	x := []float32{-1, 0, 1}
//	algo.GoKernels().GeluForward(x, x)
func GoKernels() *Kernels {
	return internal.GoKernels()
}

// Expf gives e^x as float32, with a relative error below 2 ulp.
//
// Example:
//
//	fmt.Println(algo.Expf(1)) // 2.7182817
func Expf(x float32) float32 {
	return internal.Expf(x)
}

// NormCDF gives the normal distribution function Phi(x) as float32.
//
// Example:
//
//	fmt.Println(algo.NormCDF(0)) // 0.5
func NormCDF(x float32) float32 {
	return internal.NormCDF(x)
}
