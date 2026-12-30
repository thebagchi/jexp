// Package internal is the code of package weights.
package internal

// The tensor values of the source files: little-endian float32, float16, bfloat16 or
// float64. DecodeFloats makes float32 values of them, as .float() of PyTorch does. Transpose
// changes a Conv1D matrix of Hugging Face (in, out) into the Linear layout of nanoGPT (out,
// in).

import (
	"encoding/binary"
	"errors"
	"fmt"
	"math"

	"github.com/thebagchi/jexp/nn/nanogpt_go/simd/algo"
)

// The data types of a tensor, with the names of safetensors.
//
// Revisions:
//   - 2026-12-30 14:46: initial creation
const (
	DTypeF32  DType = "F32"
	DTypeF16  DType = "F16"
	DTypeBF16 DType = "BF16"
	DTypeF64  DType = "F64"
)

// The sizes of the values of the data types in bytes.
//
// Revisions:
//   - 2026-12-30 14:46: initial creation
const (
	BytesF32  = 4
	BytesF16  = 2
	BytesBF16 = 2
	BytesF64  = 8
)

// ErrFormat is the error for a source file whose content is not correct or not supported.
//
// Revisions:
//   - 2026-12-30 14:46: initial creation
var (
	ErrFormat = errors.New("bad weights file")
)

// DType is the data type of a tensor in a source file.
//
// Revisions:
//   - 2026-12-30 14:46: initial creation
type DType string

// Size gives the bytes of one value of the type, and false for a type that DecodeFloats
// does not read.
//
// Revisions:
//   - 2026-12-30 14:46: initial creation
func (d DType) Size() (int, bool) {
	switch d {
	case DTypeF32:
		return BytesF32, true
	case DTypeF16:
		return BytesF16, true
	case DTypeBF16:
		return BytesBF16, true
	case DTypeF64:
		return BytesF64, true
	}

	return 0, false
}

// DecodeFloats writes the values of raw (little-endian, type d) into dst as float32 values:
// len(raw) must be len(dst) times the size of d. float32, float16 and bfloat16 go through
// the kernels of simd/algo (DecodeFloat32, DecodeHalf, DecodeBF16): float32 keeps all bits,
// and a signaling NaN of float16 becomes quiet, as in .float() of PyTorch.
//
// Benchmark: BenchmarkDecodeFloats.
//
// Revisions:
//   - 2026-12-30 14:46: initial creation
//   - 2026-12-30 18:31: float16 and bfloat16 with the SIMD kernels
//   - 2026-12-30 18:52: float32 with the SIMD kernel
func DecodeFloats(dst []float32, raw []byte, d DType) error {
	size, ok := d.Size()
	if !ok {
		return fmt.Errorf("%w: data type %s is not a float type", ErrFormat, d)
	}

	if len(raw) != len(dst)*size {
		return fmt.Errorf(
			"%w: %d bytes for %d values of %s",
			ErrFormat,
			len(raw),
			len(dst),
			d,
		)
	}

	switch d {
	case DTypeF32:
		algo.AllKernels()[0].DecodeFloat32(dst, raw)
	case DTypeF16:
		algo.AllKernels()[0].DecodeHalf(dst, raw)
	case DTypeBF16:
		algo.AllKernels()[0].DecodeBF16(dst, raw)
	case DTypeF64:
		for i := range dst {
			dst[i] = float32(
				math.Float64frombits(binary.LittleEndian.Uint64(raw[i*BytesF64:])),
			)
		}
	}

	return nil
}

// Transpose writes the matrix src (rows x cols, row-major) into dst as its transpose (cols
// x rows); both have rows*cols values. The Transpose kernel of simd/algo does it in tiles
// that stay in the cache, with blocks of 4 x 4 values in SIMD registers.
//
// Benchmark: BenchmarkTranspose.
//
// Revisions:
//   - 2026-12-30 14:46: initial creation
//   - 2026-12-30 18:52: the Transpose kernel of simd/algo
func Transpose(dst, src []float32, rows, cols int) {
	algo.AllKernels()[0].Transpose(dst, src, rows, cols)
}
