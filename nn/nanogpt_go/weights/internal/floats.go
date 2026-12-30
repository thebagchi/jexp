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

// The parts of a float16 value: the bits of the exponent and the mantissa, the exponent
// bias of float16 and of float32, and the shift of a bfloat16 value into a float32.
//
// Revisions:
//   - 2026-12-30 14:46: initial creation
const (
	HalfSign     = 0x8000
	HalfExpMask  = 0x1f
	HalfExpShift = 10
	HalfManMask  = 0x3ff
	HalfBias     = 15
	SingleBias   = 127
	SingleExpPos = 23
	ManShift     = 13
	SignShift    = 16
	BF16Shift    = 16
	HalfManTop   = 0x400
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
// len(raw) must be len(dst) times the size of d.
//
// Benchmark: BenchmarkDecodeFloats.
//
// Revisions:
//   - 2026-12-30 14:46: initial creation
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
		DecodeF32(dst, raw)
	case DTypeF16:
		for i := range dst {
			dst[i] = HalfToFloat(binary.LittleEndian.Uint16(raw[i*BytesF16:]))
		}
	case DTypeBF16:
		for i := range dst {
			bits := uint32(binary.LittleEndian.Uint16(raw[i*BytesBF16:])) << BF16Shift
			dst[i] = math.Float32frombits(bits)
		}
	case DTypeF64:
		for i := range dst {
			dst[i] = float32(
				math.Float64frombits(binary.LittleEndian.Uint64(raw[i*BytesF64:])),
			)
		}
	}

	return nil
}

// DecodeF32 writes the little-endian float32 values of raw into dst; len(raw) is
// 4*len(dst).
//
// Benchmark: BenchmarkDecodeFloats.
//
// Revisions:
//   - 2026-12-30 14:46: initial creation
func DecodeF32(dst []float32, raw []byte) {
	raw = raw[:len(dst)*BytesF32]

	for i := range dst {
		dst[i] = math.Float32frombits(binary.LittleEndian.Uint32(raw[i*BytesF32:]))
	}
}

// HalfToFloat gives the float32 value of a float16 value: exact for all values, the
// subnormal numbers, the infinities and NaN too.
//
// Benchmark: BenchmarkDecodeFloats.
//
// Revisions:
//   - 2026-12-30 14:46: initial creation
func HalfToFloat(h uint16) float32 {
	var (
		sign = uint32(h&HalfSign) << SignShift
		exp  = uint32(h>>HalfExpShift) & HalfExpMask
		man  = uint32(h & HalfManMask)
	)

	switch {
	case exp == HalfExpMask: // infinity or NaN
		return math.Float32frombits(sign | math.MaxUint8<<SingleExpPos | man<<ManShift)
	case exp != 0:
		return math.Float32frombits(sign | (exp+SingleBias-HalfBias)<<SingleExpPos |
			man<<ManShift)
	case man == 0:
		return math.Float32frombits(sign)
	}

	// A subnormal value: shift the mantissa until its top bit is the hidden bit.
	exp = SingleBias - HalfBias + 1

	for man&HalfManTop == 0 {
		man <<= 1
		exp--
	}

	return math.Float32frombits(sign | exp<<SingleExpPos | (man&HalfManMask)<<ManShift)
}

// Transpose writes the matrix src (rows x cols, row-major) into dst as its transpose (cols
// x rows); both have rows*cols values. It goes in tiles of TileSide x TileSide, so that the
// reads and the writes stay in the cache.
//
// Benchmark: BenchmarkTranspose.
//
// Revisions:
//   - 2026-12-30 14:46: initial creation
func Transpose(dst, src []float32, rows, cols int) {
	for r0 := 0; r0 < rows; r0 += TileSide {
		r1 := min(r0+TileSide, rows)

		for c0 := 0; c0 < cols; c0 += TileSide {
			c1 := min(c0+TileSide, cols)

			for r := r0; r < r1; r++ {
				row := src[r*cols : r*cols+cols]

				for c := c0; c < c1; c++ {
					dst[c*rows+r] = row[c]
				}
			}
		}
	}
}

// TileSide is the side of a tile of Transpose: 32 x 32 float32 values are 4 KiB.
//
// Revisions:
//   - 2026-12-30 14:46: initial creation
const (
	TileSide = 32
)
