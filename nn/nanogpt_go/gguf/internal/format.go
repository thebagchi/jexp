// Package internal is the code of package gguf.
package internal

// The GGUF file of ggml and llama.cpp, version 3 (version 2 can also be read), little-endian:
//
//	uint32 magic "GGUF", uint32 version, uint64 tensor count, uint64 key count
//	for each key: string key, uint32 value type, value
//	for each tensor: string name, uint32 dimensions, uint64 size of each dimension
//	                 (the first dimension changes fastest), uint32 type, uint64 offset
//	zero bytes up to a multiple of the alignment, then the data of the tensors
//
// A string is a uint64 length and the bytes. An array is a uint32 value type, a uint64 count
// and the values. The offset of a tensor counts from the start of the data, and it is a
// multiple of the alignment (key general.alignment, default 32).

import (
	"errors"
	"fmt"
	"math"
	"strings"
)

// Magic is the first 4 bytes of a GGUF file, "GGUF", as a little-endian uint32.
//
// Revisions:
//   - 2026-12-19 00:19: initial creation
const (
	Magic = 0x46554747
)

// Version is the version that Write writes; MinVersion is the oldest version that Open reads.
//
// Revisions:
//   - 2026-12-19 00:19: initial creation
const (
	Version    = 3
	MinVersion = 2
)

// DefaultAlignment is the alignment of the tensor data if the file has no general.alignment.
//
// Revisions:
//   - 2026-12-19 00:19: initial creation
const (
	DefaultAlignment = 32
)

// The value types of the keys.
//
// Revisions:
//   - 2026-12-19 00:19: initial creation
const (
	ValueUint8 ValueType = iota
	ValueInt8
	ValueUint16
	ValueInt16
	ValueUint32
	ValueInt32
	ValueFloat32
	ValueBool
	ValueString
	ValueArray
	ValueUint64
	ValueInt64
	ValueFloat64
)

// The tensor types (ggml_type) that this package reads. Write also writes TypeF32, TypeF16,
// TypeQ8_0, TypeQ4_0 and TypeQ1_0.
//
// Revisions:
//   - 2026-12-19 00:19: initial creation
//   - 2026-12-19 10:31: quantized matrices, Q1_0, SWAR decoders, var blocks
const (
	TypeF32  Type = 0
	TypeF16  Type = 1
	TypeQ4_0 Type = 2
	TypeQ4_1 Type = 3
	TypeQ5_0 Type = 6
	TypeQ5_1 Type = 7
	TypeQ8_0 Type = 8
	TypeQ2_K Type = 10
	TypeQ3_K Type = 11
	TypeQ4_K Type = 12
	TypeQ5_K Type = 13
	TypeQ6_K Type = 14
	TypeBF16 Type = 30
	TypeQ1_0 Type = 41
)

// BlockLen is the number of values in a block of the small block types; SuperLen is the
// number of values in a block of the K types (QK_K of ggml); Q1Len in a block of Q1_0.
//
// Revisions:
//   - 2026-12-19 00:19: initial creation
//   - 2026-12-19 10:31: quantized matrices, Q1_0, SWAR decoders, var blocks
const (
	BlockLen = 32
	SuperLen = 256
	Q1Len    = 128
)

// MaxDims is the largest number of dimensions of a tensor (GGML_MAX_DIMS).
//
// Revisions:
//   - 2026-12-19 00:19: initial creation
const (
	MaxDims = 4
)

// MaxArrayDepth is the largest depth of an array of arrays that Open reads, and FirstItems the
// largest first capacity of the list of its values: a damaged file cannot use up the stack or
// the memory.
//
// Revisions:
//   - 2027-01-02 12:56: initial creation
const (
	MaxArrayDepth = 8
	FirstItems    = 1 << 10
)

// The errors of Open, ReadTensor and Write.
//
// Revisions:
//   - 2026-12-19 00:19: initial creation
var (
	ErrFormat  = errors.New("not a GGUF file")
	ErrType    = errors.New("tensor type not supported")
	ErrValue   = errors.New("value type not supported")
	ErrMissing = errors.New("not in the GGUF file")
)

// ValueType is the type of the value of a key.
//
// Revisions:
//   - 2026-12-19 00:19: initial creation
type ValueType uint32

// Type is the type of the values of a tensor (ggml_type).
//
// Revisions:
//   - 2026-12-19 00:19: initial creation
type Type uint32

// TypeInfo is the name of a tensor type, the number of values in one block and the number
// of bytes of one block.
//
// Revisions:
//   - 2026-12-19 00:19: initial creation
type TypeInfo struct {
	name       string
	blockLen   int
	blockBytes int
}

// Bytes gives the number of bytes of n values; n is a multiple of the block length.
//
// Revisions:
//   - 2026-12-21 21:09: initial creation
func (i TypeInfo) Bytes(n int) int {
	return n / i.blockLen * i.blockBytes
}

// TypeInfos gives the information about each tensor type that this package reads.
//
// Revisions:
//   - 2026-12-19 00:19: initial creation
//   - 2026-12-19 10:31: quantized matrices, Q1_0, SWAR decoders, var blocks
func TypeInfos() map[Type]TypeInfo {
	return map[Type]TypeInfo{
		TypeF32:  {"F32", 1, 4},
		TypeF16:  {"F16", 1, 2},
		TypeBF16: {"BF16", 1, 2},
		TypeQ4_0: {"Q4_0", BlockLen, 18},
		TypeQ4_1: {"Q4_1", BlockLen, 20},
		TypeQ5_0: {"Q5_0", BlockLen, 22},
		TypeQ5_1: {"Q5_1", BlockLen, 24},
		TypeQ8_0: {"Q8_0", BlockLen, 34},
		TypeQ2_K: {"Q2_K", SuperLen, 84},
		TypeQ3_K: {"Q3_K", SuperLen, 110},
		TypeQ4_K: {"Q4_K", SuperLen, 144},
		TypeQ5_K: {"Q5_K", SuperLen, 176},
		TypeQ6_K: {"Q6_K", SuperLen, 210},
		TypeQ1_0: {"Q1_0", Q1Len, 18},
	}
}

// String gives the name of the type, as llama.cpp writes it, for example "Q8_0".
//
// Revisions:
//   - 2026-12-19 00:19: initial creation
func (t Type) String() string {
	if info, ok := TypeInfos()[t]; ok {
		return info.name
	}

	return fmt.Sprintf("type %d", uint32(t))
}

// ParseType gives the type with a name, for example "q8_0" or "F16".
//
// No benchmark: it reads a command option; the loop is over the 14 types.
//
// Revisions:
//   - 2026-12-19 00:19: initial creation
//   - 2026-12-19 21:41: a benchmark for each function, convention check
func ParseType(name string) (Type, error) {
	for t, info := range TypeInfos() {
		if strings.EqualFold(info.name, name) {
			return t, nil
		}
	}

	return 0, fmt.Errorf("%w: %q", ErrType, name)
}

// RowBytes gives the number of bytes of n values of type t. n must be a multiple of the
// block length of t.
//
// Revisions:
//   - 2026-12-19 00:19: initial creation
//   - 2026-12-21 21:09: read and write GGUF files with several cores
//   - 2027-01-02 12:56: ErrFormat for a size that does not fit in an int
func RowBytes(t Type, n int) (int, error) {
	info, ok := TypeInfos()[t]
	if !ok {
		return 0, fmt.Errorf("%w: %v", ErrType, t)
	}

	if n%info.blockLen != 0 {
		return 0, fmt.Errorf("%w: %d values of %v is not a multiple of %d", ErrFormat, n,
			t, info.blockLen)
	}

	if n/info.blockLen > math.MaxInt/info.blockBytes {
		return 0, fmt.Errorf("%w: %d values of %v are too large", ErrFormat, n, t)
	}

	return info.Bytes(n), nil
}

// Align gives the smallest multiple of align that is not less than n.
//
// Revisions:
//   - 2026-12-19 00:19: initial creation
func Align(n, align uint64) uint64 {
	return (n + align - 1) / align * align
}
