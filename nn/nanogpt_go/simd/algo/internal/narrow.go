package internal

import (
	"encoding/binary"
)

// The narrow kernel of the token files: int32 token ids as little-endian uint16 values
// (the 2-byte ids of train.bin and val.bin), with a check of the range 0..65535.

// NarrowBlock is the number of values of one loop step of the assembly kernels;
// NarrowLanes the number of 16-bit lanes of a uint64 in the go kernel; Low16 the mask of
// the low 16 bits; U16Bytes the bytes of a uint16; U16Shift the bits of the high half of
// an int32 value (zero for 0..65535), and the shift of each 16-bit lane of a uint64.
//
// Revisions:
//   - 2026-12-30 18:32: initial creation
const (
	NarrowBlock = 32
	NarrowLanes = 4
	Low16       = 0xffff
	U16Bytes    = 2
	U16Shift    = 16
	Lane1Shift  = 16
	Lane2Shift  = 32
	Lane3Shift  = 48
)

// NarrowU16 writes each value of src into dst as a little-endian uint16 (2 bytes), and
// tells if all values are 0..65535. dst must have at least 2*len(src) bytes, else it
// panics. When a value is out of the range, the result is false and the bytes in dst are
// not defined.
//
// Example:
//
//	raw := make([]byte, 2*len(ids))
//	if !k.NarrowU16(raw, ids) {
//		return ErrRange
//	}
//
// Revisions:
//   - 2026-12-30 18:32: initial creation
func (k *Kernels) NarrowU16(dst []byte, src []int32) bool {
	return k.narrowU16(dst, src)
}

// CheckNarrow panics if dst has fewer than 2*len(src) bytes; the assembly code writes them
// without bounds checks.
//
// Revisions:
//   - 2026-12-30 18:32: initial creation
func CheckNarrow(dst []byte, src []int32) {
	_ = dst[:U16Bytes*len(src)]
}

// NarrowU16Go is narrowU16 in pure Go (SWAR): 4 values in the 16-bit lanes of a uint64,
// one store of 8 bytes, and the OR of the values for the check of the range (no branch
// for each value).
//
// Benchmark: BenchmarkNarrowU16 (go).
//
// Revisions:
//   - 2026-12-30 18:32: initial creation
func NarrowU16Go(dst []byte, src []int32) bool {
	CheckNarrow(dst, src)

	var (
		or uint32
		n4 = len(src) &^ (NarrowLanes - 1)
	)

	for i := 0; i < n4; i += NarrowLanes {
		var (
			v = src[i : i+NarrowLanes : i+NarrowLanes]
			a = uint32(v[0]) //nolint:gosec // the bits; the OR checks the range
			b = uint32(v[1]) //nolint:gosec // the bits
			c = uint32(v[2]) //nolint:gosec // the bits
			d = uint32(v[3]) //nolint:gosec // the bits
			w = uint64(a&Low16) | uint64(b&Low16)<<Lane1Shift |
				uint64(c&Low16)<<Lane2Shift | uint64(d)<<Lane3Shift
		)

		binary.LittleEndian.PutUint64(dst[U16Bytes*i:], w)

		or |= a | b | c | d
	}

	for i := n4; i < len(src); i++ {
		v := uint32(src[i]) //nolint:gosec // the bits
		or |= v

		binary.LittleEndian.PutUint16(dst[U16Bytes*i:], uint16(v)) //nolint:gosec // bits
	}

	return or>>U16Shift == 0
}
