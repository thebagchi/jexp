package parquet

// The RLE / bit-packed hybrid encoding of Parquet (Encodings.md), for the definition levels
// and the dictionary indices. The data is a list of runs; each run starts with a varint
// header:
//
//   - an even header is an RLE run: header >> 1 values, all equal to the next
//     ceil(width / 8) bytes (little-endian);
//   - an odd header is a bit-packed run: header >> 1 groups of 8 values, width bits each,
//     the first value in the lowest bits of the first byte.

import (
	"encoding/binary"
	"fmt"
)

// MaxWidth is the largest bit width of the hybrid encoding that the reader accepts;
// GroupValues is the number of values of one bit-packed group.
//
// Revisions:
//   - 2026-12-30 14:50: initial creation
const (
	MaxWidth    = 32
	GroupValues = 8
)

// BitsPerByte is the bits of a byte; ByteShift gives the byte of a bit (bit >> ByteShift)
// and BitInByte its place in the byte (bit & BitInByte).
//
// Revisions:
//   - 2026-12-30 14:50: initial creation
const (
	BitsPerByte = 8
	ByteShift   = 3
	BitInByte   = 7
)

// Hybrid decodes len(dst) values of the given bit width from src into dst; it gives the
// number of bytes that it read. A bit-packed run can have more values than dst needs (the
// last group is full); the extra values are dropped.
//
// Benchmark: BenchmarkHybrid.
//
// Revisions:
//   - 2026-12-30 14:50: initial creation
func Hybrid(dst []uint32, src []byte, width int) (int, error) {
	if width < 0 || width > MaxWidth {
		return 0, fmt.Errorf("%w: bit width %d", ErrFormat, width)
	}

	var (
		pos  = 0
		done = 0
	)

	for done < len(dst) {
		head, k := binary.Uvarint(src[pos:])
		if k <= 0 || head>>1 == 0 || head>>1 > uint64(len(src)+len(dst))*GroupValues {
			return 0, fmt.Errorf("%w: run header at byte %d", ErrFormat, pos)
		}

		pos += k

		var (
			n   int
			err error
		)

		if head&1 == 0 {
			n, err = RLERun(dst[done:], src[pos:], width, int(head>>1))
			pos += (width + BitInByte) / BitsPerByte
		} else {
			bytes := int(head>>1) * width // groups * width bits * 8 values / 8
			n, err = BitPacked(dst[done:], src[pos:], width, int(head>>1)*GroupValues)
			pos += bytes
		}

		if err != nil {
			return 0, err
		}

		done += n
	}

	return pos, nil
}

// RLERun writes min(count, len(dst)) copies of the value in the first ceil(width / 8)
// bytes of src to dst; it gives the number of values that it wrote.
//
// Benchmark: BenchmarkHybrid.
//
// Revisions:
//   - 2026-12-30 14:50: initial creation
func RLERun(dst []uint32, src []byte, width, count int) (int, error) {
	size := (width + BitInByte) / BitsPerByte
	if size > len(src) {
		return 0, fmt.Errorf("%w: RLE run value", ErrFormat)
	}

	v := uint32(0)
	for i := size - 1; i >= 0; i-- {
		v = v<<BitsPerByte | uint32(src[i])
	}

	n := min(count, len(dst))
	for i := range n {
		dst[i] = v
	}

	return n, nil
}

// BitPacked writes min(count, len(dst)) values of width bits from src to dst, the first
// value in the lowest bits; it gives the number of values that it wrote. src has the bytes
// of count values.
//
// Benchmark: BenchmarkHybrid.
//
// Revisions:
//   - 2026-12-30 14:50: initial creation
func BitPacked(dst []uint32, src []byte, width, count int) (int, error) {
	if count*width > len(src)*GroupValues {
		return 0, fmt.Errorf("%w: bit-packed run of %d values of %d bits in %d bytes",
			ErrFormat, count, width, len(src))
	}

	var (
		n    = min(count, len(dst))
		mask = uint64(1)<<width - 1
		bit  = 0
	)

	for i := range n {
		//nolint:gosec // mask keeps at most MaxWidth bits
		dst[i] = uint32(Window(src, bit>>ByteShift) >> (bit & BitInByte) & mask)
		bit += width
	}

	return n, nil
}

// Window gives the 8 bytes of src from at, little-endian; past the end of src the bytes are
// 0. A value of at most MaxWidth bits that starts in byte at fits in it.
//
// Benchmark: BenchmarkHybrid.
//
// Revisions:
//   - 2026-12-30 14:50: initial creation
func Window(src []byte, at int) uint64 {
	if at+WordBytes <= len(src) {
		return binary.LittleEndian.Uint64(src[at:])
	}

	buf := uint64(0)
	for j := len(src) - at - 1; j >= 0; j-- {
		buf = buf<<BitsPerByte | uint64(src[at+j])
	}

	return buf
}
