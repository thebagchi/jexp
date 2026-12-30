package parquet

// The snappy block format (github.com/google/snappy, format_description.txt), the SNAPPY
// codec of Parquet: a varint with the length of the result, then elements. The low 2 bits
// of the tag byte of an element give its kind:
//
//   - 00 a literal: the length - 1 in the high 6 bits, or for 60..63 in the next 1..4 bytes
//     (little-endian), then the bytes;
//   - 01 a copy of 4..11 bytes ((tag >> 2) & 7 + 4) with an 11-bit offset (the high 3 bits
//     of the tag, then one byte);
//   - 10 a copy of 1..64 bytes (tag >> 2 + 1) with a 2-byte offset;
//   - 11 a copy of 1..64 bytes with a 4-byte offset.
//
// A copy reads the result from offset bytes back; when the offset is smaller than the
// length, the copy repeats the bytes that it writes.

import (
	"encoding/binary"
	"fmt"
)

// The kinds of a snappy element (the low 2 bits of the tag); LiteralShort is the largest
// length - 1 in the tag of a literal; Copy1Min is the shortest copy of kind TagCopy1;
// FastLen is the longest literal or copy of the 8-byte fast paths.
//
// Revisions:
//   - 2026-12-30 14:50: initial creation
const (
	TagLiteral   = 0
	TagCopy1     = 1
	TagCopy2     = 2
	TagCopy4     = 3
	LiteralShort = 59
	Copy1Min     = 4
	FastLen      = 16
)

// The fields of a tag: TagShift is the shift of the high 6 bits; a TagCopy1 has its length
// in the bits of Copy1LenMask (after TagShift) and the high bits of its offset in those of
// Copy1OffMask, Copy1OffShift up; WordBytes is the bytes of one load of the fast paths.
//
// Revisions:
//   - 2026-12-30 14:50: initial creation
const (
	TagShift      = 2
	Copy1LenMask  = 0x07
	Copy1OffMask  = 0xe0
	Copy1OffShift = 3
	WordBytes     = 8
)

// SnappyLen gives the length of the result of a snappy block, and the bytes of its varint.
//
// Revisions:
//   - 2026-12-30 14:50: initial creation
func SnappyLen(src []byte) (int, int, error) {
	n, k := binary.Uvarint(src)
	if k <= 0 || n > uint64(MaxPage) {
		return 0, 0, fmt.Errorf("%w: snappy length", ErrFormat)
	}

	return int(n), k, nil
}

// Snappy decodes the snappy block src into dst, which has the length of the result
// (SnappyLen gives it). It gives ErrFormat for a block that is not correct.
//
// Benchmark: BenchmarkSnappy.
//
// Revisions:
//   - 2026-12-30 14:50: initial creation
func Snappy(dst, src []byte) error {
	n, s, err := SnappyLen(src)
	if err != nil {
		return err
	}

	if n != len(dst) {
		return fmt.Errorf("%w: snappy length %d, want %d", ErrFormat, n, len(dst))
	}

	d := 0

	for s < len(src) && err == nil {
		if src[s]&0x03 == TagLiteral {
			s, d, err = Literal(dst, src, s, d)

			continue
		}

		var length, offset int

		if length, offset, s, err = CopyOp(src, s); err == nil {
			d, err = CopyBack(dst, d, offset, length)
		}
	}

	if err == nil && d != len(dst) {
		err = fmt.Errorf("%w: snappy gives %d bytes, want %d", ErrFormat, d, len(dst))
	}

	return err
}

// Literal copies the literal at src[s] to dst[d:]; it gives the positions after it. A
// literal of at most FastLen bytes with room after it in src and dst is two 8-byte loads
// and stores.
//
// Benchmark: BenchmarkSnappy.
//
// Revisions:
//   - 2026-12-30 14:50: initial creation
func Literal(dst, src []byte, s, d int) (int, int, error) {
	if short := int(src[s] >> TagShift); short < FastLen && s+1+FastLen <= len(src) &&
		d+FastLen <= len(dst) {
		var (
			lo = binary.LittleEndian.Uint64(src[s+1:])
			hi = binary.LittleEndian.Uint64(src[s+1+WordBytes:])
		)

		binary.LittleEndian.PutUint64(dst[d:], lo)
		binary.LittleEndian.PutUint64(dst[d+WordBytes:], hi)

		return s + 1 + short + 1, d + short + 1, nil
	}

	length, s, err := LiteralLen(src, s)
	if err != nil {
		return 0, 0, err
	}

	if length > len(src)-s || length > len(dst)-d {
		return 0, 0, fmt.Errorf("%w: snappy literal of %d bytes", ErrFormat, length)
	}

	copy(dst[d:], src[s:s+length])

	return s + length, d + length, nil
}

// CopyOp reads the copy element at src[s]: its length, its offset and the position after
// it.
//
// Revisions:
//   - 2026-12-30 14:50: initial creation
func CopyOp(src []byte, s int) (int, int, int, error) {
	var (
		tag  = src[s]
		size = [4]int{0, 2, 3, 5}[tag&0x03]
	)

	if s+size > len(src) {
		return 0, 0, 0, fmt.Errorf("%w: snappy copy", ErrFormat)
	}

	var (
		length = int(tag>>TagShift) + 1
		next   = s + size
	)

	switch tag & 0x03 {
	case TagCopy1:
		length = int(tag>>TagShift&Copy1LenMask) + Copy1Min

		return length, int(tag&Copy1OffMask)<<Copy1OffShift | int(src[s+1]), next, nil
	case TagCopy2:
		return length, int(binary.LittleEndian.Uint16(src[s+1:])), next, nil
	}

	return length, int(binary.LittleEndian.Uint32(src[s+1:])), next, nil
}

// LiteralLen reads the length of the literal at src[s]; it gives the length and the
// position of the first byte of the literal.
//
// Revisions:
//   - 2026-12-30 14:50: initial creation
func LiteralLen(src []byte, s int) (int, int, error) {
	short := int(src[s] >> TagShift)
	if short <= LiteralShort {
		return short + 1, s + 1, nil
	}

	extra := short - LiteralShort // 1..4 bytes of length
	if s+1+extra > len(src) {
		return 0, 0, fmt.Errorf("%w: snappy literal length", ErrFormat)
	}

	var word [4]byte

	copy(word[:], src[s+1:s+1+extra]) // little-endian, the high bytes stay zero

	return int(binary.LittleEndian.Uint32(word[:])) + 1, s + 1 + extra, nil
}

// CopyBack copies length bytes from offset bytes back to dst[d:]; it gives the end of the
// copy. When offset < length, the copy repeats its own bytes: the bytes from start =
// d - offset have the period offset, so each copy of dst[start:d] doubles the part that is
// done. A copy of at most FastLen bytes from at least 8 bytes back, with room after it in
// dst, is two 8-byte loads and stores: the second load reads only bytes that are correct
// (the first store wrote them, or they were there).
//
// Benchmark: BenchmarkSnappy.
//
// Revisions:
//   - 2026-12-30 14:50: initial creation
func CopyBack(dst []byte, d, offset, length int) (int, error) {
	if offset <= 0 || offset > d || length > len(dst)-d {
		return 0, fmt.Errorf("%w: snappy copy of %d bytes from %d back at byte %d",
			ErrFormat, length, offset, d)
	}

	if offset >= WordBytes && length <= FastLen && d+FastLen <= len(dst) {
		lo := binary.LittleEndian.Uint64(dst[d-offset:])
		binary.LittleEndian.PutUint64(dst[d:], lo)

		hi := binary.LittleEndian.Uint64(dst[d-offset+WordBytes:])
		binary.LittleEndian.PutUint64(dst[d+WordBytes:], hi)

		return d + length, nil
	}

	var (
		start = d - offset
		end   = d + length
	)

	for d < end {
		d += copy(dst[d:end], dst[start:d])
	}

	return end, nil
}
