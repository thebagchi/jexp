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
// Copy1OffMask, Copy1OffShift up; WordBytes is the bytes of one load of the fast paths;
// Copy1Size, Copy2Size and CopyMax are the bytes of the copy elements (tag and offset);
// KindMask has the bits of the kind in a tag; ByteBits is the bits of a byte of an
// offset.
//
// Revisions:
//   - 2026-12-30 14:50: initial creation
//   - 2026-12-30 18:31: the sizes of the copy elements
const (
	TagShift      = 2
	Copy1LenMask  = 0x07
	Copy1OffMask  = 0xe0
	Copy1OffShift = 3
	WordBytes     = 8
	Copy1Size     = 2
	Copy2Size     = 3
	CopyMax       = 5
	KindMask      = 0x03
	ByteBits      = 8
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
//   - 2026-12-30 18:31: Elements, then Tail for the last bytes of src
func Snappy(dst, src []byte) error {
	n, s, err := SnappyLen(src)
	if err != nil {
		return err
	}

	if n != len(dst) {
		return fmt.Errorf("%w: snappy length %d, want %d", ErrFormat, n, len(dst))
	}

	s, d, err := Elements(dst, src, s)
	if err == nil {
		d, err = Tail(dst, src, s, d)
	}

	if err == nil && d != len(dst) {
		err = fmt.Errorf("%w: snappy gives %d bytes, want %d", ErrFormat, d, len(dst))
	}

	return err
}

// Elements decodes the elements of src from s while src has more than FastLen bytes
// after the tag; it gives the positions after them. A tag and its bytes come from one
// slice of src (one bounds check). A literal of at most FastLen bytes and a copy of at most
// FastLen bytes from at least 8 bytes back, with room in dst, are two 8-byte loads and
// stores (Move16); they write up to FastLen bytes after the element, which the next
// elements write over. The other elements are LongLiteral and CopyBack.
//
// Benchmark: BenchmarkSnappy.
//
// Revisions:
//   - 2026-12-30 18:31: initial creation (from Snappy, Literal and CopyOp)
func Elements(dst, src []byte, s int) (int, int, error) {
	var (
		d   = 0
		err error
	)

	for err == nil && len(src)-s > FastLen {
		t := src[s : s+FastLen+1]

		if t[0]&0x03 == TagLiteral {
			n := int(t[0]>>TagShift) + 1
			if !Fits(n, len(dst)-d) {
				s, d, err = LongLiteral(dst, src, s, d)

				continue
			}

			Move16(dst[d:d+FastLen], t[1:])
			s, d = s+1+n, d+n

			continue
		}

		// The copy, without a branch on its kind: the kind gives the bytes of the offset
		// (1, 2 or 4); one is 1 only for TagCopy1 (its length and the high bits of its
		// offset are in the tag).
		var (
			kind   = int(t[0] & KindMask)
			extra  = kind + kind>>1&kind
			one    = 1 >> (kind - 1)
			word   = uint64(binary.LittleEndian.Uint32(t[1:CopyMax]))
			mask   = uint64(1)<<(ByteBits*extra) - 1
			low    = int(word & mask) //nolint:gosec // 32 bits at most
			offset = low | one*int(t[0]&Copy1OffMask)<<Copy1OffShift
			length = one*(int(t[0]>>TagShift&Copy1LenMask)+Copy1Min) +
				(1-one)*(int(t[0]>>TagShift)+1)
		)

		s += 1 + extra

		if offset < WordBytes || offset > d || !Fits(length, len(dst)-d) {
			d, err = CopyBack(dst, d, offset, length)

			continue
		}

		Move16(dst[d:d+FastLen], dst[d-offset:d-offset+FastLen])
		d += length
	}

	return s, d, err
}

// Fits tells if an element of n bytes takes a fast path: n is at most FastLen, and dst has
// room bytes (at least FastLen) after the element's start.
//
// Revisions:
//   - 2026-12-30 18:31: initial creation
func Fits(n, room int) bool {
	return n <= FastLen && room >= FastLen
}

// Move16 copies the 16 bytes of from to to: first 8, then the next 8, thus a copy from at
// least 8 bytes back reads only bytes that are correct.
//
// Revisions:
//   - 2026-12-30 18:31: initial creation
func Move16(to, from []byte) {
	_, _ = to[FastLen-1], from[FastLen-1]

	binary.LittleEndian.PutUint64(to, binary.LittleEndian.Uint64(from))
	binary.LittleEndian.PutUint64(to[WordBytes:], binary.LittleEndian.Uint64(from[WordBytes:]))
}

// Tail decodes the last elements of src, from s (at most FastLen bytes after the tag of
// the first), one at a time with the checks of each length; it gives the end in dst.
//
// Benchmark: BenchmarkSnappy.
//
// Revisions:
//   - 2026-12-30 18:31: initial creation (from Snappy)
func Tail(dst, src []byte, s, d int) (int, error) {
	var err error

	for s < len(src) && err == nil {
		if src[s]&0x03 == TagLiteral {
			s, d, err = LongLiteral(dst, src, s, d)

			continue
		}

		var length, offset int

		if length, offset, s, err = CopyOp(src, s); err == nil {
			d, err = CopyBack(dst, d, offset, length)
		}
	}

	return d, err
}

// LongLiteral copies a literal of any length at src[s] to dst[d:] (copy); it gives the
// positions after it.
//
// Benchmark: BenchmarkSnappy.
//
// Revisions:
//   - 2026-12-30 18:31: initial creation (from Literal)
func LongLiteral(dst, src []byte, s, d int) (int, int, error) {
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
		size = [4]int{0, Copy1Size, Copy2Size, CopyMax}[tag&0x03]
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
// copy. A copy of at most FastLen bytes from at least 8 bytes back, with room after it in
// dst, is two 8-byte loads and stores: the second load reads only bytes that are correct
// (the first store wrote them, or they were there). Other copies are LongCopy.
//
// Benchmark: BenchmarkSnappy.
//
// Revisions:
//   - 2026-12-30 14:50: initial creation
//   - 2026-12-30 18:31: one bounds check for each side of the fast path; LongCopy
func CopyBack(dst []byte, d, offset, length int) (int, error) {
	if offset <= 0 || offset > d || length > len(dst)-d {
		return 0, fmt.Errorf("%w: snappy copy of %d bytes from %d back at byte %d",
			ErrFormat, length, offset, d)
	}

	if offset < WordBytes || length > FastLen || len(dst)-d < FastLen {
		return LongCopy(dst, d, offset, length), nil
	}

	var (
		from = dst[d-offset : d-offset+FastLen]
		to   = dst[d : d+FastLen]
	)

	binary.LittleEndian.PutUint64(to[:WordBytes], binary.LittleEndian.Uint64(from[:WordBytes]))
	binary.LittleEndian.PutUint64(to[WordBytes:], binary.LittleEndian.Uint64(from[WordBytes:]))

	return d + length, nil
}

// LongCopy copies length bytes from offset bytes back to dst[d:] (the bounds are checked);
// it gives the end of the copy. The bytes from start = d - offset have the period offset.
// With room for 8 bytes after the copy, it copies 8 bytes a step; an offset below 8 first
// becomes the smallest multiple of offset of at least 8 (Widen), which gives the same
// bytes. Else each copy of dst[start:d] doubles the part that is done.
//
// Benchmark: BenchmarkSnappy.
//
// Revisions:
//   - 2026-12-30 18:31: initial creation (from CopyBack)
func LongCopy(dst []byte, d, offset, length int) int {
	end := d + length

	if len(dst)-end >= WordBytes && length >= WordBytes {
		if offset < WordBytes {
			d, offset = Widen(dst, d, offset)
		}

		for ; d < end; d += WordBytes {
			binary.LittleEndian.PutUint64(dst[d:d+WordBytes],
				binary.LittleEndian.Uint64(dst[d-offset:d-offset+WordBytes]))
		}

		return end
	}

	for start := d - offset; d < end; {
		d += copy(dst[d:end], dst[start:d])
	}

	return end
}

// Widen writes the first 8 bytes of a copy from offset (1..7) bytes back at dst[d:], one
// byte at a time; it gives the position after them and the smallest multiple of offset of
// at least 8. dst has 8 bytes at d.
//
// No benchmark: at most 8 steps; BenchmarkSnappy measures it in LongCopy.
//
// Revisions:
//   - 2026-12-30 18:31: initial creation
func Widen(dst []byte, d, offset int) (int, int) {
	var (
		out  = dst[d-offset : d+WordBytes]
		wide = offset
	)

	for i := offset; i < len(out); i++ {
		out[i] = out[i-offset]
	}

	for wide < WordBytes {
		wide += offset
	}

	return d + WordBytes, wide
}
