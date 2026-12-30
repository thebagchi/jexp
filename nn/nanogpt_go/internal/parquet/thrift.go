package parquet

// The Thrift compact protocol, which Parquet uses for its metadata: the footer
// (FileMetaData) and the header of each page. A struct is a list of fields; a field has an
// id, a type and a value, and a field of type Stop ends the struct. The decoder reads the
// fields that the reader needs and skips the others.

import (
	"encoding/binary"
	"fmt"
	"math"
)

// The types of the Thrift compact protocol (the low 4 bits of a field header).
//
// Revisions:
//   - 2026-12-30 14:50: initial creation
const (
	TypeStop   = 0
	TypeTrue   = 1
	TypeFalse  = 2
	TypeByte   = 3
	TypeI16    = 4
	TypeI32    = 5
	TypeI64    = 6
	TypeDouble = 7
	TypeBinary = 8
	TypeList   = 9
	TypeSet    = 10
	TypeMap    = 11
	TypeStruct = 12
)

// MaxDepth is the deepest nesting of structs, lists and maps that the decoder accepts;
// LongList is the size nibble of a list header that says that a varint size follows;
// DoubleBytes is the bytes of a double.
//
// Revisions:
//   - 2026-12-30 14:50: initial creation
const (
	MaxDepth    = 32
	LongList    = 15
	DoubleBytes = 8
)

// NibbleShift and NibbleMask give the high and the low 4 bits of a header byte.
//
// Revisions:
//   - 2026-12-30 14:50: initial creation
const (
	NibbleShift = 4
	NibbleMask  = 0x0f
)

// Decoder reads Thrift compact values from buf; pos is the next byte, depth the nesting of
// the value that it reads.
//
// Revisions:
//   - 2026-12-30 14:50: initial creation
type Decoder struct {
	buf   []byte
	pos   int
	depth int
}

// NewDecoder gives a decoder of buf.
//
// Revisions:
//   - 2026-12-30 14:50: initial creation
func NewDecoder(buf []byte) *Decoder {
	return &Decoder{
		buf:   buf,
		pos:   0,
		depth: 0,
	}
}

// Left gives the number of bytes that d has not read.
//
// Revisions:
//   - 2026-12-30 14:50: initial creation
func (d *Decoder) Left() uint64 {
	return uint64(len(d.buf) - d.pos) //nolint:gosec // pos is at most the length
}

// Pos gives the number of bytes that d has read.
//
// Revisions:
//   - 2026-12-30 14:50: initial creation
func (d *Decoder) Pos() int {
	return d.pos
}

// Short gives the ErrShort error for a value that goes past the end of the bytes.
//
// Revisions:
//   - 2026-12-30 14:50: initial creation
func (d *Decoder) Short(what string) error {
	return fmt.Errorf("%w: %s at byte %d of %d", ErrShort, what, d.pos, len(d.buf))
}

// Uvarint reads an unsigned varint.
//
// Benchmark: BenchmarkMetadata.
//
// Revisions:
//   - 2026-12-30 14:50: initial creation
func (d *Decoder) Uvarint() (uint64, error) {
	v, n := binary.Uvarint(d.buf[d.pos:])
	if n <= 0 {
		if n == 0 {
			return 0, d.Short("varint")
		}

		return 0, fmt.Errorf("%w: varint at byte %d", ErrFormat, d.pos)
	}

	d.pos += n

	return v, nil
}

// Int reads a zigzag varint: the value of a Byte (one raw byte), I16, I32 or I64 field of
// type typ.
//
// Revisions:
//   - 2026-12-30 14:50: initial creation
func (d *Decoder) Int(typ byte) (int64, error) {
	switch typ {
	case TypeByte:
		if d.pos >= len(d.buf) {
			return 0, d.Short("byte")
		}

		d.pos++

		return int64(int8(d.buf[d.pos-1])), nil //nolint:gosec // the bits of an int8
	case TypeI16, TypeI32, TypeI64:
		u, err := d.Uvarint()

		return int64(u>>1) ^ -int64(u&1), err
	}

	return 0, fmt.Errorf("%w: type %d is not an integer", ErrFormat, typ)
}

// Binary reads a binary or string value: a varint length, then the bytes. The result is a
// part of the buffer of d.
//
// Revisions:
//   - 2026-12-30 14:50: initial creation
func (d *Decoder) Binary() ([]byte, error) {
	n, err := d.Uvarint()
	if err != nil {
		return nil, err
	}

	if n > d.Left() {
		return nil, d.Short("binary")
	}

	var (
		end = d.pos + int(n) //nolint:gosec // n is at most Left
		b   = d.buf[d.pos:end]
	)

	d.pos = end

	return b, nil
}

// List reads the header of a list or a set: the type of the elements and their number.
//
// Revisions:
//   - 2026-12-30 14:50: initial creation
func (d *Decoder) List() (byte, int, error) {
	if d.pos >= len(d.buf) {
		return 0, 0, d.Short("list")
	}

	var (
		head = d.buf[d.pos]
		size = uint64(head >> NibbleShift)
		err  error
	)

	d.pos++

	if size == LongList {
		if size, err = d.Uvarint(); err != nil {
			return 0, 0, err
		}
	}

	if size > d.Left() { // each element has at least one byte
		return 0, 0, d.Short("list elements")
	}

	return head & NibbleMask, int(size), nil
}

// Struct reads the fields of a struct. It calls field for each field, with its id and type;
// field reads the value (or calls Skip). The struct ends at a Stop field.
//
// Benchmark: BenchmarkMetadata.
//
// Revisions:
//   - 2026-12-30 14:50: initial creation
func (d *Decoder) Struct(field func(id int16, typ byte) error) error {
	if d.depth++; d.depth > MaxDepth {
		return fmt.Errorf("%w: structs nested more than %d levels", ErrFormat, MaxDepth)
	}

	defer func() {
		d.depth--
	}()

	last := int16(0)

	for {
		id, typ, err := d.FieldHeader(last)
		if err != nil || typ == TypeStop {
			return err
		}

		if err := field(id, typ); err != nil {
			return err
		}

		last = id
	}
}

// FieldHeader reads the header of a field: a delta to the id of the last field in the high
// 4 bits (0 for a zigzag I16 id after the byte) and the type in the low 4 bits.
//
// Revisions:
//   - 2026-12-30 14:50: initial creation
func (d *Decoder) FieldHeader(last int16) (int16, byte, error) {
	if d.pos >= len(d.buf) {
		return 0, 0, d.Short("field")
	}

	var (
		head  = d.buf[d.pos]
		delta = int16(head >> NibbleShift)
		typ   = head & NibbleMask
	)

	d.pos++

	if typ == TypeStop {
		return 0, TypeStop, nil
	}

	if delta != 0 {
		return last + delta, typ, nil
	}

	id, err := d.Int(TypeI16)
	if err == nil && (id < math.MinInt16 || id > math.MaxInt16) {
		err = fmt.Errorf("%w: field id %d", ErrFormat, id)
	}

	return int16(id), typ, err //nolint:gosec // id is in the int16 range or err is set
}

// Skip reads a value of type typ and drops it.
//
// Revisions:
//   - 2026-12-30 14:50: initial creation
func (d *Decoder) Skip(typ byte) error {
	switch typ {
	case TypeTrue, TypeFalse:
		return nil
	case TypeByte, TypeI16, TypeI32, TypeI64:
		_, err := d.Int(typ)

		return err
	case TypeDouble:
		if len(d.buf)-d.pos < DoubleBytes {
			return d.Short("double")
		}

		d.pos += DoubleBytes

		return nil
	case TypeBinary:
		_, err := d.Binary()

		return err
	case TypeList, TypeSet:
		return d.SkipList()
	case TypeMap:
		return d.SkipMap()
	case TypeStruct:
		return d.Struct(func(_ int16, t byte) error {
			return d.Skip(t)
		})
	}

	return fmt.Errorf("%w: Thrift type %d", ErrFormat, typ)
}

// SkipList reads a list or a set and drops it. A bool element is one byte.
//
// No benchmark: the metadata, read one time for each file or page (BenchmarkMetadata).
//
// Revisions:
//   - 2026-12-30 14:50: initial creation
func (d *Decoder) SkipList() error {
	elem, n, err := d.List()
	if err != nil {
		return err
	}

	return d.Nested(func() error {
		for range n {
			if err := d.SkipElem(elem); err != nil {
				return err
			}
		}

		return nil
	})
}

// SkipMap reads a map and drops it: a varint size, then (for a size above 0) one byte with
// the key type and the value type, then the pairs.
//
// No benchmark: the metadata, read one time for each file or page (BenchmarkMetadata).
//
// Revisions:
//   - 2026-12-30 14:50: initial creation
func (d *Decoder) SkipMap() error {
	n, err := d.Uvarint()
	if err != nil || n == 0 {
		return err
	}

	if n >= d.Left() { // the kinds byte, then at least one byte for each pair
		return d.Short("map")
	}

	kinds := d.buf[d.pos]
	d.pos++

	return d.Nested(func() error {
		for range n {
			if err := d.SkipElem(kinds >> NibbleShift); err != nil {
				return err
			}

			if err := d.SkipElem(kinds & NibbleMask); err != nil {
				return err
			}
		}

		return nil
	})
}

// SkipElem drops one element of a list, a set or a map: a bool is one byte there.
//
// Revisions:
//   - 2026-12-30 14:50: initial creation
func (d *Decoder) SkipElem(typ byte) error {
	if typ != TypeTrue && typ != TypeFalse {
		return d.Skip(typ)
	}

	if d.pos >= len(d.buf) {
		return d.Short("bool")
	}

	d.pos++

	return nil
}

// Nested runs read one level deeper, with the MaxDepth check.
//
// Revisions:
//   - 2026-12-30 14:50: initial creation
func (d *Decoder) Nested(read func() error) error {
	if d.depth++; d.depth > MaxDepth {
		return fmt.Errorf("%w: values nested more than %d levels", ErrFormat, MaxDepth)
	}

	defer func() {
		d.depth--
	}()

	return read()
}

// Strings reads a list of strings.
//
// Revisions:
//   - 2026-12-30 14:50: initial creation
func (d *Decoder) Strings() ([]string, error) {
	elem, n, err := d.List()
	if err != nil {
		return nil, err
	}

	if elem != TypeBinary {
		return nil, fmt.Errorf("%w: a list of type %d, want strings", ErrFormat, elem)
	}

	out := make([]string, 0, n)

	for range n {
		b, err := d.Binary()
		if err != nil {
			return nil, err
		}

		out = append(out, string(b))
	}

	return out, nil
}

// Ints reads a list of integers.
//
// No benchmark: the metadata, read one time for each file (BenchmarkMetadata).
//
// Revisions:
//   - 2026-12-30 14:50: initial creation
func (d *Decoder) Ints() ([]int64, error) {
	elem, n, err := d.List()
	if err != nil {
		return nil, err
	}

	out := make([]int64, 0, n)

	for range n {
		v, err := d.Int(elem)
		if err != nil {
			return nil, err
		}

		out = append(out, v)
	}

	return out, nil
}

// Structs reads a list of structs; each calls elem with its index.
//
// No benchmark: the metadata, read one time for each file (BenchmarkMetadata).
//
// Revisions:
//   - 2026-12-30 14:50: initial creation
func (d *Decoder) Structs(elem func(i int) error) error {
	typ, n, err := d.List()
	if err != nil {
		return err
	}

	if typ != TypeStruct {
		return fmt.Errorf("%w: a list of type %d, want structs", ErrFormat, typ)
	}

	for i := range n {
		if err := elem(i); err != nil {
			return err
		}
	}

	return nil
}
