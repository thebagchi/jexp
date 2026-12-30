package parquet

import (
	"encoding/binary"
	"errors"
	"os"
	"path/filepath"
	"reflect"
	"slices"
	"testing"

	"github.com/thebagchi/jexp/nn/nanogpt_go/internal/must"
)

// Compact writes Thrift compact values for the tests: last is the id of the last field.
//
// Revisions:
//   - 2026-12-30 14:50: initial creation
type Compact struct {
	buf  []byte
	last int16
}

// Field writes a field header: the short form for a delta of 1..15, else the long form.
//
// No benchmark: a test helper.
//
// Revisions:
//   - 2026-12-30 14:50: initial creation
func (c *Compact) Field(id int16, typ byte) *Compact {
	if delta := id - c.last; delta > 0 && delta <= LongList {
		c.buf = append(c.buf, byte(delta)<<4|typ)
	} else {
		c.buf = binary.AppendUvarint(append(c.buf, typ), Zigzag(int64(id)))
	}

	c.last = id

	return c
}

// Int writes a zigzag varint.
//
// No benchmark: a test helper.
//
// Revisions:
//   - 2026-12-30 14:50: initial creation
func (c *Compact) Int(v int64) *Compact {
	c.buf = binary.AppendUvarint(c.buf, Zigzag(v))

	return c
}

// Bytes writes a binary value.
//
// No benchmark: a test helper.
//
// Revisions:
//   - 2026-12-30 14:50: initial creation
func (c *Compact) Bytes(s string) *Compact {
	c.buf = append(binary.AppendUvarint(c.buf, uint64(len(s))), s...)

	return c
}

// Raw writes bytes as they are.
//
// No benchmark: a test helper.
//
// Revisions:
//   - 2026-12-30 14:50: initial creation
func (c *Compact) Raw(b ...byte) *Compact {
	c.buf = append(c.buf, b...)

	return c
}

// Zigzag gives the zigzag form of v.
//
// Revisions:
//   - 2026-12-30 14:50: initial creation
func Zigzag(v int64) uint64 {
	return uint64(v<<1) ^ uint64(v>>63) //nolint:gosec // the bits of the zigzag form
}

// Sample is what TestDecoder reads: the values of the fields 310 to 313.
//
// Revisions:
//   - 2026-12-30 14:50: initial creation
type Sample struct {
	text    string
	number  int64
	strings []string
	ints    []int64
}

// ReadSample gives the field function of Decoder.Struct that reads the fields 310 to 313
// into s and skips the others.
//
// No benchmark: a test helper.
//
// Revisions:
//   - 2026-12-30 14:50: initial creation
func ReadSample(d *Decoder, s *Sample) func(id int16, typ byte) error {
	return func(id int16, typ byte) error {
		var err error

		switch id {
		case 310:
			b, e := d.Binary()
			s.text, err = string(b), e
		case 311:
			s.number, err = d.Int(typ)
		case 312:
			s.strings, err = d.Strings()
		case 313:
			s.ints, err = d.Ints()
		default:
			err = d.Skip(typ)
		}

		return err
	}
}

// TestDecoder checks the decoder: fields of each type that it skips (a double, a map, a
// set, a list of bools, a nested struct, a long field id, a list with a long size), then a
// string, a negative I64, a list of strings and a list of I32.
//
// Revisions:
//   - 2026-12-30 14:50: initial creation
func TestDecoder(t *testing.T) {
	t.Parallel()

	c := &Compact{buf: nil, last: 0}
	c.Field(1, TypeDouble).Raw(0, 0, 0, 0, 0, 0, 0xf0, 0x3f)
	c.Field(2, TypeMap).Raw(2, TypeBinary<<4|TypeI32).Bytes("k1").Int(1).Bytes("k2").Int(-2)
	c.Field(3, TypeSet).Raw(2<<4 | TypeI64).Int(5).Int(6)
	c.Field(4, TypeList).Raw(3<<4|TypeTrue, 1, 2, 1)
	c.Field(5, TypeStruct).Raw(0x15).Int(7).Raw(0x18).Bytes("inner").Raw(0x11, TypeStop)
	c.Field(300, TypeByte).Raw(0xff)
	c.Field(301, TypeList).Raw(LongList<<4|TypeByte, 20).Raw(make([]byte, 20)...)
	c.Field(302, TypeTrue).Field(303, TypeFalse)
	c.Field(310, TypeBinary).Bytes("hello")
	c.Field(311, TypeI64).Int(-1234567890123)
	c.Field(312, TypeList).Raw(2<<4 | TypeBinary).Bytes("a").Bytes("bc")
	c.Field(313, TypeList).Raw(3<<4 | TypeI32).Int(1).Int(-1).Int(300)
	c.Raw(TypeStop)

	var (
		d    = NewDecoder(c.buf)
		got  = Sample{text: "", number: 0, strings: nil, ints: nil}
		want = Sample{
			text:    "hello",
			number:  -1234567890123,
			strings: []string{"a", "bc"},
			ints:    []int64{1, -1, 300},
		}
	)

	err := d.Struct(ReadSample(d, &got))
	if err != nil || !reflect.DeepEqual(got, want) || d.Pos() != len(c.buf) {
		t.Errorf("%v: %+v, read %d of %d bytes", err, got, d.Pos(), len(c.buf))
	}
}

// TestDecoderErrors checks ErrFormat for cut values and ErrShort for cut metadata, a wrong
// type, and structs nested deeper than MaxDepth.
//
// Revisions:
//   - 2026-12-30 14:50: initial creation
func TestDecoderErrors(t *testing.T) {
	t.Parallel()

	var (
		nest  = slices.Repeat([]byte{0x1c}, MaxDepth+1)
		deep  = slices.Concat(nest, make([]byte, MaxDepth+1))
		cases = map[string][]byte{
			"cut field":  {0x15},
			"cut binary": {0x18, 10, 'a'},
			"cut double": {0x17, 1, 2},
			"cut list":   {0x19, 0x35, 1},
			"cut map":    {0x1b, 2},
			"no stop":    {0x15, 2},
			"bad type":   {0x1d},
			"deep":       deep,
		}
	)

	for name, buf := range cases {
		d := NewDecoder(buf)

		err := d.Struct(func(_ int16, typ byte) error {
			return d.Skip(typ)
		})
		if !errors.Is(err, ErrFormat) {
			t.Errorf("%s: %v, want ErrFormat", name, err)
		}
	}

	if _, err := NewDecoder([]byte{0x18}).Binary(); !errors.Is(err, ErrShort) {
		t.Errorf("cut binary: %v, want ErrShort", err)
	}

	if _, err := NewDecoder([]byte{1}).Int(TypeBinary); !errors.Is(err, ErrFormat) {
		t.Errorf("Int of a binary: %v, want ErrFormat", err)
	}
}

// Footer gives the metadata bytes of a test file.
//
// No benchmark: a test helper.
//
// Revisions:
//   - 2026-12-30 14:50: initial creation
func Footer(tb testing.TB, name string) []byte {
	tb.Helper()

	var (
		raw = must.Get(os.ReadFile(filepath.Join(TestDir, name+".parquet"))).Of(tb)
		n   = int(binary.LittleEndian.Uint32(raw[len(raw)-FooterLen:]))
	)

	return raw[len(raw)-FooterLen-n : len(raw)-FooterLen]
}

// TestReadMeta checks the metadata of a test file: the schema, the rows, the row groups and
// the chunks.
//
// Revisions:
//   - 2026-12-30 14:50: initial creation
func TestReadMeta(t *testing.T) {
	t.Parallel()

	m := must.Get(ReadMeta(Footer(t, "two_columns"))).Of(t)

	var (
		names = make([]string, 0, len(m.schema))
		rows  int64
	)

	for _, s := range m.schema {
		names = append(names, s.name)
	}

	for _, g := range m.groups {
		rows += g.rows

		text := g.chunks[len(g.chunks)-1]
		if len(g.chunks) != 2 || text.typ != PhysByteArray || text.codec != CodecSnappy {
			t.Errorf("chunks %+v", g.chunks)
		}
	}

	if !slices.Equal(names, []string{"schema", "id", "text"}) || rows != m.rows ||
		len(m.groups) < 2 {
		t.Errorf("schema %q, %d rows in %d groups, want %d", names, rows, len(m.groups),
			m.rows)
	}
}

// BenchmarkMetadata measures ReadMeta on the footer of a test file.
//
// Revisions:
//   - 2026-12-30 14:50: initial creation
func BenchmarkMetadata(b *testing.B) {
	buf := Footer(b, "two_columns")
	b.SetBytes(int64(len(buf)))

	for b.Loop() {
		if _, err := ReadMeta(buf); err != nil {
			b.Fatal(err)
		}
	}
}
