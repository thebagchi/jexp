package parquet

// The parts of the Parquet metadata (parquet.thrift of Apache Parquet) that the reader
// uses: the schema, the row groups with their column chunks, and the page headers. The
// constants are the values of the Thrift enums.

import (
	"fmt"
)

// The physical types of a column (enum Type).
//
// Revisions:
//   - 2026-12-30 14:50: initial creation
const (
	PhysBoolean   = 0
	PhysByteArray = 6
)

// The repetition of a column (enum FieldRepetitionType).
//
// Revisions:
//   - 2026-12-30 14:50: initial creation
const (
	Required = 0
	Optional = 1
	Repeated = 2
)

// The compression codecs (enum CompressionCodec).
//
// Revisions:
//   - 2026-12-30 14:50: initial creation
const (
	CodecNone   = 0
	CodecSnappy = 1
	CodecGzip   = 2
)

// The encodings (enum Encoding).
//
// Revisions:
//   - 2026-12-30 14:50: initial creation
const (
	EncPlain     = 0
	EncPlainDict = 2
	EncRLE       = 3
	EncBitPacked = 4
	EncRLEDict   = 8
)

// The page types (enum PageType).
//
// Revisions:
//   - 2026-12-30 14:50: initial creation
const (
	PageData   = 0
	PageIndex  = 1
	PageDict   = 2
	PageDataV2 = 3
)

// The ids of the fields of FileMetaData, SchemaElement, RowGroup and ColumnChunk.
//
// Revisions:
//   - 2026-12-30 14:50: initial creation
const (
	MetaSchema       = 2
	MetaRows         = 3
	MetaGroups       = 4
	SchemaType       = 1
	SchemaRepetition = 3
	SchemaName       = 4
	SchemaChildren   = 5
	GroupChunks      = 1
	GroupRows        = 3
	ChunkPath        = 1
	ChunkMeta        = 3
)

// The ids of the fields of ColumnMetaData.
//
// Revisions:
//   - 2026-12-30 14:50: initial creation
const (
	ColType     = 1
	ColCodec    = 4
	ColValues   = 5
	ColSize     = 7
	ColDataPage = 9
	ColDictPage = 11
)

// The ids of the fields of PageHeader, DataPageHeader (Data), DictionaryPageHeader (Dict)
// and DataPageHeaderV2 (V2).
//
// Revisions:
//   - 2026-12-30 14:50: initial creation
const (
	PageType        = 1
	PageRawSize     = 2
	PageSize        = 3
	PageDataHeader  = 5
	PageDictHeader  = 7
	PageV2Header    = 8
	DataValues      = 1
	DataEncoding    = 2
	DataDefEncoding = 3
	V2Values        = 1
	V2Encoding      = 4
	V2DefBytes      = 5
	V2RepBytes      = 6
	V2Compressed    = 7
)

// Schema is one element of the schema: the name, the physical type, the repetition and
// the number of children (0 for a column).
//
// Revisions:
//   - 2026-12-30 14:50: initial creation
type Schema struct {
	name       string
	typ        int64
	repetition int64
	children   int64
}

// Chunk is the column chunk of one column in one row group: the physical type, the codec,
// the number of values, the bytes of all pages, and the offsets of the first data page and
// of the dictionary page (0 if none).
//
// Revisions:
//   - 2026-12-30 14:50: initial creation
type Chunk struct {
	typ      int64
	codec    int64
	values   int64
	size     int64
	dataPage int64
	dictPage int64
}

// RowGroup is one row group: its number of rows and a chunk for each column.
//
// Revisions:
//   - 2026-12-30 14:50: initial creation
type RowGroup struct {
	rows   int64
	chunks []Chunk
}

// Meta is the FileMetaData of a file: the schema, the number of rows and the row groups.
//
// Revisions:
//   - 2026-12-30 14:50: initial creation
type Meta struct {
	schema []Schema
	rows   int64
	groups []RowGroup
}

// PageHeader is the header of a page: its type, the sizes of its data before and after
// the compression, its number of values and encoding, the encoding of the definition
// levels (v1), and for a v2 page the bytes of the levels and if the values are compressed.
//
// Revisions:
//   - 2026-12-30 14:50: initial creation
type PageHeader struct {
	typ          int64
	rawSize      int64
	size         int64
	values       int64
	encoding     int64
	defEncoding  int64
	defBytes     int64
	repBytes     int64
	uncompressed bool
}

// ReadMeta reads the FileMetaData of a file footer.
//
// Benchmark: BenchmarkMetadata.
//
// Revisions:
//   - 2026-12-30 14:50: initial creation
func ReadMeta(buf []byte) (Meta, error) {
	var (
		m = Meta{schema: nil, rows: 0, groups: nil}
		d = NewDecoder(buf)
	)

	err := d.Struct(func(id int16, typ byte) error {
		var err error

		switch id {
		case MetaSchema:
			err = d.Structs(func(_ int) error {
				s, err := ReadSchema(d)
				m.schema = append(m.schema, s)

				return err
			})
		case MetaRows:
			m.rows, err = d.Int(typ)
		case MetaGroups:
			err = d.Structs(func(_ int) error {
				g, err := ReadRowGroup(d)
				m.groups = append(m.groups, g)

				return err
			})
		default:
			err = d.Skip(typ)
		}

		return err
	})
	if err != nil {
		return m, fmt.Errorf("metadata: %w", err)
	}

	return m, nil
}

// ReadSchema reads a SchemaElement.
//
// Revisions:
//   - 2026-12-30 14:50: initial creation
func ReadSchema(d *Decoder) (Schema, error) {
	s := Schema{name: "", typ: -1, repetition: Required, children: 0}

	err := d.Struct(func(id int16, typ byte) error {
		var err error

		switch id {
		case SchemaType:
			s.typ, err = d.Int(typ)
		case SchemaRepetition:
			s.repetition, err = d.Int(typ)
		case SchemaName:
			var b []byte

			b, err = d.Binary()
			s.name = string(b)
		case SchemaChildren:
			s.children, err = d.Int(typ)
		default:
			err = d.Skip(typ)
		}

		return err
	})

	return s, err
}

// ReadRowGroup reads a RowGroup: its column chunks and its number of rows.
//
// Revisions:
//   - 2026-12-30 14:50: initial creation
func ReadRowGroup(d *Decoder) (RowGroup, error) {
	g := RowGroup{rows: 0, chunks: nil}

	err := d.Struct(func(id int16, typ byte) error {
		switch id {
		case GroupChunks:
			return d.Structs(func(_ int) error {
				c, err := ReadChunk(d)
				g.chunks = append(g.chunks, c)

				return err
			})
		case GroupRows:
			var err error

			g.rows, err = d.Int(typ)

			return err
		}

		return d.Skip(typ)
	})

	return g, err
}

// ReadChunk reads a ColumnChunk with its ColumnMetaData. A chunk in another file (a
// file_path that is not empty) is ErrUnsupported.
//
// Revisions:
//   - 2026-12-30 14:50: initial creation
func ReadChunk(d *Decoder) (Chunk, error) {
	c := Chunk{typ: -1, codec: 0, values: 0, size: 0, dataPage: 0, dictPage: 0}

	err := d.Struct(func(id int16, typ byte) error {
		switch id {
		case ChunkPath:
			path, err := d.Binary()
			if err == nil && len(path) > 0 {
				err = fmt.Errorf(
					"%w: a column chunk in the file %q",
					ErrUnsupported,
					path,
				)
			}

			return err
		case ChunkMeta:
			return d.Struct(func(id int16, typ byte) error {
				return ReadChunkField(d, &c, id, typ)
			})
		}

		return d.Skip(typ)
	})

	return c, err
}

// ReadChunkField reads one field of a ColumnMetaData into c.
//
// Revisions:
//   - 2026-12-30 14:50: initial creation
func ReadChunkField(d *Decoder, c *Chunk, id int16, typ byte) error {
	var (
		fields = map[int16]*int64{
			ColType:     &c.typ,
			ColCodec:    &c.codec,
			ColValues:   &c.values,
			ColSize:     &c.size,
			ColDataPage: &c.dataPage,
			ColDictPage: &c.dictPage,
		}
		err error
	)

	p, ok := fields[id]
	if !ok {
		return d.Skip(typ)
	}

	*p, err = d.Int(typ)

	return err
}

// ReadPageHeader reads a PageHeader with the header of its kind of page.
//
// Benchmark: BenchmarkStrings.
//
// Revisions:
//   - 2026-12-30 14:50: initial creation
func ReadPageHeader(d *Decoder) (PageHeader, error) {
	h := PageHeader{
		typ:          -1,
		rawSize:      0,
		size:         0,
		values:       0,
		encoding:     EncPlain,
		defEncoding:  EncRLE,
		defBytes:     0,
		repBytes:     0,
		uncompressed: false,
	}

	err := d.Struct(func(id int16, typ byte) error {
		var err error

		switch id {
		case PageType:
			h.typ, err = d.Int(typ)
		case PageRawSize:
			h.rawSize, err = d.Int(typ)
		case PageSize:
			h.size, err = d.Int(typ)
		case PageDataHeader, PageDictHeader, PageV2Header:
			err = d.Struct(func(f int16, t byte) error {
				return ReadKindField(d, &h, KindField{page: id, id: f, typ: t})
			})
		default:
			err = d.Skip(typ)
		}

		return err
	})

	return h, err
}

// KindField is one field of the header of a kind of page: page is the field of the
// PageHeader (PageDataHeader, PageDictHeader or PageV2Header), id and typ those of the
// field.
//
// Revisions:
//   - 2026-12-30 14:50: initial creation
type KindField struct {
	page int16
	id   int16
	typ  byte
}

// ReadKindField reads one field of a DataPageHeader, DictionaryPageHeader or
// DataPageHeaderV2 into h. The first two have the number of values and the encoding in
// the same fields.
//
// Revisions:
//   - 2026-12-30 14:50: initial creation
func ReadKindField(d *Decoder, h *PageHeader, f KindField) error {
	if f.page == PageV2Header {
		return ReadV2Field(d, h, f)
	}

	var p *int64

	switch {
	case f.id == DataValues:
		p = &h.values
	case f.id == DataEncoding:
		p = &h.encoding
	case f.id == DataDefEncoding && f.page == PageDataHeader:
		p = &h.defEncoding
	default:
		return d.Skip(f.typ)
	}

	var err error

	*p, err = d.Int(f.typ)

	return err
}

// ReadV2Field reads one field of a DataPageHeaderV2 into h.
//
// Revisions:
//   - 2026-12-30 14:50: initial creation
func ReadV2Field(d *Decoder, h *PageHeader, f KindField) error {
	var p *int64

	switch f.id {
	case V2Values:
		p = &h.values
	case V2Encoding:
		p = &h.encoding
	case V2DefBytes:
		p = &h.defBytes
	case V2RepBytes:
		p = &h.repBytes
	case V2Compressed:
		h.uncompressed = f.typ == TypeFalse

		return nil
	default:
		return d.Skip(f.typ)
	}

	var err error

	*p, err = d.Int(f.typ)

	return err
}
