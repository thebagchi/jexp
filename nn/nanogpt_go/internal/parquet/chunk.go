package parquet

// The reader of one column chunk: the pages one after the other, a dictionary page first
// when the chunk has one. A data page v1 has the definition levels (a 4-byte length, then
// the hybrid encoding) and the values in one compressed block; a v2 page has the levels
// before the compressed values, without the 4-byte length.

import (
	"context"
	"encoding/binary"
	"errors"
	"fmt"
	"math/bits"
)

// LenBytes is the bytes of the length before each PLAIN BYTE_ARRAY value and before the
// definition levels of a v1 page.
//
// Revisions:
//   - 2026-12-30 14:50: initial creation
const (
	LenBytes = 4
)

// MaxValues is the largest number of values of a data page (16 Mi). A page of some bytes can have
// any number of equal dictionary indices, thus its size gives no limit for the buffers.
//
// Revisions:
//   - 2027-01-02 12:56: initial creation
const (
	MaxValues = 1 << 24
)

// ChunkReader reads the pages of one column chunk: the file, the chunk, the largest
// definition level, the dictionary, the position of the next page and the end of the chunk,
// the buffers of the page bytes, of the uncompressed page and of the levels and indices,
// and the values that it gave.
//
// Revisions:
//   - 2026-12-30 14:50: initial creation
type ChunkReader struct {
	file   *File
	chunk  Chunk
	maxDef int
	dict   []string
	pos    int64
	end    int64
	page   []byte
	raw    []byte
	levels []uint32
	index  []uint32
	done   int64
}

// NewChunkReader gives the reader of chunk c of file p; maxDef is the largest definition
// level of the column (FindColumn).
//
// Revisions:
//   - 2026-12-30 14:50: initial creation
func NewChunkReader(p *File, c Chunk, maxDef int) *ChunkReader {
	start := c.dataPage
	if c.dictPage > 0 && c.dictPage < start {
		start = c.dictPage
	}

	return &ChunkReader{
		file:   p,
		chunk:  c,
		maxDef: maxDef,
		dict:   nil,
		pos:    start,
		end:    start + c.size,
		page:   nil,
		raw:    nil,
		levels: nil,
		index:  nil,
		done:   0,
	}
}

// Read calls fn for each value of the chunk, page by page. It checks ctx before each page.
//
// Benchmark: BenchmarkStrings.
//
// Revisions:
//   - 2026-12-30 14:50: initial creation
func (r *ChunkReader) Read(ctx context.Context, fn func(text string) error) error {
	if err := r.Check(); err != nil {
		return err
	}

	for r.done < r.chunk.values {
		if err := ctx.Err(); err != nil {
			return fmt.Errorf("at value %d: %w", r.done, context.Cause(ctx))
		}

		h, data, err := r.NextPage()
		if err != nil {
			return err
		}

		if err := r.Page(h, data, fn); err != nil {
			return err
		}
	}

	return nil
}

// Check checks the type and the place of the chunk in the file.
//
// Revisions:
//   - 2026-12-30 14:50: initial creation
func (r *ChunkReader) Check() error {
	switch {
	case r.chunk.typ != PhysByteArray:
		return fmt.Errorf("%w: a chunk of physical type %d", ErrUnsupported, r.chunk.typ)
	case r.pos < int64(len(Magic)) || r.end > r.file.size-FooterLen || r.chunk.size < 0:
		return fmt.Errorf("%w: chunk at %d..%d", ErrFormat, r.pos, r.end)
	}

	return nil
}

// Page decodes one page with the function of its type; it drops an index page.
//
// Revisions:
//   - 2026-12-30 14:50: initial creation
func (r *ChunkReader) Page(h PageHeader, data []byte, fn func(text string) error) error {
	switch h.typ {
	case PageDict:
		return r.ReadDict(h, data)
	case PageData:
		return r.ReadDataV1(h, data, fn)
	case PageDataV2:
		return r.ReadDataV2(h, data, fn)
	}

	return nil
}

// NextPage reads the header (ReadHeader) and the bytes of the next page.
//
// Revisions:
//   - 2026-12-30 14:50: initial creation
func (r *ChunkReader) NextPage() (PageHeader, []byte, error) {
	h, err := r.ReadHeader()
	if err != nil {
		return h, nil, err
	}

	if int64(cap(r.page)) < h.size {
		r.page = make([]byte, h.size)
	}

	r.page = r.page[:h.size]
	err = ReadAt(r.file.f, r.page, r.pos)
	r.pos += h.size

	return h, r.page, err
}

// ReadHeader reads the header of the next page, and moves pos after it. It reads
// HeaderPeek bytes first, and 4 times more each time that the header is longer.
//
// No benchmark: BenchmarkPages measures it as the first part of NextPage.
//
// Revisions:
//   - 2026-12-30 14:50: initial creation
func (r *ChunkReader) ReadHeader() (PageHeader, error) {
	var none PageHeader

	for peek := int64(HeaderPeek); ; peek *= 4 {
		var (
			left = r.end - r.pos
			n    = min(peek, left)
		)

		if n <= 0 {
			return none, fmt.Errorf("%w: the chunk ends after %d of %d values",
				ErrFormat, r.done, r.chunk.values)
		}

		buf := make([]byte, n)
		if err := ReadAt(r.file.f, buf, r.pos); err != nil {
			return none, err
		}

		d := NewDecoder(buf)

		h, err := ReadPageHeader(d)
		if errors.Is(err, ErrShort) && n < left && n < MaxPage {
			continue
		}

		switch {
		case err != nil:
			return h, fmt.Errorf("page header at %d: %w", r.pos, err)
		case h.size < 0 || h.size > left-int64(d.Pos()):
			return h, fmt.Errorf(
				"%w: page of %d bytes at %d",
				ErrFormat,
				h.size,
				r.pos,
			)
		}

		r.pos += int64(d.Pos())

		return h, nil
	}
}

// ReadDict reads a dictionary page: PLAIN byte arrays.
//
// Revisions:
//   - 2026-12-30 14:50: initial creation
func (r *ChunkReader) ReadDict(h PageHeader, data []byte) error {
	if h.encoding != EncPlain && h.encoding != EncPlainDict {
		return fmt.Errorf("%w: dictionary encoding %d", ErrUnsupported, h.encoding)
	}

	raw, err := Decompress(r.chunk.codec, data, r.raw, h.rawSize)
	if err != nil {
		return err
	}

	r.dict = r.dict[:0]

	return Plain(raw, int(h.values), func(text string) error {
		r.dict = append(r.dict, text)

		return nil
	})
}

// ReadDataV1 reads a data page v1: the definition levels (4-byte length, then RLE) for an
// OPTIONAL column, then the values, all in one compressed block.
//
// Revisions:
//   - 2026-12-30 14:50: initial creation
func (r *ChunkReader) ReadDataV1(h PageHeader, data []byte, fn func(string) error) error {
	raw, err := Decompress(r.chunk.codec, data, r.raw, h.rawSize)
	if err != nil {
		return err
	}

	if r.chunk.codec != CodecNone {
		r.raw = raw
	}

	levels := raw[:0]

	if r.maxDef > 0 {
		if h.defEncoding != EncRLE {
			return fmt.Errorf("%w: definition level encoding %d", ErrUnsupported,
				h.defEncoding)
		}

		if len(raw) < LenBytes {
			return fmt.Errorf("%w: no definition levels", ErrFormat)
		}

		n := int(binary.LittleEndian.Uint32(raw))
		if n > len(raw)-LenBytes {
			return fmt.Errorf("%w: definition levels of %d bytes", ErrFormat, n)
		}

		levels, raw = raw[LenBytes:LenBytes+n], raw[LenBytes+n:]
	}

	return r.ReadValues(h, levels, raw, fn)
}

// ReadDataV2 reads a data page v2: the repetition and the definition levels (not
// compressed), then the values (compressed unless the header says no).
//
// Revisions:
//   - 2026-12-30 14:50: initial creation
func (r *ChunkReader) ReadDataV2(h PageHeader, data []byte, fn func(string) error) error {
	head := h.repBytes + h.defBytes
	if h.repBytes != 0 || h.defBytes < 0 || head > int64(len(data)) || head > h.rawSize {
		return fmt.Errorf("%w: page v2 levels of %d and %d bytes", ErrFormat, h.repBytes,
			h.defBytes)
	}

	var (
		levels = data[:head]
		codec  = r.chunk.codec
	)

	if h.uncompressed {
		codec = CodecNone
	}

	raw, err := Decompress(codec, data[head:], r.raw, h.rawSize-head)
	if err != nil {
		return err
	}

	if codec != CodecNone {
		r.raw = raw
	}

	return r.ReadValues(h, levels, raw, fn)
}

// CheckValues checks the number of values of a data page: at most those that the chunk still
// has, and at most MaxValues.
//
// Revisions:
//   - 2027-01-02 13:08: initial creation (from ReadValues)
func (r *ChunkReader) CheckValues(h PageHeader) error {
	switch {
	case h.values < 0 || h.values > r.chunk.values-r.done:
		return fmt.Errorf("%w: page of %d values", ErrFormat, h.values)
	case h.values > MaxValues:
		return fmt.Errorf("%w: page of %d values", ErrUnsupported, h.values)
	}

	return nil
}

// ReadValues decodes the definition levels and the values of a data page and calls fn for
// each value. A level below maxDef is a null: ErrNull.
//
// Revisions:
//   - 2026-12-30 14:50: initial creation
//   - 2027-01-02 12:56: at most MaxValues values
func (r *ChunkReader) ReadValues(h PageHeader, levels, raw []byte, fn func(string) error) error {
	if err := r.CheckValues(h); err != nil {
		return err
	}

	n := int(h.values)

	if r.maxDef > 0 {
		r.levels = Grow(r.levels, n)
		if _, err := Hybrid(r.levels, levels, bits.Len(uint(r.maxDef))); err != nil {
			return err
		}

		for i, l := range r.levels {
			if int(l) < r.maxDef {
				return fmt.Errorf("%w at value %d", ErrNull, r.done+int64(i))
			}
		}
	}

	var err error

	switch h.encoding {
	case EncPlain:
		err = Plain(raw, n, fn)
	case EncPlainDict, EncRLEDict:
		err = r.Dict(raw, n, fn)
	default:
		err = fmt.Errorf("%w: value encoding %d", ErrUnsupported, h.encoding)
	}

	r.done += h.values

	return err
}

// Dict decodes n dictionary indices (one byte with the bit width, then the hybrid
// encoding) and calls fn with each value of the dictionary.
//
// Revisions:
//   - 2026-12-30 14:50: initial creation
func (r *ChunkReader) Dict(raw []byte, n int, fn func(string) error) error {
	if len(raw) < 1 {
		return fmt.Errorf("%w: no bit width of the indices", ErrFormat)
	}

	r.index = Grow(r.index, n)
	if _, err := Hybrid(r.index, raw[1:], int(raw[0])); err != nil {
		return err
	}

	for _, i := range r.index {
		if int(i) >= len(r.dict) {
			return fmt.Errorf("%w: index %d of a dictionary of %d", ErrFormat, i,
				len(r.dict))
		}

		if err := fn(r.dict[i]); err != nil {
			return err
		}
	}

	return nil
}

// Plain decodes n PLAIN byte arrays (a 4-byte length, then the bytes) and calls fn with
// each. The values are substrings of one copy of raw.
//
// Benchmark: BenchmarkStrings.
//
// Revisions:
//   - 2026-12-30 14:50: initial creation
func Plain(raw []byte, n int, fn func(string) error) error {
	var (
		text = string(raw)
		pos  = 0
	)

	for i := range n {
		if len(text)-pos < LenBytes {
			return fmt.Errorf(
				"%w: value %d of %d after the end of the page",
				ErrFormat,
				i,
				n,
			)
		}

		size := int(binary.LittleEndian.Uint32(raw[pos:]))
		pos += LenBytes

		if size > len(text)-pos {
			return fmt.Errorf("%w: value %d of %d bytes", ErrFormat, i, size)
		}

		if err := fn(text[pos : pos+size]); err != nil {
			return err
		}

		pos += size
	}

	return nil
}

// Grow gives buf with length n, a new buffer when its capacity is smaller.
//
// Revisions:
//   - 2026-12-30 14:50: initial creation
func Grow(buf []uint32, n int) []uint32 {
	if cap(buf) < n {
		return make([]uint32, n)
	}

	return buf[:n]
}
