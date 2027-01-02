// Package parquet reads the string columns of a Parquet file, such as the "text" column of
// the OpenWebText files of Hugging Face, with the Go standard library only. It reads the
// file one page at a time, thus the memory is about one page (about 1 MiB), not the file.
//
// It reads a flat schema (no nested columns), REQUIRED and OPTIONAL BYTE_ARRAY columns, the
// codecs UNCOMPRESSED, SNAPPY and GZIP, the encodings PLAIN, PLAIN_DICTIONARY and
// RLE_DICTIONARY, the RLE definition levels, and data pages v1 and v2. Other parts give
// ErrUnsupported with their name. A null value gives ErrNull.
//
// Revisions:
//   - 2026-12-30 14:50: initial creation
package parquet

import (
	"bytes"
	"compress/gzip"
	"context"
	"encoding/binary"
	"errors"
	"fmt"
	"io"
	"os"

	"github.com/thebagchi/jexp/nn/nanogpt_go/internal/fileio"
)

// ErrFormat is the error for a file that is not a correct Parquet file; ErrShort (an
// ErrFormat) for metadata that ends too early; ErrUnsupported for a part of the format that
// the reader does not have; ErrNull for a null value; ErrColumn for a column that is not in
// the file; ErrClosed for a call after Close.
//
// Revisions:
//   - 2026-12-30 14:50: initial creation
var (
	ErrFormat      = errors.New("not a correct Parquet file")
	ErrShort       = fmt.Errorf("%w: the metadata ends too early", ErrFormat)
	ErrUnsupported = errors.New("not supported by the Parquet reader")
	ErrNull        = errors.New("a null value")
	ErrColumn      = errors.New("no such column")
	ErrClosed      = errors.New("the Parquet file is closed")
)

// Magic is the first and the last 4 bytes of a Parquet file; FooterLen is the bytes after
// the metadata (its length and Magic); MaxPage is the largest page and the largest metadata
// that the reader accepts; HeaderPeek is the first number of bytes that the reader reads for
// a page header (it reads more for a larger header).
//
// Revisions:
//   - 2026-12-30 14:50: initial creation
const (
	Magic      = "PAR1"
	FooterLen  = 8
	MaxPage    = 1 << 30
	HeaderPeek = 1 << 10
)

// File is an open Parquet file: the file, its size and its metadata. Open makes it.
//
// Revisions:
//   - 2026-12-30 14:50: initial creation
type File struct {
	f    *os.File
	size int64
	meta Meta
}

// Open opens the Parquet file path and reads its metadata. Call Close when you do not need
// the File.
//
// Example:
//
//	f, err := parquet.Open("train-00000-of-00080.parquet")
//	if err != nil {
//		return err
//	}
//	defer f.Close()
//
//	err = f.Strings(ctx, "text", func(text string) error {
//		fmt.Println(len(text))
//
//		return nil
//	})
//
// Revisions:
//   - 2026-12-30 14:50: initial creation
func Open(path string) (*File, error) {
	f, err := os.Open(path) //nolint:gosec // the caller names the file to read
	if err != nil {
		return nil, fmt.Errorf("parquet: %w", err)
	}

	p, err := ReadFile(f)
	if err != nil {
		_ = f.Close()

		return nil, fmt.Errorf("parquet %s: %w", path, err)
	}

	return p, nil
}

// ReadFile checks the magic bytes of f and reads its metadata.
//
// Revisions:
//   - 2026-12-30 14:50: initial creation
func ReadFile(f *os.File) (*File, error) {
	st, err := f.Stat()
	if err != nil {
		return nil, fmt.Errorf("stat: %w", err)
	}

	size := st.Size()

	metaLen, err := ReadFooter(f, size)
	if err != nil {
		return nil, err
	}

	buf := make([]byte, metaLen)
	if err := ReadAt(f, buf, size-FooterLen-metaLen); err != nil {
		return nil, err
	}

	meta, err := ReadMeta(buf)
	if err != nil {
		return nil, err
	}

	return &File{f: f, size: size, meta: meta}, nil
}

// ReadFooter checks the first and the last 4 bytes of the file f of size bytes, and gives
// the length of the metadata.
//
// Revisions:
//   - 2026-12-30 14:50: initial creation
func ReadFooter(f io.ReaderAt, size int64) (int64, error) {
	if size < int64(len(Magic)+FooterLen) {
		return 0, fmt.Errorf("%w: %d bytes", ErrFormat, size)
	}

	var (
		head = make([]byte, len(Magic))
		foot = make([]byte, FooterLen)
	)

	if err := ReadAt(f, head, 0); err != nil {
		return 0, err
	}

	if err := ReadAt(f, foot, size-FooterLen); err != nil {
		return 0, err
	}

	metaLen := int64(binary.LittleEndian.Uint32(foot))
	if string(head) != Magic || string(foot[len(foot)-len(Magic):]) != Magic ||
		metaLen > size-int64(len(Magic)+FooterLen) || metaLen > MaxPage {
		return 0, fmt.Errorf("%w: no %s marks or a wrong metadata length", ErrFormat,
			Magic)
	}

	return metaLen, nil
}

// ReadAt reads len(buf) bytes of f at off.
//
// Revisions:
//   - 2026-12-30 14:50: initial creation
func ReadAt(f io.ReaderAt, buf []byte, off int64) error {
	if _, err := f.ReadAt(buf, off); err != nil {
		return fmt.Errorf("read %d bytes at %d: %w", len(buf), off, err)
	}

	return nil
}

// Close closes the file. A second Close does nothing.
//
// Revisions:
//   - 2026-12-30 14:50: initial creation
func (p *File) Close() error {
	if p == nil || p.f == nil {
		return nil
	}

	err := p.f.Close()
	p.f = nil

	if err != nil {
		return fmt.Errorf("parquet: %w", err)
	}

	return nil
}

// NumRows gives the number of rows of the file; 0 for a closed or nil File.
//
// Revisions:
//   - 2026-12-30 14:50: initial creation
func (p *File) NumRows() int64 {
	if p == nil || p.f == nil {
		return 0
	}

	return p.meta.rows
}

// Strings calls fn with the value of the string column of each row, in the order of the
// file. It stops at the first error of fn, and at the next page when ctx ends (the error is
// then the cause of ctx). A null value gives ErrNull. The text is a copy: it stays correct
// after fn.
//
// Benchmark: BenchmarkStrings.
//
// Revisions:
//   - 2026-12-30 14:50: initial creation
func (p *File) Strings(ctx context.Context, column string, fn func(text string) error) error {
	if p == nil || p.f == nil {
		return ErrClosed
	}

	col, maxDef, err := FindColumn(p.meta.schema, column)
	if err != nil {
		return err
	}

	for g, group := range p.meta.groups {
		if col >= len(group.chunks) {
			return fmt.Errorf("%w: row group %d has %d columns", ErrFormat, g,
				len(group.chunks))
		}

		r := NewChunkReader(p, group.chunks[col], maxDef)
		if err := r.Read(ctx, fn); err != nil {
			return fmt.Errorf("parquet: row group %d, column %s: %w", g, column, err)
		}
	}

	return nil
}

// FindColumn gives the index of the chunk of the column name in each row group, and its
// largest definition level (1 for OPTIONAL, 0 for REQUIRED). The schema must be flat (a root
// with columns only), and the column a BYTE_ARRAY that is not REPEATED.
//
// No benchmark: a loop over the schema, one time for each call of Strings.
//
// Revisions:
//   - 2026-12-30 14:50: initial creation
func FindColumn(schema []Schema, name string) (int, int, error) {
	if len(schema) == 0 {
		return 0, 0, fmt.Errorf("%w: no schema", ErrFormat)
	}

	for i, s := range schema[1:] {
		if s.children > 0 {
			return 0, 0, fmt.Errorf("%w: the nested column %s", ErrUnsupported, s.name)
		}

		if s.name != name {
			continue
		}

		switch {
		case s.typ != PhysByteArray:
			return 0, 0, fmt.Errorf(
				"%w: column %s of physical type %d",
				ErrUnsupported,
				name,
				s.typ,
			)
		case s.repetition == Repeated:
			return 0, 0, fmt.Errorf("%w: the repeated column %s", ErrUnsupported, name)
		case s.repetition == Optional:
			return i, 1, nil
		}

		return i, 0, nil
	}

	return 0, 0, fmt.Errorf("%w: %s", ErrColumn, name)
}

// Decompress gives the rawSize bytes of the page data src of the codec. For a compressed
// codec it writes them into buf when it is large enough, else into a new buffer.
//
// Benchmark: BenchmarkStrings.
//
// Revisions:
//   - 2026-12-30 14:50: initial creation
//   - 2027-01-02 12:56: no buffer for a size that the codec cannot give
func Decompress(codec int64, src, buf []byte, rawSize int64) ([]byte, error) {
	if rawSize < 0 || rawSize > MaxPage {
		return nil, fmt.Errorf("%w: page of %d bytes", ErrFormat, rawSize)
	}

	if codec == CodecNone {
		if int64(len(src)) != rawSize {
			return nil, fmt.Errorf(
				"%w: page of %d bytes, want %d",
				ErrFormat,
				len(src),
				rawSize,
			)
		}

		return src, nil
	}

	if rawSize > int64(len(src)+1)*fileio.MaxInflate {
		return nil, fmt.Errorf("%w: page of %d bytes from %d bytes", ErrFormat, rawSize,
			len(src))
	}

	if int64(cap(buf)) < rawSize {
		buf = make([]byte, rawSize)
	}

	buf = buf[:rawSize]

	switch codec {
	case CodecSnappy:
		return buf, Snappy(buf, src)
	case CodecGzip:
		return buf, Gunzip(buf, src)
	}

	return nil, fmt.Errorf("%w: codec %d", ErrUnsupported, codec)
}

// Gunzip decodes the gzip data src into dst, which has the length of the result.
//
// Revisions:
//   - 2026-12-30 14:50: initial creation
func Gunzip(dst, src []byte) error {
	z, err := gzip.NewReader(bytes.NewReader(src))
	if err != nil {
		return fmt.Errorf("%w: gzip: %w", ErrFormat, err)
	}

	if _, err := io.ReadFull(z, dst); err != nil {
		return fmt.Errorf("%w: gzip: %w", ErrFormat, err)
	}

	if n, _ := z.Read(make([]byte, 1)); n != 0 {
		return fmt.Errorf("%w: gzip gives more than %d bytes", ErrFormat, len(dst))
	}

	return nil
}
