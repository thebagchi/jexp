package internal

// A reader of safetensors files: an 8-byte little-endian length, a JSON header (the name of
// each tensor with its data type, shape and byte offsets in the data), then the data. The
// reader keeps the file open and reads one tensor at a time (ReadAt), so a file larger than
// the memory is no problem.

import (
	"encoding/binary"
	"encoding/json"
	"fmt"
	"io"
	"os"
	"slices"
	"strings"
)

// HeaderSize is the size of the length of the header; MaxHeader the largest header that the
// reader takes; KeyMetadata the key of the metadata in the header.
//
// Revisions:
//   - 2026-12-30 14:46: initial creation
const (
	HeaderSize  = 8
	MaxHeader   = 100 << 20
	KeyMetadata = "__metadata__"
)

// SafeEntry is one tensor of a safetensors file: its data type, its shape, and the start and
// the end of its bytes in the data.
//
// Revisions:
//   - 2026-12-30 14:46: initial creation
type SafeEntry struct {
	dtype      DType
	shape      []int
	start, end int64
}

// SafeFile is an open safetensors file: the file, the offset of the data, the tensors, the
// names that Read took, and a buffer for the bytes of one tensor. Call Close when you do not
// need it.
//
// Revisions:
//   - 2026-12-30 14:46: initial creation
type SafeFile struct {
	f       *os.File
	base    int64
	entries map[string]SafeEntry
	used    map[string]bool
	buf     []byte
}

// OpenSafe opens a safetensors file and reads its header.
//
// Revisions:
//   - 2026-12-30 14:46: initial creation
func OpenSafe(path string) (*SafeFile, error) {
	f, err := os.Open(path)
	if err != nil {
		return nil, fmt.Errorf("safetensors: %w", err)
	}

	s, err := ReadSafe(f)
	if err != nil {
		_ = f.Close()

		return nil, fmt.Errorf("%s: %w", path, err)
	}

	return s, nil
}

// ReadSafe reads the header of the safetensors file f; the SafeFile then owns f.
//
// Revisions:
//   - 2026-12-30 14:46: initial creation
func ReadSafe(f *os.File) (*SafeFile, error) {
	st, err := f.Stat()
	if err != nil {
		return nil, fmt.Errorf("safetensors: %w", err)
	}

	var head [HeaderSize]byte
	if _, err := io.ReadFull(f, head[:]); err != nil {
		return nil, fmt.Errorf("%w: safetensors length: %w", ErrFormat, err)
	}

	var (
		rest = uint64(st.Size() - HeaderSize) //nolint:gosec // ReadFull read 8 bytes
		n    = binary.LittleEndian.Uint64(head[:])
	)

	if n > MaxHeader || n > rest {
		return nil, fmt.Errorf("%w: safetensors header of %d bytes", ErrFormat, n)
	}

	raw := make([]byte, n)
	if _, err := io.ReadFull(f, raw); err != nil {
		return nil, fmt.Errorf("%w: safetensors header: %w", ErrFormat, err)
	}

	base := int64(HeaderSize + n)

	entries, err := ParseSafeHeader(raw, st.Size()-base)
	if err != nil {
		return nil, err
	}

	return &SafeFile{
		f:       f,
		base:    base,
		entries: entries,
		used:    map[string]bool{},
		buf:     nil,
	}, nil
}

// ParseSafeHeader reads the JSON header of a safetensors file whose data has size bytes. Each
// tensor must be inside the data, with the bytes of its shape and data type.
//
// Benchmark: BenchmarkParseSafeHeader.
//
// Revisions:
//   - 2026-12-30 14:46: initial creation
func ParseSafeHeader(raw []byte, size int64) (map[string]SafeEntry, error) {
	var header map[string]json.RawMessage
	if err := json.Unmarshal(raw, &header); err != nil {
		return nil, fmt.Errorf("%w: safetensors header: %w", ErrFormat, err)
	}

	entries := make(map[string]SafeEntry, len(header))

	for name, v := range header {
		if name == KeyMetadata {
			continue
		}

		e, err := ParseSafeEntry(v)
		if err != nil {
			return nil, fmt.Errorf("%w: tensor %s: %w", ErrFormat, name, err)
		}

		if e.start < 0 || e.start > e.end || e.end > size {
			return nil, fmt.Errorf(
				"%w: tensor %s at bytes %d..%d of %d",
				ErrFormat,
				name,
				e.start,
				e.end,
				size,
			)
		}

		if !e.Fits() {
			return nil, fmt.Errorf(
				"%w: tensor %s of shape %v has %d bytes",
				ErrFormat,
				name,
				e.shape,
				e.end-e.start,
			)
		}

		entries[name] = e
	}

	return entries, nil
}

// Fits tells if the bytes of e are those of its shape; true for a data type that is not a
// float type, which the reader does not read.
//
// Revisions:
//   - 2027-01-02 12:56: initial creation (from ParseSafeHeader)
func (e SafeEntry) Fits() bool {
	size, ok := e.dtype.Size()
	if !ok {
		return true
	}

	var (
		n     = Numel(e.shape)
		bytes = e.end - e.start
	)

	// The division cannot overflow, n*size could.
	return n >= 0 && bytes%int64(size) == 0 && bytes/int64(size) == int64(n)
}

// ParseSafeEntry reads the JSON object of one tensor: dtype, shape and data_offsets.
//
// Revisions:
//   - 2026-12-30 14:46: initial creation
func ParseSafeEntry(v json.RawMessage) (SafeEntry, error) {
	var (
		fields  map[string]json.RawMessage
		dtype   string
		shape   []int
		offsets []int64
	)

	err := json.Unmarshal(v, &fields)
	if err == nil {
		err = json.Unmarshal(fields["dtype"], &dtype)
	}

	if err == nil {
		err = json.Unmarshal(fields["shape"], &shape)
	}

	if err == nil {
		err = json.Unmarshal(fields["data_offsets"], &offsets)
	}

	if err != nil || len(offsets) != 2 || slices.ContainsFunc(shape, IsNegative) {
		return SafeEntry{}, fmt.Errorf("bad entry %s (%w)", v, err)
	}

	return SafeEntry{
		dtype: DType(dtype),
		shape: shape,
		start: offsets[0],
		end:   offsets[1],
	}, nil
}

// IsNegative tells if n is less than 0.
//
// Revisions:
//   - 2026-12-30 14:46: initial creation
func IsNegative(n int) bool {
	return n < 0
}

// Close closes the file. A second Close does nothing.
//
// Revisions:
//   - 2026-12-30 14:46: initial creation
func (s *SafeFile) Close() error {
	if s.f == nil {
		return nil
	}

	err := s.f.Close()
	s.f = nil

	if err != nil {
		return fmt.Errorf("safetensors: %w", err)
	}

	return nil
}

// Has tells if the file has the tensor name.
//
// Revisions:
//   - 2026-12-30 14:46: initial creation
func (s *SafeFile) Has(name string) bool {
	_, ok := s.entries[name]

	return ok
}

// ReadTensor writes the values of the tensor name into dst as float32 values: the tensor
// must have the shape shape, and dst its number of values.
//
// Benchmark: BenchmarkConvert.
//
// Revisions:
//   - 2026-12-30 14:46: initial creation
func (s *SafeFile) ReadTensor(name string, shape []int, dst []float32) error {
	if s.f == nil {
		return fmt.Errorf("%w: the safetensors file is closed", ErrOption)
	}

	e, ok := s.entries[name]

	switch {
	case !ok:
		return fmt.Errorf("%w: no tensor %s in the safetensors file", ErrFormat, name)
	case !slices.Equal(e.shape, shape) || len(dst) != Numel(shape):
		return fmt.Errorf(
			"%w: tensor %s has the shape %v, not %v",
			ErrFormat,
			name,
			e.shape,
			shape,
		)
	}

	n := int(e.end - e.start)
	if cap(s.buf) < n {
		s.buf = make([]byte, n)
	}

	raw := s.buf[:n]
	if _, err := s.f.ReadAt(raw, s.base+e.start); err != nil {
		return fmt.Errorf("safetensors: tensor %s: %w", name, err)
	}

	s.used[name] = true

	if err := DecodeFloats(dst, raw, e.dtype); err != nil {
		return fmt.Errorf("tensor %s: %w", name, err)
	}

	return nil
}

// Names gives the names of the tensors of the file.
//
// No benchmark: a copy of the keys, one time.
//
// Revisions:
//   - 2026-12-30 14:46: initial creation
func (s *SafeFile) Names() []string {
	names := make([]string, 0, len(s.entries))
	for n := range s.entries {
		names = append(names, n)
	}

	return names
}

// GPT2Source is the Source of a GPT-2 safetensors file of Hugging Face: the names have no
// "transformer." prefix (some files have it), and the four Conv1D weights are (in, out), so
// Read transposes them; tmp holds such a weight before the transpose.
//
// Revisions:
//   - 2026-12-30 14:46: initial creation
type GPT2Source struct {
	file *SafeFile
	tmp  []float32
}

// The Go names of the Conv1D weights of Hugging Face, which nanoGPT transposes.
//
// Revisions:
//   - 2026-12-30 14:46: initial creation
const (
	Conv1DWeights = NameQkvWeight + " " + NameProjWeight + " " + NameFcWeight + " " +
		NameMlpProj
)

// NewGPT2Source gives the Source of the GPT-2 file f.
//
// Revisions:
//   - 2026-12-30 14:46: initial creation
func NewGPT2Source(f *SafeFile) *GPT2Source {
	return &GPT2Source{file: f, tmp: nil}
}

// Read writes the tensor name (a nanoGPT name) into dst: the file name without
// "transformer.", if the file has no name with it; a Conv1D weight transposed.
//
// Benchmark: BenchmarkConvert.
//
// Revisions:
//   - 2026-12-30 14:46: initial creation
func (g *GPT2Source) Read(name string, shape []int, dst []float32) error {
	file := name
	if !g.file.Has(name) {
		file = strings.TrimPrefix(name, PrefixModel)
	}

	if !IsConv1D(name) {
		return g.file.ReadTensor(file, shape, dst)
	}

	if cap(g.tmp) < len(dst) {
		g.tmp = make([]float32, len(dst))
	}

	var (
		tmp  = g.tmp[:len(dst)]
		rows = shape[1]
		cols = shape[0]
	)

	if err := g.file.ReadTensor(file, []int{rows, cols}, tmp); err != nil {
		return err
	}

	Transpose(dst, tmp, rows, cols)

	return nil
}

// Extra gives the tensors of the file that no Read took, without lm_head.weight and the
// masks.
//
// Revisions:
//   - 2026-12-30 14:46: initial creation
func (g *GPT2Source) Extra() []string {
	return SortedExtra(g.file.Names(), g.file.used)
}

// IsConv1D tells if the nanoGPT name is one of the four Conv1D weights of Hugging Face.
//
// Revisions:
//   - 2026-12-30 14:46: initial creation
func IsConv1D(name string) bool {
	for w := range strings.FieldsSeq(Conv1DWeights) {
		if strings.HasSuffix(name, "."+w) {
			return true
		}
	}

	return false
}
