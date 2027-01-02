package internal

// Open and the read functions: the header, the keys and the tensor list. The data of a
// tensor is read only when ReadTensor asks for it.

import (
	"bufio"
	"encoding/binary"
	"fmt"
	"io"
	"math"
	"os"
	"reflect"
	"slices"
)

// AlignmentKey is the key of the alignment of the tensor data.
//
// Revisions:
//   - 2026-12-19 00:19: initial creation
const (
	AlignmentKey = "general.alignment"
)

// MaxString is the longest string that Open reads (1 GiB), so that a damaged file cannot
// ask for too much memory.
//
// Revisions:
//   - 2026-12-19 00:19: initial creation
const (
	MaxString = 1 << 30
)

// LengthBytes is the size of the length before a string. ReadBuffer is the size of the buffer
// for the header.
//
// Revisions:
//   - 2026-12-21 06:37: initial creation
const (
	LengthBytes = 8
	ReadBuffer  = 1 << 16
)

// File is an open GGUF file: its keys and its tensor list.
//
// Revisions:
//   - 2026-12-19 00:19: initial creation
//   - 2026-12-21 21:09: read and write GGUF files with several cores
type File struct {
	f        *os.File
	version  uint32
	keys     []KeyValue
	index    map[string]int
	tensors  []Tensor
	byName   map[string]int
	dataAt   uint64
	size     uint64
	alignTo  uint64
	position uint64
	threads  int
}

// KeyValue is one key of the file and its value: uint8 ... float64, bool, string, a slice of
// one of these types, or []any for an array of arrays.
//
// Revisions:
//   - 2026-12-19 00:19: initial creation
type KeyValue struct {
	key   string
	value any
}

// Tensor is the name, the size, the type and the place of one tensor in the file.
//
// Revisions:
//   - 2026-12-19 00:19: initial creation
type Tensor struct {
	name   string
	dims   []uint64
	typ    Type
	offset uint64
}

// Reader reads the values of the header and counts the bytes; depth is the number of arrays
// around the value.
//
// Revisions:
//   - 2026-12-19 00:19: initial creation
//   - 2027-01-02 12:56: the depth of the arrays
type Reader struct {
	r     *bufio.Reader
	file  *File
	depth int
}

// Open opens a GGUF file and reads its keys and its tensor list.
//
// Revisions:
//   - 2026-12-19 00:19: initial creation
func Open(path string) (*File, error) {
	f, err := os.Open(path)
	if err != nil {
		return nil, fmt.Errorf("open the GGUF file: %w", err)
	}

	g, err := ReadHeader(f)
	if err != nil {
		_ = f.Close()

		return nil, fmt.Errorf("%s: %w", path, err)
	}

	return g, nil
}

// ReadHeader reads the header, the keys and the tensor list of the open file f.
//
// Revisions:
//   - 2026-12-19 00:19: initial creation
//   - 2026-12-19 10:31: quantized matrices, Q1_0, SWAR decoders, var blocks
//   - 2026-12-21 06:37: read and write the vocabulary of GGUF files faster
//   - 2026-12-21 21:09: read and write GGUF files with several cores
func ReadHeader(f *os.File) (*File, error) {
	st, err := f.Stat()
	if err != nil {
		return nil, fmt.Errorf("read the GGUF file: %w", err)
	}

	var (
		g = &File{
			f:        f,
			version:  0,
			keys:     nil,
			index:    map[string]int{},
			tensors:  nil,
			byName:   map[string]int{},
			dataAt:   0,
			size:     uint64(st.Size()), //nolint:gosec // a file size is not negative
			alignTo:  DefaultAlignment,
			position: 0,
			threads:  ThreadCount(0),
		}
		r = &Reader{r: bufio.NewReaderSize(f, ReadBuffer), file: g, depth: 0}
	)

	nTensors, nKeys, err := r.Start()
	if err != nil {
		return nil, err
	}

	if err := r.Keys(nKeys); err != nil {
		return nil, err
	}

	if err := r.Tensors(nTensors); err != nil {
		return nil, err
	}

	g.dataAt = Align(g.position, g.alignTo)

	return g, CheckTensors(g)
}

// Start reads the magic, the version and the two counts.
//
// Revisions:
//   - 2026-12-19 00:19: initial creation
func (r *Reader) Start() (uint64, uint64, error) {
	magic, err := ReadNumber[uint32](r)
	if err != nil || magic != Magic {
		return 0, 0, ErrFormat
	}

	if r.file.version, err = ReadNumber[uint32](r); err != nil {
		return 0, 0, err
	}

	if r.file.version < MinVersion || r.file.version > Version {
		return 0, 0, fmt.Errorf("%w: version %d", ErrFormat, r.file.version)
	}

	nTensors, err := ReadNumber[uint64](r)
	if err != nil {
		return 0, 0, err
	}

	nKeys, err := ReadNumber[uint64](r)

	return nTensors, nKeys, err
}

// Keys reads n keys and their values.
//
// Benchmark: BenchmarkOpen.
//
// Revisions:
//   - 2026-12-19 00:19: initial creation
//   - 2026-12-19 21:41: a benchmark for each function, convention check
func (r *Reader) Keys(n uint64) error {
	for range n {
		key, err := r.String()
		if err != nil {
			return err
		}

		vt, err := ReadNumber[uint32](r)
		if err != nil {
			return err
		}

		value, err := r.Value(ValueType(vt))
		if err != nil {
			return fmt.Errorf("key %s: %w", key, err)
		}

		r.file.index[key] = len(r.file.keys)
		r.file.keys = append(r.file.keys, KeyValue{key: key, value: value})
	}

	if v, ok := r.file.Uint(AlignmentKey); ok {
		if v == 0 || v&(v-1) != 0 {
			return fmt.Errorf("%w: alignment %d", ErrFormat, v)
		}

		r.file.alignTo = v
	}

	return nil
}

// Tensors reads the list of n tensors.
//
// Benchmark: BenchmarkOpen.
//
// Revisions:
//   - 2026-12-19 00:19: initial creation
//   - 2026-12-19 21:41: a benchmark for each function, convention check
func (r *Reader) Tensors(n uint64) error {
	for range n {
		t, err := r.Tensor()
		if err != nil {
			return err
		}

		if _, dup := r.file.byName[t.name]; dup {
			return fmt.Errorf("%w: tensor %s twice", ErrFormat, t.name)
		}

		r.file.byName[t.name] = len(r.file.tensors)
		r.file.tensors = append(r.file.tensors, t)
	}

	return nil
}

// Tensor reads the name, the size, the type and the offset of one tensor.
//
// Benchmark: BenchmarkOpen.
//
// Revisions:
//   - 2026-12-19 00:19: initial creation
//   - 2026-12-19 21:41: a benchmark for each function, convention check
func (r *Reader) Tensor() (Tensor, error) {
	var t Tensor

	name, err := r.String()
	if err != nil {
		return t, err
	}

	nDims, err := ReadNumber[uint32](r)
	if err != nil {
		return t, err
	}

	if nDims == 0 || nDims > MaxDims {
		return t, fmt.Errorf("%w: tensor %s has %d dimensions", ErrFormat, name, nDims)
	}

	t.name, t.dims = name, make([]uint64, nDims)

	for i := range t.dims {
		if t.dims[i], err = ReadNumber[uint64](r); err != nil {
			return t, err
		}
	}

	typ, err := ReadNumber[uint32](r)
	if err != nil {
		return t, err
	}

	t.typ = Type(typ)
	t.offset, err = ReadNumber[uint64](r)

	return t, err
}

// CheckTensors makes sure that the data of each tensor is in the file and has a known type.
//
// Benchmark: BenchmarkOpen.
//
// Revisions:
//   - 2026-12-19 00:19: initial creation
//   - 2026-12-19 21:41: a benchmark for each function, convention check
//   - 2027-01-02 12:56: a sum that cannot overflow
func CheckTensors(g *File) error {
	rest := g.size - min(g.dataAt, g.size) // the bytes of the data

	for _, t := range g.tensors {
		n, ok := t.Elements()
		if !ok {
			return fmt.Errorf("%w: tensor %s is too large", ErrFormat, t.name)
		}

		if _, known := TypeInfos()[t.typ]; !known {
			continue // ReadTensor gives the error, if the tensor is used
		}

		size, err := RowBytes(t.typ, n)
		if err != nil {
			return fmt.Errorf("tensor %s: %w", t.name, err)
		}

		bytes := uint64(size) //nolint:gosec // size >= 0
		if g.dataAt > g.size || t.offset%g.alignTo != 0 || t.offset > rest ||
			bytes > rest-t.offset {
			return fmt.Errorf("%w: tensor %s is not in the file", ErrFormat, t.name)
		}
	}

	return nil
}

// ReadNumber reads one little-endian number of type T.
//
// Revisions:
//   - 2026-12-19 00:19: initial creation
func ReadNumber[T uint8 | int8 | uint16 | int16 | uint32 | int32 | uint64 | int64 |
	float32 | float64](r *Reader) (T, error) {
	var v T

	if err := binary.Read(r.r, binary.LittleEndian, &v); err != nil {
		return v, fmt.Errorf("%w: %w", ErrFormat, err)
	}

	r.file.position += uint64(binary.Size(v)) //nolint:gosec // 1 to 8

	return v, nil
}

// String reads a string: a uint64 length and the bytes.
//
// Revisions:
//   - 2026-12-19 00:19: initial creation
//   - 2026-12-21 06:37: read and write the vocabulary of GGUF files faster
func (r *Reader) String() (string, error) {
	b, err := r.AppendString(nil)

	return string(b), err
}

// AppendString reads a string and adds its bytes to buf.
//
// Revisions:
//   - 2026-12-21 06:37: initial creation
func (r *Reader) AppendString(buf []byte) ([]byte, error) {
	head, err := r.r.Peek(LengthBytes)
	if err != nil {
		return nil, fmt.Errorf("%w: %w", ErrFormat, err)
	}

	n := binary.LittleEndian.Uint64(head)
	_, _ = r.r.Discard(LengthBytes) // Peek has these bytes
	r.file.position += LengthBytes

	if n > MaxString || n > r.Rest() {
		return nil, fmt.Errorf("%w: string of %d bytes", ErrFormat, n)
	}

	var (
		at  = len(buf)
		end = at + int(n)
	)

	buf = slices.Grow(buf, int(n))[:end]
	if _, err := io.ReadFull(r.r, buf[at:]); err != nil {
		return nil, fmt.Errorf("%w: %w", ErrFormat, err)
	}

	r.file.position += n

	return buf, nil
}

// Rest gives the number of bytes of the file after the position.
//
// Revisions:
//   - 2026-12-21 06:37: initial creation
func (r *Reader) Rest() uint64 {
	return r.file.size - min(r.file.position, r.file.size)
}

// Value reads one value of type vt.
//
// Revisions:
//   - 2026-12-19 00:19: initial creation
func (r *Reader) Value(vt ValueType) (any, error) {
	if vt == ValueString {
		return r.String()
	}

	if vt == ValueArray {
		return r.Array()
	}

	if vt == ValueBool {
		b, err := ReadNumber[uint8](r)

		return b != 0, err
	}

	return r.Number(vt)
}

// Number reads one number of type vt.
//
// Revisions:
//   - 2026-12-19 00:19: initial creation
func (r *Reader) Number(vt ValueType) (any, error) {
	read := map[ValueType]func(*Reader) (any, error){
		ValueUint8:   ReadAny[uint8],
		ValueInt8:    ReadAny[int8],
		ValueUint16:  ReadAny[uint16],
		ValueInt16:   ReadAny[int16],
		ValueUint32:  ReadAny[uint32],
		ValueInt32:   ReadAny[int32],
		ValueFloat32: ReadAny[float32],
		ValueUint64:  ReadAny[uint64],
		ValueInt64:   ReadAny[int64],
		ValueFloat64: ReadAny[float64],
	}[vt]

	if read == nil {
		return nil, fmt.Errorf("%w: %d", ErrValue, vt)
	}

	return read(r)
}

// ReadAny reads one number of type T and gives it as any.
//
// Revisions:
//   - 2026-12-19 00:19: initial creation
func ReadAny[T uint8 | int8 | uint16 | int16 | uint32 | int32 | uint64 | int64 |
	float32 | float64](r *Reader) (any, error) {
	return ReadNumber[T](r)
}

// Array reads an array: a slice of the element type, or []any for an array of arrays.
//
// Revisions:
//   - 2026-12-19 00:19: initial creation
//   - 2026-12-21 06:37: read and write the vocabulary of GGUF files faster
//   - 2027-01-02 12:56: at most MaxArrayDepth arrays of arrays
func (r *Reader) Array() (any, error) {
	if r.depth == MaxArrayDepth {
		return nil, fmt.Errorf("%w: more than %d arrays of arrays", ErrFormat,
			MaxArrayDepth)
	}

	r.depth++

	defer func() {
		r.depth--
	}()

	vt, err := ReadNumber[uint32](r)
	if err != nil {
		return nil, err
	}

	n, err := ReadNumber[uint64](r)
	if err != nil {
		return nil, err
	}

	if n > r.Rest() { // each value has at least one byte
		return nil, fmt.Errorf("%w: array of %d values", ErrFormat, n)
	}

	if read, ok := SliceReaders()[ValueType(vt)]; ok {
		return read(r, n)
	}

	return ReadSlice(r, n, func(r *Reader) (any, error) {
		return r.Value(ValueType(vt))
	})
}

// SliceReaders gives the readers of the arrays that become a typed slice: the strings
// and the numbers that the tokenizer keys use.
//
// Revisions:
//   - 2026-12-19 00:19: initial creation
//   - 2026-12-21 06:37: read and write the vocabulary of GGUF files faster
func SliceReaders() map[ValueType]func(*Reader, uint64) (any, error) {
	return map[ValueType]func(*Reader, uint64) (any, error){
		ValueString: func(r *Reader, n uint64) (any, error) {
			return r.Strings(n)
		},
		ValueUint8: func(r *Reader, n uint64) (any, error) {
			return ReadNumbers[uint8](r, n)
		},
		ValueInt32: func(r *Reader, n uint64) (any, error) {
			return ReadNumbers[int32](r, n)
		},
		ValueUint32: func(r *Reader, n uint64) (any, error) {
			return ReadNumbers[uint32](r, n)
		},
		ValueFloat32: func(r *Reader, n uint64) (any, error) {
			return ReadNumbers[float32](r, n)
		},
	}
}

// Strings reads n strings. They are parts of one string.
//
// Benchmark: BenchmarkOpen.
//
// Revisions:
//   - 2026-12-21 06:37: initial creation
func (r *Reader) Strings(n uint64) ([]string, error) {
	if n > r.Rest()/LengthBytes {
		return nil, fmt.Errorf("%w: array of %d strings", ErrFormat, n)
	}

	var (
		count = int(n) //nolint:gosec // less than the file size
		list  = NewTextList(count)
		err   error
	)

	for range n {
		if list.buf, err = r.AppendString(list.buf); err != nil {
			return nil, err
		}

		list.End()
	}

	return list.Strings(), nil
}

// ReadNumbers reads n little-endian numbers of type T.
//
// Revisions:
//   - 2026-12-21 06:37: initial creation
func ReadNumbers[T uint8 | int32 | uint32 | float32](r *Reader, n uint64) ([]T, error) {
	var zero T

	size := uint64(binary.Size(zero)) //nolint:gosec // 1 or 4
	if n > r.Rest()/size {
		return nil, fmt.Errorf("%w: array of %d numbers", ErrFormat, n)
	}

	out := make([]T, n)
	if err := binary.Read(r.r, binary.LittleEndian, out); err != nil {
		return nil, fmt.Errorf("%w: %w", ErrFormat, err)
	}

	r.file.position += n * size

	return out, nil
}

// ReadSlice reads n values with read.
//
// Benchmark: BenchmarkOpen.
//
// Revisions:
//   - 2026-12-19 00:19: initial creation
//   - 2026-12-19 21:41: a benchmark for each function, convention check
//   - 2027-01-02 12:56: a first capacity of at most FirstItems
func ReadSlice[T any](r *Reader, n uint64, read func(*Reader) (T, error)) ([]T, error) {
	out := make([]T, 0, min(n, FirstItems))

	for range n {
		v, err := read(r)
		if err != nil {
			return nil, err
		}

		out = append(out, v)
	}

	return out, nil
}

// Close closes the file. A second Close and Close of a nil File give nil; after Close the
// keys and the tensor list stay, and reading tensor data gives os.ErrClosed.
//
// Revisions:
//   - 2026-12-19 00:19: initial creation
//   - 2026-12-29 09:00: more than one time; os.ErrClosed after it
func (g *File) Close() error {
	if g == nil || g.f == nil {
		return nil
	}

	f := g.f
	g.f = nil

	if err := f.Close(); err != nil {
		return fmt.Errorf("close the GGUF file: %w", err)
	}

	return nil
}

// Version gives the version of the file format.
//
// Revisions:
//   - 2026-12-19 00:19: initial creation
func (g *File) Version() int {
	return int(g.version)
}

// Keys gives the names of the keys in the order of the file.
//
// No benchmark: a list of the key names for `gguf --show`.
//
// Revisions:
//   - 2026-12-19 00:19: initial creation
//   - 2026-12-19 21:41: a benchmark for each function, convention check
func (g *File) Keys() []string {
	names := make([]string, len(g.keys))
	for i, kv := range g.keys {
		names[i] = kv.key
	}

	return names
}

// Value gives the value of a key; a slice is a copy (CloneValue), so that a change of it
// does not change the file.
//
// Revisions:
//   - 2026-12-19 00:19: initial creation
//   - 2026-12-29 09:00: a copy of a slice
func (g *File) Value(key string) (any, bool) {
	v, ok := ValueOf(g, key)

	return CloneValue(v), ok
}

// ValueOf is Value without the copy, for the code of this package (the vocabulary).
//
// Revisions:
//   - 2026-12-29 09:00: initial creation (from Value)
func ValueOf(g *File, key string) (any, bool) {
	i, ok := g.index[key]
	if !ok {
		return nil, false
	}

	return g.keys[i].value, true
}

// CloneValue gives a copy of a slice value (also of the slices in an []any), and v itself
// for the other values.
//
// No benchmark: one key value of the public Value; the package reads with ValueOf.
//
// Revisions:
//   - 2026-12-29 09:00: initial creation
func CloneValue(v any) any {
	rv := reflect.ValueOf(v)
	if rv.Kind() != reflect.Slice {
		return v
	}

	out := reflect.MakeSlice(rv.Type(), rv.Len(), rv.Len())
	reflect.Copy(out, rv)

	if list, ok := reflect.TypeAssert[[]any](out); ok {
		for i, e := range list {
			list[i] = CloneValue(e)
		}
	}

	return out.Interface()
}

// String gives the value of a key of type string.
//
// Revisions:
//   - 2026-12-19 00:19: initial creation
func (g *File) String(key string) (string, bool) {
	v, _ := ValueOf(g, key)
	s, ok := v.(string)

	return s, ok
}

// Uint gives the value of a key of an integer type that is not negative.
//
// Revisions:
//   - 2026-12-19 00:19: initial creation
func (g *File) Uint(key string) (uint64, bool) {
	v, _ := ValueOf(g, key)

	switch x := v.(type) {
	case uint8:
		return uint64(x), true
	case uint16:
		return uint64(x), true
	case uint32:
		return uint64(x), true
	case uint64:
		return x, true
	case int8, int16, int32, int64:
		return SignedUint(x)
	default:
		return 0, false
	}
}

// SignedUint gives a signed integer as uint64, if it is not negative.
//
// Revisions:
//   - 2026-12-19 00:19: initial creation
func SignedUint(v any) (uint64, bool) {
	var x int64

	switch s := v.(type) {
	case int8:
		x = int64(s)
	case int16:
		x = int64(s)
	case int32:
		x = int64(s)
	case int64:
		x = s
	}

	if x < 0 {
		return 0, false
	}

	return uint64(x), true
}

// Float gives the value of a key of type float32 or float64.
//
// Revisions:
//   - 2026-12-19 00:19: initial creation
func (g *File) Float(key string) (float64, bool) {
	v, _ := ValueOf(g, key)

	switch x := v.(type) {
	case float32:
		return float64(x), true
	case float64:
		return x, true
	default:
		return 0, false
	}
}

// Strings gives a copy of the value of a key that is an array of strings.
//
// Revisions:
//   - 2026-12-19 00:19: initial creation
//   - 2026-12-29 09:00: a copy
func (g *File) Strings(key string) ([]string, bool) {
	s, ok := StringsOf(g, key)

	return slices.Clone(s), ok
}

// StringsOf is Strings without the copy, for the code of this package (the vocabulary).
//
// Revisions:
//   - 2026-12-29 09:00: initial creation (from Strings)
func StringsOf(g *File, key string) ([]string, bool) {
	v, _ := ValueOf(g, key)
	s, ok := v.([]string)

	return s, ok
}

// Tensors gives a copy of the list of the tensors, in the order of the file.
//
// Revisions:
//   - 2026-12-19 00:19: initial creation
//   - 2026-12-29 09:00: a copy
func (g *File) Tensors() []Tensor {
	return slices.Clone(g.tensors)
}

// Tensor gives the tensor with a name.
//
// Revisions:
//   - 2026-12-19 00:19: initial creation
func (g *File) Tensor(name string) (Tensor, bool) {
	i, ok := g.byName[name]
	if !ok {
		var none Tensor

		return none, false
	}

	return g.tensors[i], true
}

// ReadTensor reads the data of a tensor and changes it into float32 values.
//
// Revisions:
//   - 2026-12-19 00:19: initial creation
//   - 2026-12-21 21:09: convert the weights of GGUF files faster
//   - 2026-12-21 21:09: read and write GGUF files with several cores
func (g *File) ReadTensor(name string) ([]float32, error) {
	t, ok := g.Tensor(name)
	if !ok {
		return nil, fmt.Errorf("%w: tensor %s", ErrMissing, name)
	}

	n, _ := t.Elements()

	// The size of a tensor of a known type is less than the file size (CheckTensors).
	if _, err := RowBytes(t.typ, n); err != nil {
		return nil, fmt.Errorf("tensor %s: %w", name, err)
	}

	x := make([]float32, n)
	if err := g.ReadInto(name, x); err != nil {
		return nil, err
	}

	return x, nil
}

// ReadInto reads the data of a tensor as float32 values into x, which must have the size of
// the tensor.
//
// Revisions:
//   - 2026-12-21 21:09: initial creation
//   - 2026-12-21 21:09: read and write GGUF files with several cores
func (g *File) ReadInto(name string, x []float32) error {
	t, ok := g.Tensor(name)
	if !ok {
		return fmt.Errorf("%w: tensor %s", ErrMissing, name)
	}

	if n, _ := t.Elements(); n != len(x) {
		return fmt.Errorf(
			"%w: tensor %s has %d values, not %d",
			ErrFormat,
			name,
			n,
			len(x),
		)
	}

	return ReadParts(g, t, func(raw []byte, start, end int) error {
		return DecodeInto(t.typ, raw, x[start:end])
	})
}

// SetThreads sets the number of goroutines that read and convert a tensor; less than 1 gives
// one for each CPU, as Open does.
//
// Revisions:
//   - 2026-12-21 21:09: initial creation
func (g *File) SetThreads(n int) {
	g.threads = ThreadCount(n)
}

// ReadParts reads the data of a tensor in parts, with the goroutines of g, and calls fn with
// the raw bytes of the values start..end-1. fn must not keep raw. It gives os.ErrClosed
// after Close.
//
// Revisions:
//   - 2026-12-21 21:09: initial creation
//   - 2026-12-29 09:00: a function, not a method (not public API); os.ErrClosed
func ReadParts(g *File, t Tensor, fn func(raw []byte, start, end int) error) error {
	if g.f == nil {
		return fmt.Errorf("tensor %s: %w", t.name, os.ErrClosed)
	}

	n, _ := t.Elements()
	if _, err := RowBytes(t.typ, n); err != nil {
		return fmt.Errorf("tensor %s: %w", t.name, err)
	}

	var (
		info = TypeInfos()[t.typ]
		data = int64(g.dataAt + t.offset) //nolint:gosec // CheckTensors: in the file
		bufs = make([][]byte, g.threads)
	)

	return RunParts(g.threads, n, func(worker, start, end int) error {
		from, to := info.Bytes(start), info.Bytes(end)

		if cap(bufs[worker]) < to-from {
			bufs[worker] = make([]byte, to-from)
		}

		raw := bufs[worker][:to-from]
		if _, err := g.f.ReadAt(raw, data+int64(from)); err != nil {
			return fmt.Errorf("read the tensor %s: %w", t.name, err)
		}

		if err := fn(raw, start, end); err != nil {
			return fmt.Errorf("tensor %s: %w", t.name, err)
		}

		return nil
	})
}

// RawTensor gives a tensor and the bytes of its data, as they are in the file; os.ErrClosed
// after Close.
//
// Revisions:
//   - 2026-12-19 00:19: initial creation
//   - 2026-12-19 10:31: quantized matrices, Q1_0, SWAR decoders, var blocks
//   - 2026-12-29 09:00: os.ErrClosed after Close
func (g *File) RawTensor(name string) (Tensor, []byte, error) {
	t, ok := g.Tensor(name)
	if !ok {
		return t, nil, fmt.Errorf("%w: tensor %s", ErrMissing, name)
	}

	if g.f == nil {
		return t, nil, fmt.Errorf("tensor %s: %w", name, os.ErrClosed)
	}

	n, _ := t.Elements()

	size, err := RowBytes(t.typ, n)
	if err != nil {
		return t, nil, fmt.Errorf("tensor %s: %w", name, err)
	}

	var (
		raw = make([]byte, size)
		at  = int64(g.dataAt + t.offset) //nolint:gosec // CheckTensors: in the file
	)

	if _, err := g.f.ReadAt(raw, at); err != nil {
		return t, nil, fmt.Errorf("read the tensor %s: %w", name, err)
	}

	return t, raw, nil
}

// Name gives the name of the tensor.
//
// Revisions:
//   - 2026-12-19 00:19: initial creation
func (t Tensor) Name() string {
	return t.name
}

// Dims gives the size of each dimension; the first dimension changes fastest (ne of ggml).
//
// Benchmark: BenchmarkLoad.
//
// Revisions:
//   - 2026-12-19 00:19: initial creation
//   - 2026-12-19 21:41: a benchmark for each function, convention check
func (t Tensor) Dims() []int {
	dims := make([]int, len(t.dims))
	for i, d := range t.dims {
		dims[i] = int(d) //nolint:gosec // checked by CheckTensors
	}

	return dims
}

// Type gives the type of the values.
//
// Revisions:
//   - 2026-12-19 00:19: initial creation
func (t Tensor) Type() Type {
	return t.typ
}

// Elements gives the number of values; false if the number does not fit in an int.
//
// Benchmark: BenchmarkLoad.
//
// Revisions:
//   - 2026-12-19 00:19: initial creation
//   - 2026-12-19 21:41: a benchmark for each function, convention check
func (t Tensor) Elements() (int, bool) {
	n := uint64(1)

	for _, d := range t.dims {
		if d != 0 && n > math.MaxInt/d {
			return 0, false
		}

		n *= d
	}

	return int(n), true
}
