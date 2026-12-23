package internal

// Builder collects keys and tensors, then Write writes the GGUF file.

import (
	"bufio"
	"encoding/binary"
	"fmt"
	"io"
	"os"
	"path/filepath"
	"reflect"
)

// FileMode is the mode of a new GGUF file.
//
// Revisions:
//   - 2026-12-19 00:19: initial creation
const (
	FileMode = 0o644
)

// Builder is a GGUF file in memory: the keys in the order of Set, and the tensors in the
// order of AddTensor.
//
// Revisions:
//   - 2026-12-19 00:19: initial creation
//   - 2026-12-21 21:09: read and write GGUF files with several cores
type Builder struct {
	keys    []KeyValue
	index   map[string]int
	tensors []OutTensor
	threads int
}

// OutTensor is a tensor for Write: the name, the sizes, the type, the values and the number of
// bytes in the file. Write changes the values into the type.
//
// Revisions:
//   - 2026-12-19 00:19: initial creation
//   - 2026-12-21 21:09: read and write GGUF files with several cores
type OutTensor struct {
	name string
	dims []uint64
	typ  Type
	x    []float32
	size int
}

// WindowParts is the number of parts for each goroutine that the writer converts before it
// writes them.
//
// Revisions:
//   - 2026-12-21 21:09: initial creation
const (
	WindowParts = 4
)

// Writer writes the values of the file and counts the bytes. threads is the number of
// goroutines that convert the tensors; buf has the bytes of the parts of a tensor.
//
// Revisions:
//   - 2026-12-19 00:19: initial creation
//   - 2026-12-21 21:09: read and write GGUF files with several cores
type Writer struct {
	w       *bufio.Writer
	n       uint64
	err     error
	threads int
	buf     []byte
}

// NewBuilder gives an empty GGUF file.
//
// Revisions:
//   - 2026-12-19 00:19: initial creation
//   - 2026-12-21 21:09: read and write GGUF files with several cores
func NewBuilder() *Builder {
	return &Builder{
		keys:    nil,
		index:   map[string]int{},
		tensors: nil,
		threads: ThreadCount(0),
	}
}

// SetThreads sets the number of goroutines that convert the tensors; less than 1 gives one for
// each CPU, as NewBuilder does.
//
// Revisions:
//   - 2026-12-21 21:09: initial creation
func (b *Builder) SetThreads(n int) {
	b.threads = ThreadCount(n)
}

// Set sets a key. The value must be a type that Open gives: uint8 ... float64, bool,
// string, or a slice of one of them. A second Set of the same key changes its value.
//
// Revisions:
//   - 2026-12-19 00:19: initial creation
func (b *Builder) Set(key string, value any) {
	if i, ok := b.index[key]; ok {
		b.keys[i].value = value

		return
	}

	b.index[key] = len(b.keys)
	b.keys = append(b.keys, KeyValue{key: key, value: value})
}

// AddTensor adds a tensor with the sizes dims (the first dimension changes fastest) and the
// values x, written as type t. x must not change before Write.
//
// Benchmark: BenchmarkExport.
//
// Revisions:
//   - 2026-12-19 00:19: initial creation
//   - 2026-12-19 10:31: quantized matrices, Q1_0, SWAR decoders, var blocks
//   - 2026-12-19 21:41: a benchmark for each function, convention check
//   - 2026-12-21 21:09: read and write GGUF files with several cores
func (b *Builder) AddTensor(name string, dims []int, t Type, x []float32) error {
	var (
		n  = 1
		ds = make([]uint64, len(dims))
	)

	for i, d := range dims {
		n *= d
		ds[i] = uint64(d) //nolint:gosec // a size is not negative
	}

	if n != len(x) || len(dims) == 0 || len(dims) > MaxDims {
		return fmt.Errorf("%w: tensor %s: %d values for the sizes %v", ErrFormat, name,
			len(x), dims)
	}

	size, err := OutBytes(t, n)
	if err != nil {
		return fmt.Errorf("tensor %s: %w", name, err)
	}

	b.tensors = append(b.tensors, OutTensor{name: name, dims: ds, typ: t, x: x, size: size})

	return nil
}

// Write writes the file to path: first to a temporary file in the same folder, then it
// renames the file.
//
// Revisions:
//   - 2026-12-19 00:19: initial creation
func (b *Builder) Write(path string) error {
	tmp, err := os.CreateTemp(filepath.Dir(path), filepath.Base(path)+".tmp*")
	if err != nil {
		return fmt.Errorf("write the GGUF file: %w", err)
	}

	defer func() {
		_ = os.Remove(tmp.Name())
	}()

	if err := b.Encode(tmp); err != nil {
		_ = tmp.Close()

		return err
	}

	if err := tmp.Close(); err != nil {
		return fmt.Errorf("write the GGUF file: %w", err)
	}

	if err := os.Chmod(tmp.Name(), FileMode); err != nil {
		return fmt.Errorf("write the GGUF file: %w", err)
	}

	if err := os.Rename(tmp.Name(), path); err != nil {
		return fmt.Errorf("write the GGUF file: %w", err)
	}

	return nil
}

// Encode writes the file to out.
//
// Revisions:
//   - 2026-12-19 00:19: initial creation
//   - 2026-12-19 10:31: quantized matrices, Q1_0, SWAR decoders, var blocks
//   - 2026-12-21 21:09: read and write GGUF files with several cores
func (b *Builder) Encode(out io.Writer) error {
	var (
		w     = NewWriter(out, b.threads)
		align = b.Alignment()
	)

	w.Put(uint32(Magic), uint32(Version), uint64(len(b.tensors)), uint64(len(b.keys)))

	for _, kv := range b.keys {
		w.String(kv.key)

		if err := w.Value(kv.value); err != nil {
			return fmt.Errorf("key %s: %w", kv.key, err)
		}
	}

	offset := uint64(0)

	for _, t := range b.tensors {
		w.String(t.name)
		w.Put(uint32(len(t.dims))) //nolint:gosec // at most MaxDims
		w.Put(t.dims)
		w.Put(uint32(t.typ), offset)
		offset = Align(offset+uint64(t.size), align) //nolint:gosec // not negative
	}

	w.Pad(align)

	for _, t := range b.tensors {
		w.Tensor(&t)
		w.Pad(align)
	}

	if w.err == nil {
		w.err = w.w.Flush()
	}

	if w.err != nil {
		return fmt.Errorf("write the GGUF file: %w", w.err)
	}

	return nil
}

// Alignment gives the value of general.alignment, or DefaultAlignment.
//
// Revisions:
//   - 2026-12-19 00:19: initial creation
func (b *Builder) Alignment() uint64 {
	if i, ok := b.index[AlignmentKey]; ok {
		if v, ok := b.keys[i].value.(uint32); ok && v != 0 && v&(v-1) == 0 {
			return uint64(v)
		}
	}

	return DefaultAlignment
}

// NewWriter gives a writer to out that converts the tensors with threads goroutines.
//
// Revisions:
//   - 2026-12-21 21:09: initial creation
func NewWriter(out io.Writer, threads int) *Writer {
	return &Writer{w: bufio.NewWriter(out), n: 0, err: nil, threads: threads, buf: nil}
}

// Tensor writes the values of a tensor as its type: the goroutines convert a window of some
// parts, then the window goes to the file.
//
// Benchmark: BenchmarkEncodeFile, BenchmarkThreads.
//
// Revisions:
//   - 2026-12-21 21:09: initial creation
func (w *Writer) Tensor(t *OutTensor) {
	var (
		info   = TypeInfos()[t.typ]
		window = w.threads * WindowParts * PartValues
	)

	for at := 0; at < len(t.x) && w.err == nil; at += window {
		var (
			x    = t.x[at:min(at+window, len(t.x))]
			size = info.Bytes(len(x))
		)

		if cap(w.buf) < size {
			w.buf = make([]byte, size)
		}

		out := w.buf[:size]

		_ = RunParts(w.threads, len(x), func(_, start, end int) error {
			EncodeInto(t.typ, x[start:end], out[info.Bytes(start):info.Bytes(end)])

			return nil // the encoders have no errors
		})

		w.Put(out)
	}
}

// Put writes fixed-size values (numbers, or slices of numbers) in little-endian order. It
// writes bytes as they are: binary.Write makes a copy, which is large for a tensor.
//
// Benchmark: BenchmarkEncodeFile.
//
// Revisions:
//   - 2026-12-19 00:19: initial creation
//   - 2026-12-19 21:41: a benchmark for each function, convention check
//   - 2026-12-21 06:37: read and write the vocabulary of GGUF files faster
func (w *Writer) Put(values ...any) {
	for _, v := range values {
		if w.err != nil {
			return
		}

		if raw, ok := v.([]byte); ok {
			_, w.err = w.w.Write(raw)
		} else {
			w.err = binary.Write(w.w, binary.LittleEndian, v)
		}

		w.n += uint64(binary.Size(v)) //nolint:gosec // not negative
	}
}

// String writes a string: a uint64 length and the bytes.
//
// Revisions:
//   - 2026-12-19 00:19: initial creation
//   - 2026-12-21 06:37: read and write the vocabulary of GGUF files faster
func (w *Writer) String(s string) {
	if w.err != nil {
		return
	}

	// An error of a bufio.Writer stays: the next write gives it again.
	head := binary.LittleEndian.AppendUint64(w.w.AvailableBuffer(), uint64(len(s)))
	_, _ = w.w.Write(head)
	_, w.err = w.w.WriteString(s)
	w.n += LengthBytes + uint64(len(s))
}

// Pad writes zero bytes up to a multiple of align.
//
// Revisions:
//   - 2026-12-19 00:19: initial creation
func (w *Writer) Pad(align uint64) {
	if n := Align(w.n, align) - w.n; n > 0 {
		w.Put(make([]byte, n))
	}
}

// Value writes the type and the value of a key.
//
// Benchmark: BenchmarkEncodeFile.
//
// Revisions:
//   - 2026-12-19 00:19: initial creation
//   - 2026-12-19 21:41: a benchmark for each function, convention check
func (w *Writer) Value(v any) error {
	if s, ok := v.([]string); ok {
		w.Put(uint32(ValueArray), uint32(ValueString), uint64(len(s)))

		for _, x := range s {
			w.String(x)
		}

		return nil
	}

	vt, elem, ok := ValueTypeOf(v)
	if !ok {
		return fmt.Errorf("%w: %T", ErrValue, v)
	}

	if text, isText := v.(string); isText {
		w.Put(uint32(vt))
		w.String(text)

		return nil
	}

	if vt == ValueArray {
		w.Put(uint32(vt), uint32(elem), uint64(SliceLen(v))) //nolint:gosec // a length
	} else {
		w.Put(uint32(vt))
	}

	w.Put(v)

	return nil
}

// KindTypes gives the value type of each kind of Go value that Write can write.
//
// Revisions:
//   - 2026-12-19 00:19: initial creation
func KindTypes() map[reflect.Kind]ValueType {
	return map[reflect.Kind]ValueType{
		reflect.Uint8:   ValueUint8,
		reflect.Int8:    ValueInt8,
		reflect.Uint16:  ValueUint16,
		reflect.Int16:   ValueInt16,
		reflect.Uint32:  ValueUint32,
		reflect.Int32:   ValueInt32,
		reflect.Float32: ValueFloat32,
		reflect.Bool:    ValueBool,
		reflect.String:  ValueString,
		reflect.Uint64:  ValueUint64,
		reflect.Int64:   ValueInt64,
		reflect.Float64: ValueFloat64,
	}
}

// ValueTypeOf gives the value type of a value that Write can write; for a slice also the
// type of its elements. A slice of strings is written by Writer.Value.
//
// Revisions:
//   - 2026-12-19 00:19: initial creation
func ValueTypeOf(v any) (ValueType, ValueType, bool) {
	rt := reflect.TypeOf(v)
	if rt == nil {
		return 0, 0, false
	}

	if rt.Kind() != reflect.Slice {
		vt, ok := KindTypes()[rt.Kind()]

		return vt, 0, ok
	}

	elem, ok := KindTypes()[rt.Elem().Kind()]
	if !ok || elem == ValueString {
		return 0, 0, false
	}

	return ValueArray, elem, true
}

// SliceLen gives the length of a slice.
//
// Revisions:
//   - 2026-12-19 00:19: initial creation
func SliceLen(v any) int {
	return reflect.ValueOf(v).Len()
}
