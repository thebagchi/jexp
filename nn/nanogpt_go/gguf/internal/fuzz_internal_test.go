package internal

import (
	"encoding/binary"
	"errors"
	"math"
	"os"
	"testing"

	"github.com/thebagchi/jexp/nn/nanogpt_go/internal/must"
)

// DamagedType is a tensor type that does not exist. DamagedLayers is a number of layers that no
// file has.
//
// Revisions:
//   - 2027-01-02 12:58: initial creation
const (
	DamagedType   = 99
	DamagedLayers = 1 << 30
)

// RawFile gives the bytes of a GGUF file with these counts: the header, then the values, a
// string with its length, the others little-endian. It can write the damaged files that
// Builder cannot.
//
// No benchmark: a test helper.
//
// Revisions:
//   - 2027-01-02 12:58: initial creation
func RawFile(tb testing.TB, tensors, keys uint64, values ...any) []byte {
	tb.Helper()

	out := binary.LittleEndian.AppendUint32(nil, Magic)
	out = binary.LittleEndian.AppendUint32(out, Version)
	out = binary.LittleEndian.AppendUint64(out, tensors)
	out = binary.LittleEndian.AppendUint64(out, keys)

	for _, v := range values {
		if s, ok := v.(string); ok {
			out = append(binary.LittleEndian.AppendUint64(out, uint64(len(s))), s...)

			continue
		}

		out = must.Get(binary.Append(out, binary.LittleEndian, v)).Of(tb)
	}

	return out
}

// OneTensor gives a file with the F32 tensor x of these sizes at offset, and 64 bytes of data.
//
// Revisions:
//   - 2027-01-02 12:58: initial creation
func OneTensor(tb testing.TB, offset uint64, dims ...uint64) []byte {
	tb.Helper()

	var (
		count = uint32(len(dims)) //nolint:gosec // 1 or 2 sizes
		head  = RawFile(tb, 1, 0, "x", count, dims, TypeF32, offset)
		size  = Align(uint64(len(head)), DefaultAlignment) + 2*DefaultAlignment
	)

	return append(head, make([]byte, size-uint64(len(head)))...)
}

// NestedArrays gives a file with one key: an empty array of uint8 in depth-1 arrays.
//
// No benchmark: a test helper.
//
// Revisions:
//   - 2027-01-02 12:58: initial creation
func NestedArrays(tb testing.TB, depth int) []byte {
	tb.Helper()

	values := []any{"key", ValueArray}
	for range depth - 1 {
		values = append(values, ValueArray, uint64(1))
	}

	return RawFile(tb, 0, 1, append(values, ValueUint8, uint64(0))...)
}

// TestTensorRange checks ErrFormat for a tensor that is not in the file, also when the sum of
// its offset and its size, or its size in bytes, is more than 2^64.
//
// Revisions:
//   - 2027-01-02 12:58: initial creation
func TestTensorRange(t *testing.T) {
	t.Parallel()

	for _, c := range []struct {
		name   string
		offset uint64
		dims   []uint64
		want   error
	}{
		{"all of the data", 0, []uint64{16}, nil},
		{"the second half", DefaultAlignment, []uint64{8}, nil},
		{"no values", 0, []uint64{0, math.MaxUint64}, nil},
		{"after the end", DefaultAlignment, []uint64{16}, ErrFormat},
		{
			"the end is more than 2^64", math.MaxUint64 - DefaultAlignment + 1,
			[]uint64{16},
			ErrFormat,
		},
		{"the size is 2^64 + 32", 0, []uint64{1<<62 + 8}, ErrFormat},
		{"too many values", 0, []uint64{1 << 32, 1 << 32}, ErrFormat},
	} {
		g, err := OpenBytes(t, OneTensor(t, c.offset, c.dims...))
		if !errors.Is(err, c.want) {
			t.Errorf("%s: %v, want %v", c.name, err, c.want)
		}

		if err == nil {
			must.Get(g.ReadTensor("x")).Of(t)
		}
	}
}

// TestArrayDepth checks that an array in MaxArrayDepth-1 arrays is read, and ErrFormat for one
// more.
//
// Revisions:
//   - 2027-01-02 12:58: initial creation
func TestArrayDepth(t *testing.T) {
	t.Parallel()

	must.Get(OpenBytes(t, NestedArrays(t, MaxArrayDepth))).Of(t)

	if _, err := OpenBytes(t, NestedArrays(t, MaxArrayDepth+1)); !errors.Is(err, ErrFormat) {
		t.Errorf("%v, want ErrFormat", err)
	}
}

// TestDamagedModel checks that LoadModel gives an error, before it makes the memory of the
// model, for a number of layers that the file does not have and for a large token embedding of
// a type that does not exist (Open accepts such a tensor).
//
// Revisions:
//   - 2027-01-02 12:58: initial creation
func TestDamagedModel(t *testing.T) {
	t.Parallel()

	for _, c := range []struct {
		name   string
		layers uint32
		vocab  uint64
		typ    Type
		want   error
	}{
		{"layers", DamagedLayers, 1, TypeF32, ErrMissing},
		{"type", 1, 1 << 40, DamagedType, ErrType},
	} {
		head := RawFile(t, 1, 6,
			KeyArch, ValueString, Arch,
			KeyContext, ValueUint32, uint32(BlockLen),
			KeyEmbd, ValueUint32, uint32(BlockLen),
			KeyFF, ValueUint32, uint32(MlpRatio*BlockLen),
			KeyBlocks, ValueUint32, c.layers,
			KeyHeads, ValueUint32, uint32(1),
			TensorSpecs()[0].name, uint32(2), []uint64{BlockLen, c.vocab}, c.typ,
			uint64(0))

		g := must.Get(OpenBytes(t, append(head, make([]byte, 1<<10)...))).Of(t)

		if _, err := LoadModel(g, ReadQuants); !errors.Is(err, c.want) {
			t.Errorf("%s: %v, want %v", c.name, err, c.want)
		}
	}
}

// FuzzFile checks that a damaged GGUF file gives an error, and no panic (CheckFile). The seeds
// are the file of llama.cpp, a vocabulary, and the small files of the tests.
//
// Revisions:
//   - 2027-01-02 12:58: initial creation
func FuzzFile(f *testing.F) {
	f.Add(must.Get(os.ReadFile(RefFile)).Of(f))
	f.Add(EncodeKeys(f, SmallKeys(f)))
	f.Add(OneTensor(f, 0, 16))
	f.Add(NestedArrays(f, 2))

	f.Fuzz(CheckFile)
}

// CheckFile opens the file data and reads its tensors, its vocabulary and its model. When Open
// accepts the file, each tensor of a known type must be readable.
//
// No benchmark: a test helper.
//
// Revisions:
//   - 2027-01-02 12:58: initial creation
func CheckFile(t *testing.T, data []byte) {
	g, err := OpenBytes(t, data)
	if err != nil {
		return
	}

	for _, ts := range g.Tensors() {
		if _, err := g.ReadTensor(ts.Name()); err != nil && !errors.Is(err, ErrType) {
			t.Errorf("tensor %s: %v", ts.Name(), err)
		}
	}

	_, _ = LoadVocab(g) // an error is correct, a panic is not

	for _, read := range []QuantReader{ReadQuants, NoQuants} {
		if m, err := LoadModel(g, read); err == nil {
			must.OK(t, m.Close())
		}
	}
}
