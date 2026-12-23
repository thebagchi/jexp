package internal

import (
	"encoding/binary"
	"errors"
	"math"
	"testing"
)

// SameFloat tells if two float32 values have the same bits, or if both are NaN.
//
// Revisions:
//   - 2026-12-21 21:09: initial creation
func SameFloat(a, b float32) bool {
	return math.Float32bits(a) == math.Float32bits(b) || (a != a && b != b)
}

// TestDecodeHalf compares DecodeF16 with HalfToFloat for all float16 values.
//
// Revisions:
//   - 2026-12-21 21:09: initial creation
func TestDecodeHalf(t *testing.T) {
	t.Parallel()

	var (
		raw []byte
		y   = make([]float32, 1<<16)
	)

	for h := range y {
		raw = binary.LittleEndian.AppendUint16(raw, uint16(h))
	}

	DecodeF16(raw, y)

	for h, v := range y {
		if want := HalfToFloat(uint16(h)); !SameFloat(v, want) {
			t.Fatalf("%#04x is %g, want %g", h, v, want)
		}
	}
}

// TestEncodeHalf compares EncodeF16 with FloatToHalf: for the float32 values near each
// float16 value and near each middle of two of them, where the rounding changes, and for
// values of all sizes.
//
// Revisions:
//   - 2026-12-21 21:09: initial creation
func TestEncodeHalf(t *testing.T) {
	t.Parallel()

	const step = 65521 // a prime number

	var x []float32

	for h := range uint32(1 << 16) {
		for _, near := range []uint32{0, 1 << (HalfShift - 1)} {
			at := math.Float32bits(HalfToFloat(uint16(h))) + near
			x = append(x, math.Float32frombits(at-1), math.Float32frombits(at),
				math.Float32frombits(at+1))
		}
	}

	for f := uint64(0); f <= math.MaxUint32; f += step {
		x = append(x, math.Float32frombits(uint32(f)))
	}

	raw := make([]byte, len(x)*HalfBytes)
	EncodeF16(x, raw)

	for i, v := range x {
		got := binary.LittleEndian.Uint16(raw[i*HalfBytes:])
		if want := FloatToHalf(v); got != want {
			t.Fatalf("%g is %#04x, want %#04x", v, got, want)
		}
	}
}

// TestUnknownType reads a tensor with a type that this package does not know and a very large
// size: ReadTensor must give an error before it asks for the memory.
//
// Revisions:
//   - 2026-12-21 21:09: initial creation
//   - 2026-12-21 21:09: read and write GGUF files with several cores
func TestUnknownType(t *testing.T) {
	t.Parallel()

	b := NewBuilder()
	b.tensors = []OutTensor{{
		name: "x",
		dims: []uint64{1 << 31, 1 << 31},
		typ:  1 << 20,
		x:    nil,
		size: 0,
	}}

	g, err := OpenBytes(t, EncodeKeys(t, b))
	if err != nil {
		t.Fatal(err)
	}

	if _, err := g.ReadTensor("x"); !errors.Is(err, ErrType) {
		t.Errorf("ReadTensor: %v, want ErrType", err)
	}
}
