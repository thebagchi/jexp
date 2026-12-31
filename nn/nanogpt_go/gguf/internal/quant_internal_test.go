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

// QuietBit is the bit of a quiet float32 NaN.
//
// Revisions:
//   - 2026-12-31 09:38: initial creation
const (
	QuietBit = 1 << (FloatFracBits - 1)
)

// TestDecodeHalf compares DecodeF16 with HalfToFloat for all float16 values, by the bits: a
// NaN gets the quiet bit.
//
// Revisions:
//   - 2026-12-21 21:09: initial creation
//   - 2026-12-31 09:38: by the bits, a quiet NaN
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
		want := math.Float32bits(HalfToFloat(uint16(h)))
		if h&HalfAbs > HalfInf {
			want |= QuietBit
		}

		if bits := math.Float32bits(v); bits != want {
			t.Fatalf("%#04x is %#08x, want %#08x", h, bits, want)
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

// TestDecodeF32 checks that DecodeInto keeps all bits of float32 values: signaling and quiet
// NaN payloads, subnormal values, -0 and Inf, for lengths with each remainder of 32.
//
// Revisions:
//   - 2026-12-31 08:38: initial creation
func TestDecodeF32(t *testing.T) {
	t.Parallel()

	special := []uint32{
		0, 0x80000000, 1, 0x807fffff, 0x7f800000, 0xff800000, 0x7f800001, 0xff812345,
		0x7fc00000, 0x7fffffff, 0x3f800000,
	}

	for _, n := range []int{1, 11, 31, 32, 33, 64, 1000} {
		var (
			raw = make([]byte, FloatBytes*n)
			got = make([]float32, n)
		)

		for i := range n {
			w := uint32(i)*0x9e3779b9 + 1
			if i < len(special) {
				w = special[i]
			}

			binary.LittleEndian.PutUint32(raw[FloatBytes*i:], w)
		}

		if err := DecodeInto(TypeF32, raw, got); err != nil {
			t.Fatal(err)
		}

		for i, v := range got {
			var (
				bits = math.Float32bits(v)
				want = binary.LittleEndian.Uint32(raw[FloatBytes*i:])
			)

			if bits != want {
				t.Fatalf("n=%d [%d] = %#08x, want %#08x", n, i, bits, want)
			}
		}
	}
}

// TestDecodeBF16 compares DecodeInto of TypeBF16 with BF16ToFloat by the bits, for all
// bfloat16 values and then a few more (a part that is not a multiple of 32).
//
// Revisions:
//   - 2026-12-31 08:52: initial creation
func TestDecodeBF16(t *testing.T) {
	t.Parallel()

	var (
		n   = 1<<16 + 5
		raw = make([]byte, HalfBytes*n)
		got = make([]float32, n)
	)

	for i := range n {
		binary.LittleEndian.PutUint16(raw[HalfBytes*i:], uint16(i))
	}

	if err := DecodeInto(TypeBF16, raw, got); err != nil {
		t.Fatal(err)
	}

	for i, v := range got {
		var (
			h    = binary.LittleEndian.Uint16(raw[HalfBytes*i:])
			want = math.Float32bits(BF16ToFloat(h))
		)

		if bits := math.Float32bits(v); bits != want {
			t.Fatalf("%#04x = %#08x, want %#08x", h, bits, want)
		}
	}
}
