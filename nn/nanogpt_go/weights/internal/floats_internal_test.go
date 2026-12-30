package internal

import (
	"encoding/binary"
	"errors"
	"math"
	"testing"
)

// The sizes of the benchmarks: c_attn of GPT-2 124M (768 x 2304).
//
// Revisions:
//   - 2026-12-30 14:46: initial creation
const (
	BenchRows = 768
	BenchCols = 2304
)

// HalfReference gives the float32 value of a float16 value from its definition, in float64.
//
// No benchmark: the reference of a test.
//
// Revisions:
//   - 2026-12-30 14:46: initial creation
func HalfReference(h uint16) float32 {
	var (
		sign = 1.0
		exp  = int(h>>HalfExpShift) & HalfExpMask
		man  = float64(h & HalfManMask)
	)

	if h&HalfSign != 0 {
		sign = -1
	}

	switch {
	case exp == HalfExpMask && man == 0:
		return float32(math.Inf(int(sign)))
	case exp == HalfExpMask:
		return float32(math.NaN())
	case exp == 0:
		return float32(sign * math.Ldexp(man/HalfManTop, 1-HalfBias))
	}

	return float32(sign * math.Ldexp(1+man/HalfManTop, exp-HalfBias))
}

// TestHalfToFloat checks HalfToFloat for all 65536 float16 values against HalfReference:
// the same bits (a NaN: a NaN with the same mantissa bits); the zero of each sign.
//
// Revisions:
//   - 2026-12-30 14:46: initial creation
func TestHalfToFloat(t *testing.T) {
	t.Parallel()

	for h := range math.MaxUint16 + 1 {
		var (
			got  = HalfToFloat(uint16(h))
			want = HalfReference(uint16(h))
			nan  = math.IsNaN(float64(want))
		)

		if nan && (!math.IsNaN(float64(got)) || math.Float32bits(got)&0x7fffff !=
			uint32(h&HalfManMask)<<ManShift) {
			t.Fatalf("0x%04x: %v (0x%08x), want NaN", h, got, math.Float32bits(got))
		}

		if !nan && math.Float32bits(got) != math.Float32bits(want) {
			t.Fatalf("0x%04x: %v, want %v", h, got, want)
		}
	}
}

// TestDecodeFloats checks DecodeFloats for each data type, and ErrFormat for a wrong number
// of bytes and for a type that is not a float type.
//
// Revisions:
//   - 2026-12-30 14:46: initial creation
func TestDecodeFloats(t *testing.T) {
	t.Parallel()

	var (
		want = []float32{1.5, -2, 0, 3.25e-3}
		raw  = map[DType][]byte{}
	)

	for _, v := range want {
		var b [BytesF64]byte

		binary.LittleEndian.PutUint32(b[:], math.Float32bits(v))
		raw[DTypeF32] = append(raw[DTypeF32], b[:BytesF32]...)
		binary.LittleEndian.PutUint16(b[:], uint16(math.Float32bits(v)>>BF16Shift))
		raw[DTypeBF16] = append(raw[DTypeBF16], b[:BytesBF16]...)
		binary.LittleEndian.PutUint64(b[:], math.Float64bits(float64(v)))
		raw[DTypeF64] = append(raw[DTypeF64], b[:]...)
	}

	raw[DTypeF16] = []byte{0x00, 0x3e, 0x00, 0xc0, 0x00, 0x00, 0xa8, 0x1a} // 1.5 -2 0 3.25e-3

	for d, data := range raw {
		got := make([]float32, len(want))
		if err := DecodeFloats(got, data, d); err != nil {
			t.Fatal(err)
		}

		for i := range want {
			tol := map[DType]float64{DTypeF16: 1e-6, DTypeBF16: 3e-5}[d]
			if math.Abs(float64(got[i]-want[i])) > tol {
				t.Errorf("%s %d: %v, want %v", d, i, got[i], want[i])
			}
		}
	}

	if err := DecodeFloats(make([]float32, 2), make([]byte, 7), DTypeF32); !errors.Is(err,
		ErrFormat) {
		t.Errorf("7 bytes: %v, want ErrFormat", err)
	}

	if err := DecodeFloats(nil, nil, "I64"); !errors.Is(err, ErrFormat) {
		t.Errorf("I64: %v, want ErrFormat", err)
	}
}

// TestTranspose checks Transpose against the plain loop, for shapes smaller and larger
// than a tile.
//
// Revisions:
//   - 2026-12-30 14:46: initial creation
func TestTranspose(t *testing.T) {
	t.Parallel()

	for _, s := range [][2]int{{1, 1}, {3, 5}, {33, 70}, {64, 32}, {1, 40}} {
		var (
			rows, cols = s[0], s[1]
			src        = make([]float32, rows*cols)
			got        = make([]float32, rows*cols)
		)

		for i := range src {
			src[i] = float32(i)
		}

		Transpose(got, src, rows, cols)

		for r := range rows {
			for c := range cols {
				if got[c*rows+r] != src[r*cols+c] {
					t.Fatalf(
						"%dx%d: (%d, %d) is %v",
						rows,
						cols,
						r,
						c,
						got[c*rows+r],
					)
				}
			}
		}
	}
}

// BenchmarkDecodeFloats measures DecodeFloats of a c_attn weight of GPT-2 124M, for each
// data type.
//
// Revisions:
//   - 2026-12-30 14:46: initial creation
func BenchmarkDecodeFloats(b *testing.B) {
	dst := make([]float32, BenchRows*BenchCols)

	for _, d := range []DType{DTypeF32, DTypeF16, DTypeBF16} {
		size, _ := d.Size()
		raw := make([]byte, len(dst)*size)

		for i := range raw {
			raw[i] = byte(i * 7)
		}

		b.Run(string(d), func(b *testing.B) {
			b.SetBytes(int64(len(raw)))

			for b.Loop() {
				if err := DecodeFloats(dst, raw, d); err != nil {
					b.Fatal(err)
				}
			}
		})
	}
}

// BenchmarkTranspose measures Transpose of a c_attn weight of GPT-2 124M.
//
// Revisions:
//   - 2026-12-30 14:46: initial creation
func BenchmarkTranspose(b *testing.B) {
	var (
		src = make([]float32, BenchRows*BenchCols)
		dst = make([]float32, len(src))
	)

	b.SetBytes(int64(len(src) * BytesF32))

	for b.Loop() {
		Transpose(dst, src, BenchRows, BenchCols)
	}
}
