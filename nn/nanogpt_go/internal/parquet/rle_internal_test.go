package parquet

import (
	"encoding/binary"
	"errors"
	"math/rand/v2"
	"slices"
	"strconv"
	"testing"
)

// EncodeHybrid gives the hybrid encoding of values with the bit width: runs of 8 or more
// equal values as RLE runs, the other values as bit-packed groups (the last group filled
// with 0).
//
// No benchmark: a test helper.
//
// Revisions:
//   - 2026-12-30 14:50: initial creation
func EncodeHybrid(values []uint32, width int) []byte {
	var out []byte

	for i := 0; i < len(values); {
		run := 1
		for i+run < len(values) && values[i+run] == values[i] {
			run++
		}

		if run >= GroupValues {
			out = binary.AppendUvarint(out, uint64(run)<<1)
			word := binary.LittleEndian.AppendUint32(nil, values[i])
			out = append(out, word[:(width+7)/8]...)

			i += run

			continue
		}

		group := make([]uint32, GroupValues)
		copy(group, values[i:min(i+GroupValues, len(values))])
		out = append(binary.AppendUvarint(out, 1<<1|1), PackBits(group, width)...)
		i += GroupValues
	}

	return out
}

// PackBits gives the values as bit-packed bytes, the first value in the lowest bits.
//
// No benchmark: a test helper.
//
// Revisions:
//   - 2026-12-30 14:50: initial creation
func PackBits(values []uint32, width int) []byte {
	out := make([]byte, (len(values)*width+7)/8)

	for i, v := range values {
		for b := range width {
			if v>>b&1 != 0 {
				at := i*width + b
				out[at/8] |= 1 << (at % 8)
			}
		}
	}

	return out
}

// TestHybrid checks Hybrid for each bit width from 0 to 32: random values, runs, and a
// last group with more values than the result needs.
//
// Revisions:
//   - 2026-12-30 14:50: initial creation
func TestHybrid(t *testing.T) {
	t.Parallel()

	rng := rand.New(rand.NewPCG(5, 6))

	for width := range MaxWidth + 1 {
		base := make([]uint32, 1+rng.IntN(200))

		for i := range base {
			switch {
			case width == 0:
			case i > 0 && rng.IntN(4) == 0:
				base[i] = base[i-1]
			default:
				base[i] = rng.Uint32() & (1<<width - 1)
			}
		}

		values := slices.Concat(base, slices.Repeat(base[len(base)-1:], 20))

		var (
			src = EncodeHybrid(values, width)
			got = make([]uint32, len(values))
		)

		n, err := Hybrid(got, src, width)
		if err != nil || !slices.Equal(got, values) || n > len(src) {
			t.Errorf("width %d: %v, read %d of %d bytes", width, err, n, len(src))
		}
	}
}

// TestHybridErrors checks ErrFormat: a width above 32, no header, a run with 0 values, a
// cut RLE value and a cut bit-packed group.
//
// Revisions:
//   - 2026-12-30 14:50: initial creation
func TestHybridErrors(t *testing.T) {
	t.Parallel()

	cases := []struct {
		src   []byte
		width int
	}{
		{[]byte{2, 1}, MaxWidth + 1},
		{nil, 1},
		{[]byte{0}, 1},
		{[]byte{8}, 16},
		{[]byte{3, 0xff}, 8},
	}

	for i, c := range cases {
		_, err := Hybrid(make([]uint32, 4), c.src, c.width)
		if !errors.Is(err, ErrFormat) {
			t.Errorf("case %d: %v, want ErrFormat", i, err)
		}
	}
}

// BenchmarkHybrid measures Hybrid on dictionary indices of 17 bits (a large dictionary)
// and on definition levels of 1 bit, with runs and bit-packed groups.
//
// Revisions:
//   - 2026-12-30 14:50: initial creation
func BenchmarkHybrid(b *testing.B) {
	for _, width := range []int{1, 17} {
		var (
			rng    = rand.New(rand.NewPCG(7, 8))
			values = make([]uint32, 1<<16)
		)

		for i := range values {
			if i%100 < 30 && i > 0 {
				values[i] = values[i-1]
			} else {
				values[i] = rng.Uint32() & (1<<width - 1)
			}
		}

		var (
			src = EncodeHybrid(values, width)
			dst = make([]uint32, len(values))
		)

		b.Run("width"+strconv.Itoa(width), func(b *testing.B) {
			b.SetBytes(int64(4 * len(values)))

			for b.Loop() {
				if _, err := Hybrid(dst, src, width); err != nil {
					b.Fatal(err)
				}
			}
		})
	}
}
