package internal

import (
	"encoding/binary"
	"math"
	"math/rand/v2"
	"slices"
	"testing"
)

// HalfPastMax is the step after the largest float16 (65504), HalfChecks the number of
// random values of TestHalfFloat, DecodeValues the values of BenchmarkDecodeHalf and
// BenchmarkDecodeBF16 (768 x 768, a matrix of GPT-2 124M) and WeightScale the standard
// deviation of the weights of BenchmarkDecodeHalf. HalfBytes is in half.go.
//
// Revisions:
//   - 2026-12-26 05:00: initial creation
//   - 2026-12-30 18:31: HalfBytes in half.go, DecodeValues
const (
	DecodeValues = 768 * 768
	WeightScale  = 0.02
	HalfPastMax  = 65536
	HalfChecks   = 500
)

// NearestHalf gives the float16 bits nearest to the finite f (ties to even) by a search
// over the float16 values in float64: the definition of FloatHalf. +Inf counts as
// HalfPastMax, the next step after the largest half.
//
// Revisions:
//   - 2026-12-26 05:00: initial creation
func NearestHalf(f float32) uint16 {
	var (
		v    = math.Abs(float64(f))
		best = uint16(0)
		dist = math.Inf(1)
	)

	for h := range uint16(HalfInf + 1) {
		x := float64(HalfFloat(h))
		if h == HalfInf {
			x = HalfPastMax
		}

		if d := math.Abs(x - v); d < dist || (d == dist && h&1 == 0) {
			best, dist = h, d
		}
	}

	if math.Signbit(float64(f)) {
		best |= HalfSignBit
	}

	return best
}

// TestHalfFloat checks that each float16 goes to float32 and back to the same bits (NaN
// stays NaN), and that FloatHalf of each float32 next to and between the halves is the
// nearest half.
//
// Revisions:
//   - 2026-12-26 05:00: initial creation
func TestHalfFloat(t *testing.T) {
	t.Parallel()

	for h := range math.MaxUint16 + 1 {
		f := HalfFloat(uint16(h))
		if f != f {
			if back := FloatHalf(f); back&HalfAbsMask <= HalfInf {
				t.Errorf("FloatHalf(NaN %#04x) = %#04x", h, back)
			}

			continue
		}

		if back := FloatHalf(f); back != uint16(h) {
			t.Errorf("FloatHalf(HalfFloat(%#04x)) = %#04x", h, back)
		}
	}

	rng := rand.New(rand.NewPCG(5, 6))
	for range HalfChecks {
		f := float32(rng.NormFloat64() * math.Exp2(float64(rng.IntN(40)-25)))
		if got, want := FloatHalf(f), NearestHalf(f); got != want {
			t.Errorf("FloatHalf(%g) = %#04x, want %#04x", f, got, want)
		}
	}
}

// TestHalfLoad checks the conversion of each float16 in the kernels of each set: axpyrh
// of one row 4 times (stride 0) with p = 1 gives exactly 4 times HalfFloat (NaN for NaN).
//
// Revisions:
//   - 2026-12-26 05:00: initial creation
//   - 2026-12-27 00:30: axpyrh
func TestHalfLoad(t *testing.T) {
	t.Parallel()

	var (
		all = make([]uint16, math.MaxUint16+1)
		p   = []float32{1, 1, 1, 1}
	)

	for h := range all {
		all[h] = uint16(h)
	}

	for _, k := range AllKernels() {
		dst := make([]float32, len(all))
		for i := 0; i < len(all); i += BenchHead {
			k.axpyrh(dst[i:i+BenchHead], all[i:], 0, p)
		}

		for h, got := range dst {
			if want := float32(len(p)) * HalfFloat(uint16(h)); !SameValue(got, want) {
				t.Fatalf("%s: half %#04x gives %g, want %g", k.name, h, got, want)
			}
		}
	}
}

// SameValue tells if a and b are equal, or both NaN.
//
// Revisions:
//   - 2026-12-26 05:00: initial creation
func SameValue(a, b float32) bool {
	return a == b || (a != a && b != b)
}

// RandomHalves gives n float16 values of RandomSlice.
//
// Revisions:
//   - 2026-12-26 05:00: initial creation
func RandomHalves(rng *rand.Rand, n int) []uint16 {
	h := make([]uint16, n)
	EncodeHalfGo(h, RandomSlice(rng, n))

	return h
}

// CheckEncodeHalf compares encodeh of k with the pure-Go set on src, by the bits (NaN too).
//
// Revisions:
//   - 2026-12-26 05:00: initial creation
//   - 2026-12-31 09:52: the bits of a NaN too
func CheckEncodeHalf(t *testing.T, k *Kernels, src []float32) {
	t.Helper()

	got, want := make([]uint16, len(src)), make([]uint16, len(src))
	k.encodeh(got, src)
	EncodeHalfGo(want, src)

	for i, v := range src {
		if got[i] != want[i] {
			t.Errorf("%s encodeh(%g) = %#04x, want %#04x", k.name, v, got[i], want[i])
		}
	}
}

// CheckRowsHalf compares dotrh and axpyrh of k with the pure-Go set on rows float16 rows
// of n values, the rows n+5 apart.
//
// Revisions:
//   - 2026-12-27 00:30: initial creation
func CheckRowsHalf(t *testing.T, k *Kernels, rows, n int) {
	t.Helper()

	var (
		ref    = GoKernels()
		rng    = rand.New(rand.NewPCG(5, 6))
		stride = n + 5
		x      = RandomHalves(rng, rows*stride)
		q      = RandomSlice(rng, n)
		p      = RandomSlice(rng, rows)
		got    = RandomSlice(rng, rows)
		want   = make([]float32, rows)
	)

	k.dotrh(got, x, stride, q)
	ref.dotrh(want, x, stride, q)

	if !CloseTo(got, want) {
		t.Errorf("%s dotrh rows=%d n=%d: got %v, want %v", k.name, rows, n, got, want)
	}

	oGot, oWant := RandomSlice(rng, n), make([]float32, n)
	copy(oWant, oGot)
	k.axpyrh(oGot, x, stride, p)
	ref.axpyrh(oWant, x, stride, p)

	if !CloseTo(oGot, oWant) {
		t.Errorf("%s axpyrh rows=%d n=%d", k.name, rows, n)
	}
}

// TestKernelsHalf compares the float16 kernels of each kernel set with the pure-Go set,
// for row counts with and without a remainder of 4 and lengths with and without a
// remainder of 8, 16 and 32. EncodeHalf must give the same bits, also for the special
// values: NaN payloads of each sign, signaling and quiet, give sign | 0x7e00.
//
// Revisions:
//   - 2026-12-26 05:00: initial creation
//   - 2026-12-27 00:30: the kernels of all rows
//   - 2026-12-31 09:52: NaN payloads
func TestKernelsHalf(t *testing.T) {
	t.Parallel()

	var (
		rng     = rand.New(rand.NewPCG(3, 4))
		rows    = []int{0, 1, 3, 4, 5, 9, 17}
		lengths = []int{0, 1, 7, 8, 9, 15, 16, 17, 24, 31, 32, 33, 64, 127, 128, 131, 384}
		special = []float32{
			0, float32(math.Copysign(0, -1)), 1e-8, -3e-6, 6.1e-5, 65504, 65520, -7e4,
			float32(math.Inf(1)), float32(math.NaN()), 0.1, -2.5,
			1 + 0x1p-11, 1 + 3*0x1p-11, -(2 + 0x1p-10), 0x1p-25, 3 * 0x1p-25, 0x1p-15,
			0x1p-14 - 0x1p-25, 65519, -65520, 65535,
			math.Float32frombits(0x7f800001), math.Float32frombits(0x7fa00000),
			math.Float32frombits(0xff812345), math.Float32frombits(0x7fc12345),
			math.Float32frombits(0x7fffffff), math.Float32frombits(0xffffe000),
			math.Float32frombits(0xffc00001),
		}
	)

	for _, k := range AllKernels() {
		for _, n := range lengths {
			for _, r := range rows {
				CheckRowsHalf(t, k, r, n)
			}

			CheckEncodeHalf(t, k, append(RandomSlice(rng, n), special...))
		}
	}
}

// BenchmarkDotRowsHalf measures dotrh of each kernel set over the keys of one head of a
// full KV cache (BenchT positions, the rows BenchC apart, BenchHead values).
//
// Revisions:
//   - 2026-12-27 00:30: initial creation
func BenchmarkDotRowsHalf(b *testing.B) {
	var (
		rng    = BenchRng()
		keys   = RandomHalves(rng, BenchT*BenchC)
		q      = RandomSlice(rng, BenchHead)
		scores = make([]float32, BenchT)
	)

	for _, k := range AllKernels() {
		b.Run(k.Name(), func(b *testing.B) {
			b.SetBytes(int64(BenchT * BenchHead * HalfBytes))

			for b.Loop() {
				k.DotRowsHalf(scores, keys, BenchC, q)
			}
		})
	}
}

// BenchmarkAxpyRowsHalf measures axpyrh of each kernel set over the values of one head of
// a full KV cache.
//
// Revisions:
//   - 2026-12-27 00:30: initial creation
func BenchmarkAxpyRowsHalf(b *testing.B) {
	var (
		rng    = BenchRng()
		values = RandomHalves(rng, BenchT*BenchC)
		o      = make([]float32, BenchHead)
		p      = RandomSlice(rng, BenchT)
	)

	for _, k := range AllKernels() {
		b.Run(k.Name(), func(b *testing.B) {
			b.SetBytes(int64(BenchT * BenchHead * HalfBytes))

			for b.Loop() {
				k.AxpyRowsHalf(o, values, BenchC, p)
			}
		})
	}
}

// BenchmarkEncodeHalf measures encodeh of each kernel set over the keys and the values of
// one token (2*BenchC values).
//
// Revisions:
//   - 2026-12-26 05:00: initial creation
func BenchmarkEncodeHalf(b *testing.B) {
	var (
		rng = BenchRng()
		src = RandomSlice(rng, 2*BenchC)
		dst = make([]uint16, len(src))
	)

	for _, k := range AllKernels() {
		b.Run(k.Name(), func(b *testing.B) {
			b.SetBytes(int64(len(src) * BytesPerFloat))

			for b.Loop() {
				k.EncodeHalf(dst, src)
			}
		})
	}
}

// RefHalf gives the float32 bits of the float16 bits h by the definition: (-1)^sign *
// 2^(exp-15) * 1.frac, 2^-14 * 0.frac for exp 0, Inf for exp 31 and frac 0, and the quiet
// NaN with the payload for the other values of exp 31 (as torch.Tensor.float()).
//
// No benchmark: a test helper.
//
// Revisions:
//   - 2026-12-30 18:31: initial creation
func RefHalf(h uint16) uint32 {
	var (
		sign = uint32(h&HalfSignBit) << FloatSignBits
		exp  = int(h>>HalfFracBits) & 0x1f
		frac = uint32(h) & (1<<HalfFracBits - 1)
	)

	switch {
	case exp == 0x1f && frac == 0:
		return sign | FloatInfBits
	case exp == 0x1f:
		return sign | FloatInfBits | FloatQuietBit | frac<<HalfShift
	case exp == 0:
		return sign | math.Float32bits(float32(math.Ldexp(float64(frac), -24)))
	}

	return sign | math.Float32bits(float32(math.Ldexp(float64(frac|1<<HalfFracBits),
		exp-HalfBias-HalfFracBits)))
}

// AllHalfBytes gives the 65536 float16 (or bfloat16) bit patterns in order, as
// little-endian bytes, then extra copies of the first values: n values in all.
//
// No benchmark: a test helper.
//
// Revisions:
//   - 2026-12-30 18:31: initial creation
func AllHalfBytes(n int) []byte {
	raw := make([]byte, HalfBytes*n)
	for i := range n {
		raw[HalfBytes*i], raw[HalfBytes*i+1] = byte(i), byte(i>>8)
	}

	return raw
}

// TestDecodeHalf checks decodeh and decodeb of each kernel set by the bits: all 65536
// patterns (NaN payloads, subnormal values, -0), lengths with each remainder of 16, a
// short src that panics. HalfQuiet must agree with RefHalf.
//
// Revisions:
//   - 2026-12-30 18:31: initial creation
func TestDecodeHalf(t *testing.T) {
	t.Parallel()

	for h := range math.MaxUint16 + 1 {
		got, want := math.Float32bits(HalfQuiet(uint16(h))), RefHalf(uint16(h))
		if got != want {
			t.Fatalf("HalfQuiet(%#04x) = %#08x, want %#08x", h, got, want)
		}
	}

	for _, k := range AllKernels() {
		for _, n := range []int{0, 1, 15, 16, 17, 31, 33, math.MaxUint16 + 1 + 7} {
			CheckDecodeHalf(t, k, n)
		}

		var (
			short = make([]byte, 5)
			half  = func() {
				k.DecodeHalf(make([]float32, 3), short)
			}
			bf16 = func() {
				k.DecodeBF16(make([]float32, 3), short)
			}
		)

		if !Panics(half) || !Panics(bf16) {
			t.Errorf("%s: no panic for a short src", k.name)
		}
	}
}

// CheckDecodeHalf compares decodeh and decodeb of k on n values (the patterns in order) with
// RefHalf and with the shift of the bfloat16 bits.
//
// No benchmark: a test helper.
//
// Revisions:
//   - 2026-12-30 18:31: initial creation
func CheckDecodeHalf(t *testing.T, k *Kernels, n int) {
	t.Helper()

	var (
		raw  = AllHalfBytes(n)
		half = make([]float32, n+1)
		bf16 = make([]float32, n+1)
	)

	half[n], bf16[n] = 7, 7 // must not change
	k.DecodeHalf(half[:n], raw)
	k.DecodeBF16(bf16[:n], raw)

	for i := range n {
		h := uint16(i)
		if got, want := math.Float32bits(half[i]), RefHalf(h); got != want {
			t.Fatalf("%s decodeh n=%d [%d] %#04x = %#08x, want %#08x", k.name, n, i, h,
				got, want)
		}

		if got, want := math.Float32bits(bf16[i]), uint32(h)<<BF16Shift; got != want {
			t.Fatalf("%s decodeb n=%d [%d] %#04x = %#08x, want %#08x", k.name, n, i, h,
				got, want)
		}
	}

	if half[n] != 7 || bf16[n] != 7 {
		t.Errorf("%s n=%d: a write after dst", k.name, n)
	}
}

// BenchmarkDecodeHalf measures decodeh of each kernel set on DecodeValues values of a
// checkpoint (normal values, standard deviation 0.02, as the weights of GPT-2), the bytes
// of the result per second.
//
// Revisions:
//   - 2026-12-30 18:31: initial creation
func BenchmarkDecodeHalf(b *testing.B) {
	var (
		rng = BenchRng()
		raw = make([]byte, HalfBytes*DecodeValues)
		dst = make([]float32, DecodeValues)
	)

	for i := range DecodeValues {
		h := FloatHalf(float32(rng.NormFloat64() * WeightScale))
		raw[HalfBytes*i], raw[HalfBytes*i+1] = byte(h), byte(h>>8) //nolint:gosec // bytes
	}

	for _, k := range AllKernels() {
		b.Run(k.Name(), func(b *testing.B) {
			b.SetBytes(int64(len(dst) * BytesPerFloat))

			for b.Loop() {
				k.DecodeHalf(dst, raw)
			}
		})
	}
}

// BenchmarkDecodeBF16 measures decodeb of each kernel set on DecodeValues values (the
// bytes of the result per second).
//
// Revisions:
//   - 2026-12-30 18:31: initial creation
func BenchmarkDecodeBF16(b *testing.B) {
	var (
		raw = AllHalfBytes(DecodeValues)
		dst = make([]float32, DecodeValues)
	)

	for _, k := range AllKernels() {
		b.Run(k.Name(), func(b *testing.B) {
			b.SetBytes(int64(len(dst) * BytesPerFloat))

			for b.Loop() {
				k.DecodeBF16(dst, raw)
			}
		})
	}
}

// TestDecodeFloat32 checks decodef of each kernel set by the bits: random bits, signaling
// and quiet NaN payloads of each sign, subnormal values, -0 and Inf; lengths with each
// remainder of 32; no write after dst; a panic for a short src.
//
// Revisions:
//   - 2026-12-30 18:52: initial creation
func TestDecodeFloat32(t *testing.T) {
	t.Parallel()

	var (
		rng     = rand.New(rand.NewPCG(7, 8))
		special = []uint32{
			0, FloatSignBit, 1, 0x807fffff, FloatInfBits, 0xff800000, 0x7f800001,
			0xff812345, 0x7fc00000, 0x7fffffff, 0x3f800000,
		}
	)

	for _, k := range AllKernels() {
		for _, n := range []int{0, 1, 11, 31, 32, 33, 63, 64, 65, 1000} {
			var (
				want = make([]uint32, n)
				raw  = make([]byte, BytesPerFloat*n)
				got  = make([]float32, n+1)
			)

			for i := range want {
				want[i] = rng.Uint32()
				if i < len(special) {
					want[(i*7)%n] = special[i]
				}
			}

			for i, w := range want {
				binary.LittleEndian.PutUint32(raw[BytesPerFloat*i:], w)
			}

			got[n] = 7
			k.DecodeFloat32(got[:n], raw)

			for i, w := range want {
				if math.Float32bits(got[i]) != w {
					t.Fatalf("%s n=%d [%d] = %#08x, want %#08x", k.name, n, i,
						math.Float32bits(got[i]), w)
				}
			}

			if got[n] != 7 {
				t.Errorf("%s n=%d: a write after dst", k.name, n)
			}
		}

		short := func() {
			k.DecodeFloat32(make([]float32, 3), make([]byte, 11))
		}

		if !Panics(short) {
			t.Errorf("%s: no panic for a short src", k.name)
		}
	}
}

// BenchmarkDecodeFloat32 measures decodef of each kernel set on DecodeValues values (the
// bytes of the result per second).
//
// Revisions:
//   - 2026-12-30 18:52: initial creation
func BenchmarkDecodeFloat32(b *testing.B) {
	var (
		raw = make([]byte, BytesPerFloat*DecodeValues)
		dst = make([]float32, DecodeValues)
	)

	for i := range raw {
		raw[i] = byte(i * 7)
	}

	for _, k := range AllKernels() {
		b.Run(k.Name(), func(b *testing.B) {
			b.SetBytes(int64(len(dst) * BytesPerFloat))

			for b.Loop() {
				k.DecodeFloat32(dst, raw)
			}
		})
	}
}

// TestEncodeFloat32 checks encodef of each kernel set by the bits, with the values of
// TestDecodeFloat32: random bits, NaN payloads, subnormal values, -0 and Inf; lengths with
// each remainder of 32; no write after dst; DecodeFloat32 gives the values back; a panic
// for a short dst.
//
// Revisions:
//   - 2026-12-30 21:30: initial creation
func TestEncodeFloat32(t *testing.T) {
	t.Parallel()

	var (
		rng     = rand.New(rand.NewPCG(9, 10))
		special = []uint32{
			0, FloatSignBit, 1, 0x807fffff, FloatInfBits, 0xff800000, 0x7f800001,
			0xff812345, 0x7fc00000, 0x7fffffff, 0x3f800000,
		}
	)

	for _, k := range AllKernels() {
		for _, n := range []int{0, 1, 7, 9, 31, 32, 33, 63, 64, 65, 1000} {
			var (
				src  = make([]float32, n)
				got  = make([]byte, BytesPerFloat*n+1)
				back = make([]float32, n)
			)

			for i := range src {
				src[i] = math.Float32frombits(rng.Uint32())
				if i < len(special) {
					src[(i*7)%n] = math.Float32frombits(special[i])
				}
			}

			got[BytesPerFloat*n] = 7
			k.EncodeFloat32(got[:BytesPerFloat*n], src)
			k.DecodeFloat32(back, got)

			for i, v := range src {
				var (
					w    = binary.LittleEndian.Uint32(got[BytesPerFloat*i:])
					want = math.Float32bits(v)
					b    = math.Float32bits(back[i])
				)

				if w != want || b != want {
					t.Fatalf("%s n=%d [%d] = %#08x, back %#08x, want %#08x",
						k.name, n, i, w, b, want)
				}
			}

			if got[BytesPerFloat*n] != 7 {
				t.Errorf("%s n=%d: a write after dst", k.name, n)
			}
		}

		short := func() {
			k.EncodeFloat32(make([]byte, 11), make([]float32, 3))
		}

		if !Panics(short) {
			t.Errorf("%s: no panic for a short dst", k.name)
		}
	}
}

// BenchmarkEncodeFloat32 measures encodef of each kernel set on DecodeValues values (the
// bytes of the result per second).
//
// Revisions:
//   - 2026-12-30 21:30: initial creation
func BenchmarkEncodeFloat32(b *testing.B) {
	var (
		src = make([]float32, DecodeValues)
		dst = make([]byte, BytesPerFloat*DecodeValues)
	)

	for i := range src {
		src[i] = float32(i) * 0.25
	}

	for _, k := range AllKernels() {
		b.Run(k.Name(), func(b *testing.B) {
			b.SetBytes(int64(len(dst)))

			for b.Loop() {
				k.EncodeFloat32(dst, src)
			}
		})
	}
}

// TestPlainNaNs checks that PlainNaNs changes each NaN half into sign | HalfNaN and keeps
// the other halves (Inf, the largest finite half, zero, one).
//
// Revisions:
//   - 2026-12-31 10:31: initial creation
func TestPlainNaNs(t *testing.T) {
	t.Parallel()

	var (
		got = []uint16{
			0x7c01, 0x7f00, 0xfe09, 0x7fff, 0x7e00, 0x7c00, 0xfc00, 0x7bff, 0, 0x3c00,
		}
		want = []uint16{
			0x7e00, 0x7e00, 0xfe00, 0x7e00, 0x7e00, 0x7c00, 0xfc00, 0x7bff, 0, 0x3c00,
		}
	)

	PlainNaNs(got)

	if !slices.Equal(got, want) {
		t.Errorf("got %#04x, want %#04x", got, want)
	}
}
