package internal

import (
	"math"
	"math/rand/v2"
	"testing"
)

// HalfBytes is the size of a float16, HalfPastMax the step after the largest float16
// (65504), and HalfChecks the number of random values of TestHalfFloat.
//
// Revisions:
//   - 2026-12-26 05:00: initial creation
const (
	HalfBytes   = 2
	HalfPastMax = 65536
	HalfChecks  = 500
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

// TestHalfLoad checks the conversion of each float16 in the kernels of each set: axpy4h
// of one row 4 times (stride 0) with c = 1 gives exactly 4 times HalfFloat (NaN for NaN).
//
// Revisions:
//   - 2026-12-26 05:00: initial creation
func TestHalfLoad(t *testing.T) {
	t.Parallel()

	var (
		all = make([]uint16, math.MaxUint16+1)
		c   = [TileRows]float32{1, 1, 1, 1}
	)

	for h := range all {
		all[h] = uint16(h)
	}

	for _, k := range AllKernels() {
		dst := make([]float32, len(all))
		for i := 0; i < len(all); i += BenchHead {
			k.axpy4h(dst[i:i+BenchHead], all[i:], 0, &c)
		}

		for h, got := range dst {
			if want := TileRows * HalfFloat(uint16(h)); !SameValue(got, want) {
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

// SameHalf tells if the float16 bits a and b are the same, or both NaN.
//
// Revisions:
//   - 2026-12-26 05:00: initial creation
func SameHalf(a, b uint16) bool {
	return a == b || (a&HalfAbsMask > HalfInf && b&HalfAbsMask > HalfInf)
}

// CheckEncodeHalf compares encodeh of k with the pure-Go set on src.
//
// Revisions:
//   - 2026-12-26 05:00: initial creation
func CheckEncodeHalf(t *testing.T, k *Kernels, src []float32) {
	t.Helper()

	got, want := make([]uint16, len(src)), make([]uint16, len(src))
	k.encodeh(got, src)
	EncodeHalfGo(want, src)

	for i, v := range src {
		if !SameHalf(got[i], want[i]) {
			t.Errorf("%s encodeh(%g) = %#04x, want %#04x", k.name, v, got[i], want[i])
		}
	}
}

// TestKernelsHalf compares the float16 kernels of each kernel set with the pure-Go set,
// for lengths with and without a remainder of 8. EncodeHalf must give the same bits, also
// for the special values.
//
// Revisions:
//   - 2026-12-26 05:00: initial creation
func TestKernelsHalf(t *testing.T) {
	t.Parallel()

	var (
		ref     = GoKernels()
		rng     = rand.New(rand.NewPCG(3, 4))
		special = []float32{
			0, float32(math.Copysign(0, -1)), 1e-8, -3e-6, 6.1e-5, 65504, 65520, -7e4,
			float32(math.Inf(1)), float32(math.NaN()), 0.1, -2.5,
			1 + 0x1p-11, 1 + 3*0x1p-11, -(2 + 0x1p-10), 0x1p-25, 3 * 0x1p-25, 0x1p-15,
			0x1p-14 - 0x1p-25, 65519, -65520, 65535,
		}
	)

	for _, k := range AllKernels() {
		lengths := []int{0, 1, 7, 8, 9, 15, 16, 17, 24, 33, 64, 127, 128, 131, 384}
		for _, n := range lengths {
			var (
				stride = n + 5
				x      = RandomHalves(rng, 3*stride+n)
				w      = RandomSlice(rng, n)
				c      = [TileRows]float32(RandomSlice(rng, TileRows))
			)

			var got, want [TileRows]float32

			k.dot4h(x, stride, w, &got)
			ref.dot4h(x, stride, w, &want)

			if !CloseTo(got[:], want[:]) {
				t.Errorf("%s dot4h n=%d: got %v, want %v", k.name, n, got, want)
			}

			dstGot, dstWant := RandomSlice(rng, n), make([]float32, n)
			copy(dstWant, dstGot)
			k.axpy4h(dstGot, x, stride, &c)
			ref.axpy4h(dstWant, x, stride, &c)

			if !CloseTo(dstGot, dstWant) {
				t.Errorf("%s axpy4h n=%d", k.name, n)
			}

			CheckEncodeHalf(t, k, append(RandomSlice(rng, n), special...))
		}
	}
}

// BenchmarkDot4Half measures dot4h of each kernel set over the keys of one head of a full
// KV cache (BenchT positions, the rows BenchC apart, BenchHead values).
//
// Revisions:
//   - 2026-12-26 05:00: initial creation
func BenchmarkDot4Half(b *testing.B) {
	var (
		rng  = BenchRng()
		keys = RandomHalves(rng, BenchT*BenchC)
		q    = RandomSlice(rng, BenchHead)
		sums [TileRows]float32
	)

	for _, k := range AllKernels() {
		b.Run(k.Name(), func(b *testing.B) {
			b.SetBytes(int64(BenchT * BenchHead * HalfBytes))

			for b.Loop() {
				for j := 0; j < BenchT; j += TileRows {
					k.Dot4Half(keys[j*BenchC:], BenchC, q, &sums)
				}
			}
		})
	}
}

// BenchmarkAxpy4Half measures axpy4h of each kernel set over the values of one head of a
// full KV cache.
//
// Revisions:
//   - 2026-12-26 05:00: initial creation
func BenchmarkAxpy4Half(b *testing.B) {
	var (
		rng    = BenchRng()
		values = RandomHalves(rng, BenchT*BenchC)
		o      = make([]float32, BenchHead)
		c      = [TileRows]float32{0.1, 0.2, 0.3, 0.4}
	)

	for _, k := range AllKernels() {
		b.Run(k.Name(), func(b *testing.B) {
			b.SetBytes(int64(BenchT * BenchHead * HalfBytes))

			for b.Loop() {
				for j := 0; j < BenchT; j += TileRows {
					k.Axpy4Half(o, values[j*BenchC:], BenchC, &c)
				}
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
