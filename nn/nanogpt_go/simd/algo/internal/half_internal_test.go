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
// values.
//
// Revisions:
//   - 2026-12-26 05:00: initial creation
//   - 2026-12-27 00:30: the kernels of all rows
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
