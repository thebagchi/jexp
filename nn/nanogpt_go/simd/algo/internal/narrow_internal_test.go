package internal

import (
	"bytes"
	"encoding/binary"
	"math"
	"math/rand/v2"
	"testing"
)

// The test values of NarrowU16: the lengths 0..NarrowMaxLen (all tails of the loop steps,
// and more than two steps), the guard byte after dst, and the size of the benchmark (the
// tokens of a long document).
//
// Revisions:
//   - 2026-12-30 18:32: initial creation
const (
	NarrowMaxLen = 70
	NarrowGuard  = 0xaa
	NarrowBench  = 4096
)

// NarrowEdges gives the values 0..65535 at the edges of the range and of the signed
// 16-bit range (the bias of PACKSSDW).
//
// No benchmark: a test helper.
//
// Revisions:
//   - 2026-12-30 18:32: initial creation
func NarrowEdges() []int32 {
	return []int32{0, 1, math.MaxInt16, math.MaxInt16 + 1, math.MaxUint16 - 1, math.MaxUint16}
}

// NarrowBad gives the values out of the range 0..65535.
//
// No benchmark: a test helper.
//
// Revisions:
//   - 2026-12-30 18:32: initial creation
func NarrowBad() []int32 {
	return []int32{
		math.MaxUint16 + 1, -1, math.MinInt32, math.MaxInt32, math.MinInt16, 1 << 20,
		-math.MaxUint16 - 1,
	}
}

// NarrowReference is narrowU16 with one value at a time: the bytes and the check.
//
// No benchmark: a test helper.
//
// Revisions:
//   - 2026-12-30 18:32: initial creation
func NarrowReference(src []int32) ([]byte, bool) {
	var (
		dst = make([]byte, 0, U16Bytes*len(src))
		ok  = true
	)

	for _, v := range src {
		ok = ok && v >= 0 && v <= math.MaxUint16
		dst = binary.LittleEndian.AppendUint16(dst, uint16(v)) //nolint:gosec // low bits
	}

	return dst, ok
}

// NarrowValues gives n random values 0..65535 with the edge values at random places.
//
// No benchmark: a test helper.
//
// Revisions:
//   - 2026-12-30 18:32: initial creation
func NarrowValues(rng *rand.Rand, n int) []int32 {
	var (
		src   = make([]int32, n)
		edges = NarrowEdges()
	)

	for i := range src {
		src[i] = rng.Int32N(math.MaxUint16 + 1)
		if rng.IntN(4) == 0 {
			src[i] = edges[rng.IntN(len(edges))]
		}
	}

	return src
}

// CheckNarrowSet runs k.NarrowU16 on src and compares it with NarrowReference: the result,
// the bytes for values in the range, and the guard byte after dst.
//
// No benchmark: a test helper.
//
// Revisions:
//   - 2026-12-30 18:32: initial creation
func CheckNarrowSet(t *testing.T, k *Kernels, src []int32) {
	t.Helper()

	var (
		want, ok = NarrowReference(src)
		dst      = bytes.Repeat([]byte{NarrowGuard}, U16Bytes*len(src)+1)
		got      = k.NarrowU16(dst[:U16Bytes*len(src)], src)
	)

	switch {
	case got != ok:
		t.Fatalf("%s, %d values: %v, want %v (%v)", k.Name(), len(src), got, ok, src)
	case ok && !bytes.Equal(dst[:len(want)], want):
		t.Fatalf("%s, %d values: % x, want % x", k.Name(), len(src), dst[:len(want)], want)
	case dst[len(want)] != NarrowGuard:
		t.Fatalf("%s, %d values: a write after dst", k.Name(), len(src))
	}
}

// TestNarrowU16 checks each kernel set against NarrowReference: all lengths up to
// NarrowMaxLen and a long one, the edges of the range, each bad value at each place, and a
// panic for a short dst.
//
// Revisions:
//   - 2026-12-30 18:32: initial creation
func TestNarrowU16(t *testing.T) {
	t.Parallel()

	rng := rand.New(rand.NewPCG(23, 24))

	for _, k := range AllKernels() {
		for n := 0; n <= NarrowMaxLen; n++ {
			src := NarrowValues(rng, n)
			CheckNarrowSet(t, k, src)

			for i := range src {
				for _, bad := range NarrowBad() {
					old := src[i]
					src[i] = bad
					CheckNarrowSet(t, k, src)
					src[i] = old
				}
			}
		}

		CheckNarrowSet(t, k, NarrowValues(rng, NarrowBench+NarrowBlock+3))

		if !NarrowPanics(k) {
			t.Errorf("%s: no panic for a short dst", k.Name())
		}
	}
}

// NarrowPanics tells if k.NarrowU16 panics for a dst one byte too short.
//
// No benchmark: a test helper.
//
// Revisions:
//   - 2026-12-30 18:32: initial creation
func NarrowPanics(k *Kernels) bool {
	panicked := true

	func() {
		defer func() {
			_ = recover()
		}()

		src := make([]int32, NarrowBlock)
		k.NarrowU16(make([]byte, U16Bytes*len(src)-1), src)

		panicked = false
	}()

	return panicked
}

// BenchmarkNarrowU16 measures each kernel set on NarrowBench values (the bytes are those
// of the int32 values).
//
// Revisions:
//   - 2026-12-30 18:32: initial creation
func BenchmarkNarrowU16(b *testing.B) {
	var (
		src = NarrowValues(BenchRng(), NarrowBench)
		dst = make([]byte, U16Bytes*len(src))
	)

	for _, k := range AllKernels() {
		b.Run(k.Name(), func(b *testing.B) {
			b.SetBytes(int64(len(src) * 4))

			for b.Loop() {
				if !k.NarrowU16(dst, src) {
					b.Fatal("out of the range")
				}
			}
		})
	}
}
