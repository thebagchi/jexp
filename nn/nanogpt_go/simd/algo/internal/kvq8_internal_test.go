package internal

import (
	"math/rand/v2"
	"testing"
)

// RandomQRows gives rows of n random values as Q8 blocks (EncodeBlocksGo).
//
// Revisions:
//   - 2026-12-27 06:00: initial creation
func RandomQRows(rng *rand.Rand, rows, n int) QRows {
	var (
		q      = make([]byte, rows*n)
		scales = make([]float32, rows*n/QBlock8)
		sums   = make([]int32, len(scales))
	)

	EncodeBlocksGo(q, scales, sums, RandomSlice(rng, rows*n))

	return NewQRows(q, scales, n)
}

// RandomQVector gives a QVector of n random values.
//
// Revisions:
//   - 2026-12-27 06:00: initial creation
func RandomQVector(rng *rand.Rand, n int) QVector {
	var v QVector

	v.Set(GoKernels(), RandomSlice(rng, n))

	return v
}

// CheckRowsQ8 compares DotRowsQ8 and AxpyRowsQ8 of k with DotRowQ8 and AxpyRowsQ8Go on
// rows Q8 rows of n values.
//
// Revisions:
//   - 2026-12-27 06:00: initial creation
func CheckRowsQ8(t *testing.T, k *Kernels, rows, n int) {
	t.Helper()

	var (
		rng  = rand.New(rand.NewPCG(7, 8))
		r    = RandomQRows(rng, rows, n)
		x    = RandomQVector(rng, n)
		p    = RandomSlice(rng, rows)
		got  = RandomSlice(rng, rows)
		want = make([]float32, rows)
		a    QDotArgs
	)

	k.DotRowsQ8(&a, got, r, x)

	for j := range want {
		want[j] = DotRowQ8(r.Part(j, j+1), x)
	}

	if !CloseTo(got, want) {
		t.Errorf("%s DotRowsQ8 rows=%d n=%d: got %v, want %v", k.name, rows, n, got, want)
	}

	oGot, oWant := RandomSlice(rng, n), make([]float32, n)
	copy(oWant, oGot)
	k.AxpyRowsQ8(oGot, r, p)
	AxpyRowsQ8Go(oWant, r, p)

	if !CloseTo(oGot, oWant) {
		t.Errorf("%s AxpyRowsQ8 rows=%d n=%d", k.name, rows, n)
	}
}

// TestKernelsQ8Rows compares the Q8 row kernels of each kernel set with the pure-Go
// versions, for row counts with and without a remainder of 4 and rows of 1..6 blocks.
//
// Revisions:
//   - 2026-12-27 06:00: initial creation
func TestKernelsQ8Rows(t *testing.T) {
	t.Parallel()

	for _, k := range AllKernels() {
		for _, n := range []int{32, 64, 96, 128, 192} {
			for _, rows := range []int{0, 1, 3, 4, 5, 9, 17} {
				CheckRowsQ8(t, k, rows, n)
			}
		}
	}
}

// BenchmarkDotRowsQ8 measures DotRowsQ8 of each kernel set over the keys of one head of a
// full Q8 KV cache (BenchT rows of BenchHead values, one after the other).
//
// Revisions:
//   - 2026-12-27 06:00: initial creation
func BenchmarkDotRowsQ8(b *testing.B) {
	var (
		rng    = BenchRng()
		keys   = RandomQRows(rng, BenchT, BenchHead)
		x      = RandomQVector(rng, BenchHead)
		scores = make([]float32, BenchT)
		a      QDotArgs
	)

	for _, k := range AllKernels() {
		b.Run(k.Name(), func(b *testing.B) {
			b.SetBytes(int64(len(keys.q) + len(keys.scales)*BytesPerFloat))

			for b.Loop() {
				k.DotRowsQ8(&a, scores, keys, x)
			}
		})
	}
}

// BenchmarkAxpyRowsQ8 measures AxpyRowsQ8 of each kernel set over the values of one head
// of a full Q8 KV cache.
//
// Revisions:
//   - 2026-12-27 06:00: initial creation
func BenchmarkAxpyRowsQ8(b *testing.B) {
	var (
		rng    = BenchRng()
		values = RandomQRows(rng, BenchT, BenchHead)
		o      = make([]float32, BenchHead)
		p      = RandomSlice(rng, BenchT)
	)

	for _, k := range AllKernels() {
		b.Run(k.Name(), func(b *testing.B) {
			b.SetBytes(int64(len(values.q) + len(values.scales)*BytesPerFloat))

			for b.Loop() {
				k.AxpyRowsQ8(o, values, p)
			}
		})
	}
}
