package internal

// The random numbers of numpy.random.default_rng(seed) for a list of integers: the hash of
// SeedSequence (numpy/random/bit_generator.pyx) gives the start state of PCG64 (the
// generator pcg_setseq_128_xsl_rr_64 of O'Neill), and random() gives a float64 from 53
// bits. prepare_by_file.py of OpenWebText selects the documents of val.bin with
// default_rng([2357, file index]).random(n) < 0.0005; the same numbers give the same split.

import (
	"math/bits"
)

// The constants of the hash of SeedSequence: the start and the multiplier of the hash of
// the pool (A) and of generate_state (B), the multipliers of mix, the shift, and the
// number of 32-bit words of the pool.
//
// Revisions:
//   - 2026-12-30 14:41: initial creation
const (
	SeedInitA    = 0x43b0d7e5
	SeedMultA    = 0x931e8875
	SeedInitB    = 0x8b51f9dd
	SeedMultB    = 0x58f38ded
	SeedMixL     = 0xca01f9dd
	SeedMixR     = 0x4973f715
	SeedXShift   = 16
	SeedPoolSize = 4
)

// The 128-bit multiplier of the LCG of PCG64 (PCG_DEFAULT_MULTIPLIER_128), the right shift
// of the rotation of the output (XSL-RR), and the bits of the float64 of random().
//
// Revisions:
//   - 2026-12-30 14:41: initial creation
const (
	PCGMultHigh  = 0x2360ed051fc65da4
	PCGMultLow   = 0x4385df649fccf645
	PCGRotShift  = 58
	DoubleShift  = 11
	DoubleBits   = 53
	DoubleScale  = 1.0 / (1 << DoubleBits)
	StateWords64 = 4
	WordPairs    = 2
	WordBits     = 32
)

// PCG64 is the generator PCG64 of numpy: a 128-bit LCG (state and inc, each as high and low
// 64 bits) with the output XSL-RR. NewPCG64 makes it.
//
// Revisions:
//   - 2026-12-30 14:41: initial creation
type PCG64 struct {
	hi, lo       uint64
	incHi, incLo uint64
}

// NewPCG64 gives the generator of numpy.random.default_rng(seed) for a list of
// non-negative integers below 2^32 each, for example [2357, 0].
//
// Example:
//
//	g := internal.NewPCG64([]uint32{2357, 0})
//	x := g.Random() // 0.1926647608465457, as default_rng([2357, 0]).random()
//
// Revisions:
//   - 2026-12-30 14:41: initial creation
func NewPCG64(seed []uint32) *PCG64 {
	var (
		s = SeedState(seed)
		g = &PCG64{hi: 0, lo: 0, incHi: s[2]<<1 | s[3]>>63, incLo: s[3]<<1 | 1}
	)

	g.Step()

	var carry uint64

	g.lo, carry = bits.Add64(g.lo, s[1], 0)
	g.hi, _ = bits.Add64(g.hi, s[0], carry)
	g.Step()

	return g
}

// Step does one step of the LCG: state = state * multiplier + inc (mod 2^128).
//
// Benchmark: BenchmarkPCG64.
//
// Revisions:
//   - 2026-12-30 14:41: initial creation
func (g *PCG64) Step() {
	var (
		hi, lo = bits.Mul64(g.lo, PCGMultLow)
		carry  uint64
	)

	hi += g.hi*PCGMultLow + g.lo*PCGMultHigh
	g.lo, carry = bits.Add64(lo, g.incLo, 0)
	g.hi, _ = bits.Add64(hi, g.incHi, carry)
}

// Uint64 gives the next 64 random bits: a step, then XSL-RR of the new state.
//
// Benchmark: BenchmarkPCG64.
//
// Revisions:
//   - 2026-12-30 14:41: initial creation
func (g *PCG64) Uint64() uint64 {
	g.Step()

	return bits.RotateLeft64(g.hi^g.lo, -int(g.hi>>PCGRotShift))
}

// Random gives the next float64 in [0, 1), as random() of numpy: the top 53 bits of
// Uint64 divided by 2^53.
//
// Benchmark: BenchmarkPCG64.
//
// Revisions:
//   - 2026-12-30 14:41: initial creation
func (g *PCG64) Random() float64 {
	return float64(g.Uint64()>>DoubleShift) * DoubleScale
}

// SeedState gives generate_state(4, np.uint64) of SeedSequence(seed): the four 64-bit
// words of the start of PCG64 (state high, state low, inc high, inc low).
//
// No benchmark: one time for each file of OpenWebText.
//
// Revisions:
//   - 2026-12-30 14:41: initial creation
func SeedState(seed []uint32) [StateWords64]uint64 {
	var (
		pool  = SeedPool(seed)
		hash  = uint32(SeedInitB)
		words [WordPairs * StateWords64]uint32
		out   [StateWords64]uint64
	)

	for i := range words {
		v := pool[i%SeedPoolSize] ^ hash
		hash *= SeedMultB
		v *= hash
		v ^= v >> SeedXShift
		words[i] = v
	}

	for i := range out {
		out[i] = uint64(words[WordPairs*i]) | uint64(words[WordPairs*i+1])<<WordBits
	}

	return out
}

// SeedPool gives the pool of SeedSequence(seed) (mix_entropy): the hash of each word of the
// seed, then each word mixed with the hash of each other word, then the words of the seed
// after the pool size.
//
// No benchmark: one time for each file of OpenWebText.
//
// Revisions:
//   - 2026-12-30 14:41: initial creation
func SeedPool(seed []uint32) [SeedPoolSize]uint32 {
	var (
		pool [SeedPoolSize]uint32
		hash = uint32(SeedInitA)
	)

	for i := range pool {
		v := uint32(0)
		if i < len(seed) {
			v = seed[i]
		}

		pool[i] = HashMix(v, &hash)
	}

	for src := range pool {
		for dst := range pool {
			if src != dst {
				pool[dst] = Mix(pool[dst], HashMix(pool[src], &hash))
			}
		}
	}

	for src := SeedPoolSize; src < len(seed); src++ {
		for dst := range pool {
			pool[dst] = Mix(pool[dst], HashMix(seed[src], &hash))
		}
	}

	return pool
}

// HashMix is hashmix of SeedSequence: it hashes v with the running constant hash, and
// changes hash.
//
// Revisions:
//   - 2026-12-30 14:41: initial creation
func HashMix(v uint32, hash *uint32) uint32 {
	v ^= *hash
	*hash *= SeedMultA
	v *= *hash
	v ^= v >> SeedXShift

	return v
}

// Mix is mix of SeedSequence: it joins two words of the pool.
//
// Revisions:
//   - 2026-12-30 14:41: initial creation
func Mix(x, y uint32) uint32 {
	r := SeedMixL*x - SeedMixR*y
	r ^= r >> SeedXShift

	return r
}
