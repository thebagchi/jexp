package internal

import (
	"math/big"
	"slices"
)

// The Go types of the intrinsics: the vectors (__m64 to __m512 of any element type) as
// their bytes in memory order, and the 16-bit floats as their bits.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
type (
	// M64 is a vector of 64 bits (__m64).
	M64 [8]byte
	// M128 is a vector of 128 bits (__m128, __m128d, __m128i, __m128h, __m128bh).
	M128 [16]byte
	// M256 is a vector of 256 bits (__m256, __m256d, __m256i, __m256h, __m256bh).
	M256 [32]byte
	// M512 is a vector of 512 bits (__m512, __m512d, __m512i, __m512h, __m512bh).
	M512 [64]byte
	// F16 is a half-precision float (_Float16).
	F16 uint16
	// BF16 is a bfloat16 (__bf16).
	BF16 uint16
)

// Mem is the memory that a pointer argument of an intrinsic points to: the bytes from
// the address on. The pseudocode counts addresses in bits.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
type Mem struct {
	buf []byte
}

// Ptr gives the address of the first byte of the memory.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func Ptr(buf []byte) V {
	v := N(0)
	v.mem = &Mem{buf: buf}

	return v
}

// LoadK gives the bits hi..lo of memory (MEM[hi:lo]) as kind k; bits past the end of
// the memory read as zero.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func LoadK(hi, lo V, k Kind) V {
	var (
		h, l = Num(hi).n.Int64(), Num(lo).n.Int64()
		m    = lo.mem
	)

	if m == nil {
		m = hi.mem
	}

	if m == nil || h < l || l < 0 {
		return Stored(new(big.Int), int(max(h-l+1, 0)), k)
	}

	var (
		first = int(l / ByteBits)
		last  = min(int(h/ByteBits), len(m.buf)-1)
		n     = new(big.Int)
	)

	for i := last; i >= first; i-- {
		n.Lsh(n, ByteBits)
		n.Or(n, big.NewInt(int64(m.buf[i])))
	}

	return Stored(n.Rsh(n, uint(l%ByteBits)), int(h-l+1), k)
}

// StoreK writes x to bits hi..lo of memory (MEM[hi:lo] := x), a float in format k;
// bits past the end of the memory are not written.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func StoreK(hi, lo, x V, k Kind) {
	var (
		h, l = Num(hi).n.Int64(), Num(lo).n.Int64()
		m    = lo.mem
	)

	if m == nil {
		m = hi.mem
	}

	if m == nil || h < l || l < 0 {
		return
	}

	var (
		w    = int(h - l + 1)
		bits = x.Encode(w, k)
	)

	for b := range w {
		at := int(l) + b
		if at/ByteBits >= len(m.buf) {
			break
		}

		mask := byte(1) << (at % ByteBits)
		if bits.Bit(b) == 1 {
			m.buf[at/ByteBits] |= mask
		} else {
			m.buf[at/ByteBits] &^= mask
		}
	}
}

// FromBytes gives the stored value of a vector in memory order, of kind k.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func FromBytes(b []byte, k Kind) V {
	le := slices.Clone(b)
	slices.Reverse(le)

	return Stored(new(big.Int).SetBytes(le), len(b)*ByteBits, k)
}

// ToBytes writes the value into the bytes of a vector, a float in format k.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func ToBytes(v V, b []byte, k Kind) {
	be := v.Encode(len(b)*ByteBits, k).FillBytes(make([]byte, len(b)))
	slices.Reverse(be)
	copy(b, be)
}

// FromUint gives the stored value of a scalar of w bits and kind k.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func FromUint(x uint64, w int, k Kind) V {
	return Stored(new(big.Int).SetUint64(x), w, k)
}

// ToUint gives the bits of the value as a scalar of w bits, a float in format k.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func ToUint(v V, w int, k Kind) uint64 {
	return v.Encode(w, k).Uint64()
}

// ToM64 gives the value as an __m64.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func ToM64(v V, k Kind) M64 {
	var out M64

	ToBytes(v, out[:], k)

	return out
}

// ToM128 gives the value as a 128-bit vector.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func ToM128(v V, k Kind) M128 {
	var out M128

	ToBytes(v, out[:], k)

	return out
}

// ToM256 gives the value as a 256-bit vector.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func ToM256(v V, k Kind) M256 {
	var out M256

	ToBytes(v, out[:], k)

	return out
}

// ToM512 gives the value as a 512-bit vector.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func ToM512(v V, k Kind) M512 {
	var out M512

	ToBytes(v, out[:], k)

	return out
}
