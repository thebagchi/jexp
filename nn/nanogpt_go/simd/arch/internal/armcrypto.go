package internal

import (
	"encoding/hex"
	"math/big"
)

// The sizes of the crypto helpers: a SHA word, the words of a SHA state half, and the
// bits of a CRC.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
const (
	SHAWord  = 32
	SHAWords = 4
	CRCBits  = 32
)

// The third and the last word of a SHA state half: c and d, or g and h.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
const (
	SHAWordC = 2
	SHAWordD = 3
)

// The rotations of the SHA-256 functions Σ0 and Σ1.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
const (
	SHASigma0A = 2
	SHASigma0B = 13
	SHASigma0C = 22
	SHASigma1A = 6
	SHASigma1B = 11
	SHASigma1C = 25
)

// SM4Sbox is the S-box of SM4, entry 0 first.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
const (
	SM4Sbox = "d690e9fecce13db716b614c228fb2c052b679a762abe04c3aa441326498606999c4250f4" +
		"91ef987a33540b43edcfac62e4b31ca9c908e89580df94fa758f3fa64707a7fcf37317ba" +
		"83593c19e6854fa8686b81b27164da8bf8eb0f4b70569d351e240e5e6358d1a225227c3b" +
		"01217887d40046579fd327524c3602e7a0c4c89eeabf8ad240c738b5a3f7f2cef96115a1" +
		"e0ae5da49b341a55ad933230f58cb1e31df6e22e8266ca60c02923ab0d534e6fd5db3745" +
		"defd8e2f03ff6a726d6c5b518d1baf92bbddbc7f11d95c411f105ad80ac13188a5cd7bbd" +
		"2d74d012b8e5b4b08969974a0c96777e65b9f109c56ec68418f07dec3adc4d2079ee5f3e" +
		"d7cb3948"
)

// Sbox gives the SM4 S-box of a byte.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func Sbox(x V) V {
	table, _ := hex.DecodeString(SM4Sbox)

	return Stored(big.NewInt(int64(table[UInt(x).Int()])), ByteBits, KU)
}

// AESSubBytes gives the state with the S-box on each byte.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func AESSubBytes(x V) V {
	return SubBytes(x)
}

// AESInvSubBytes gives the state with the inverse S-box on each byte.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func AESInvSubBytes(x V) V {
	return InvSubBytes(x)
}

// AESShiftRows gives the state with row r rotated left by r columns.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func AESShiftRows(x V) V {
	return ShiftRows(x)
}

// AESInvShiftRows gives the state with row r rotated right by r columns.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func AESInvShiftRows(x V) V {
	return InvShiftRows(x)
}

// AESMixColumns gives the state with each column times the matrix of MixColumns.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func AESMixColumns(x V) V {
	return MixColumns(x)
}

// AESInvMixColumns gives the state with each column times the matrix of InvMixColumns.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func AESInvMixColumns(x V) V {
	return InvMixColumns(x)
}

// SHAchoose gives (x AND y) OR (NOT x AND z).
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func SHAchoose(x, y, z V) V {
	return ArmEor(ArmAnd(ArmEor(y, z), x), z)
}

// SHAparity gives x EOR y EOR z.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func SHAparity(x, y, z V) V {
	return ArmEor(ArmEor(x, y), z)
}

// SHAmajority gives the bits set in at least two of x, y and z.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func SHAmajority(x, y, z V) V {
	return ArmOr(ArmAnd(x, y), ArmAnd(ArmOr(x, y), z))
}

// SHAhashSIGMA0 gives Σ0 of SHA-256.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func SHAhashSIGMA0(x V) V {
	return ArmEor(ArmEor(ROR(x, SHASigma0A), ROR(x, SHASigma0B)), ROR(x, SHASigma0C))
}

// SHAhashSIGMA1 gives Σ1 of SHA-256.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func SHAhashSIGMA1(x V) V {
	return ArmEor(ArmEor(ROR(x, SHASigma1A), ROR(x, SHASigma1B)), ROR(x, SHASigma1C))
}

// SHAAdd gives the sum of words modulo 2^32.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func SHAAdd(xs ...V) V {
	sum := new(big.Int)
	for _, x := range xs {
		sum.Add(sum, x.Bits(SHAWord))
	}

	return Fit(IntV(sum, false), SHAWord)
}

// SHA256hash gives four rounds of SHA-256 on the state halves x (a..d) and y (e..f) with
// the words w: x when part1 (SHA256H), else y (SHA256H2).
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func SHA256hash(x, y, w V, part1 bool) V { //nolint:revive // as SHA256hash of the pseudocode
	word := func(v V, i int) V {
		return Elem(v, i, SHAWord)
	}

	for e := range SHAWords {
		var (
			chs = SHAchoose(word(y, 0), word(y, 1), word(y, SHAWordC))
			maj = SHAmajority(word(x, 0), word(x, 1), word(x, SHAWordC))
			t1  = SHAAdd(word(y, SHAWordD), SHAhashSIGMA1(word(y, 0)), chs, word(w, e))
		)

		x = SetElem(x, SHAWordD, SHAWord, SHAAdd(t1, word(x, SHAWordD)))
		y = SetElem(y, SHAWordD, SHAWord, SHAAdd(t1, SHAhashSIGMA0(word(x, 0)), maj))
		both := ROL(Concat(y, x), SHAWord)
		y, x = Slice(both, 2*ArmVBits-1, ArmVBits), Slice(both, ArmVBits-1, 0)
	}

	if part1 {
		return x
	}

	return y
}

// Poly32Mod2 gives the remainder of data divided by x^32 + poly over GF(2).
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func Poly32Mod2(data, poly V) V {
	var (
		d = data.Bits(data.w)
		p = poly.Bits(CRCBits)
	)

	for i := data.w - 1; i >= CRCBits; i-- {
		if d.Bit(i) == 1 {
			d.SetBit(d, i, 0)
			d.Xor(d, new(big.Int).Lsh(p, uint(i-CRCBits)))
		}
	}

	return Fit(IntV(d, false), CRCBits)
}
