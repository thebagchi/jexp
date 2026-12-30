package parquet

import (
	"bytes"
	"encoding/binary"
	"errors"
	"math/rand/v2"
	"strconv"
	"testing"
)

// Letters are the bytes of the random literals.
//
// Revisions:
//   - 2026-12-30 14:50: initial creation
const (
	Letters = "abcdefghijklmnopqrstuvwxyz"
)

// SnapOp is one element of a test block: a literal (lit) or a copy (length, offset) of the
// kind tag.
//
// Revisions:
//   - 2026-12-30 14:50: initial creation
type SnapOp struct {
	lit    []byte
	tag    byte
	length int
	offset int
}

// EncodeOps gives the snappy block of the elements, and the result of a simple decoder
// that copies one byte at a time.
//
// No benchmark: a test helper.
//
// Revisions:
//   - 2026-12-30 14:50: initial creation
func EncodeOps(ops []SnapOp) ([]byte, []byte) {
	var (
		block []byte
		want  []byte
	)

	for _, op := range ops {
		if op.lit != nil {
			block = append(block, LiteralTag(len(op.lit))...)
			block = append(block, op.lit...)
			want = append(want, op.lit...)

			continue
		}

		block = append(block, CopyTag(op)...)

		for range op.length {
			want = append(want, want[len(want)-op.offset])
		}
	}

	return append(binary.AppendUvarint(nil, uint64(len(want))), block...), want
}

// LiteralTag gives the tag bytes of a literal of n bytes: the short form, or 1..4 bytes of
// length.
//
// No benchmark: a test helper.
//
// Revisions:
//   - 2026-12-30 14:50: initial creation
func LiteralTag(n int) []byte {
	if n-1 <= LiteralShort {
		return []byte{byte(n-1) << 2} //nolint:gosec // n-1 is at most LiteralShort
	}

	var extra []byte

	for v := n - 1; v > 0; v >>= 8 {
		extra = append(extra, byte(v))
	}

	tag := byte(LiteralShort+len(extra)) << 2 //nolint:gosec // 60..63

	return append([]byte{tag}, extra...)
}

// CopyTag gives the tag bytes of a copy.
//
// No benchmark: a test helper.
//
// Revisions:
//   - 2026-12-30 14:50: initial creation
func CopyTag(op SnapOp) []byte {
	var (
		length = byte(op.length-1) << 2 //nolint:gosec // the test lengths are 1..64
		offset = uint32(op.offset)      //nolint:gosec // the test offsets are 0..1<<31
	)

	switch op.tag {
	case TagCopy1:
		var (
			high = byte(offset>>8) << 5                 //nolint:gosec // offset < 2048
			low  = byte(offset)                         //nolint:gosec // the low byte
			size = byte(op.length-Copy1Min) << TagShift //nolint:gosec // length 4..11
		)

		return []byte{high | size | TagCopy1, low}
	case TagCopy2:
		low := uint16(offset) //nolint:gosec // offset < 1<<16

		return binary.LittleEndian.AppendUint16([]byte{length | TagCopy2}, low)
	}

	return binary.LittleEndian.AppendUint32([]byte{length | TagCopy4}, offset)
}

// RandomOps gives n random elements: literals of 1..300 bytes and copies of each kind,
// with offsets from 1 (an overlap) to the length of the result.
//
// No benchmark: a test helper.
//
// Revisions:
//   - 2026-12-30 14:50: initial creation
func RandomOps(rng *rand.Rand, n int) []SnapOp {
	var (
		ops   = []SnapOp{{lit: []byte("start of the block"), tag: 0, length: 0, offset: 0}}
		size  = len(ops[0].lit)
		kinds = []byte{TagCopy1, TagCopy2, TagCopy4}
	)

	for len(ops) < n {
		op := SnapOp{lit: nil, tag: kinds[rng.IntN(len(kinds))], length: 0, offset: 0}

		switch {
		case rng.IntN(3) == 0:
			op.lit = make([]byte, 1+rng.IntN(300))
			for i := range op.lit {
				op.lit[i] = Letters[rng.IntN(len(Letters))]
			}

			size += len(op.lit)
		case op.tag == TagCopy1:
			op.length, op.offset = Copy1Min+rng.IntN(8), 1+rng.IntN(min(size, 2047))
			size += op.length
		default:
			op.length, op.offset = 1+rng.IntN(64), 1+rng.IntN(size)
			size += op.length
		}

		ops = append(ops, op)
	}

	return ops
}

// TestSnappy checks Snappy against the simple decoder of EncodeOps: each kind of element,
// long literals (1, 2 and 3 bytes of length), copies with an overlap, and random blocks.
//
// Revisions:
//   - 2026-12-30 14:50: initial creation
func TestSnappy(t *testing.T) {
	t.Parallel()

	var (
		long = bytes.Repeat([]byte("0123456789"), 7000)
		sets = [][]SnapOp{
			{{lit: []byte("a"), tag: 0, length: 0, offset: 0}},
			{{lit: long[:61], tag: 0, length: 0, offset: 0}},
			{{lit: long[:300], tag: 0, length: 0, offset: 0}},
			{{lit: long, tag: 0, length: 0, offset: 0}},
			{
				{lit: []byte("ab"), tag: 0, length: 0, offset: 0},
				{lit: nil, tag: TagCopy1, length: 11, offset: 1},
				{lit: nil, tag: TagCopy2, length: 64, offset: 3},
				{lit: nil, tag: TagCopy4, length: 20, offset: 13},
				{lit: nil, tag: TagCopy2, length: 16, offset: 8},
				{lit: nil, tag: TagCopy1, length: 4, offset: 90},
			},
		}
		rng   = rand.New(rand.NewPCG(1, 2))
		check = func(name string, ops []SnapOp) {
			block, want := EncodeOps(ops)

			got := make([]byte, len(want))
			if err := Snappy(got, block); err != nil || !bytes.Equal(got, want) {
				t.Errorf("%s: %v, the result is not the same", name, err)
			}
		}
	)

	for i, ops := range sets {
		check("set "+strconv.Itoa(i), ops)
	}

	for i := range 50 {
		check("random "+strconv.Itoa(i), RandomOps(rng, 1+rng.IntN(200)))
	}
}

// TestSnappyErrors checks ErrFormat: a wrong length, a copy from before the start, an
// offset of 0, a cut literal, a cut copy, a cut length and too many bytes.
//
// Revisions:
//   - 2026-12-30 14:50: initial creation
func TestSnappyErrors(t *testing.T) {
	t.Parallel()

	var (
		lit  = SnapOp{lit: []byte("abcd"), tag: 0, length: 0, offset: 0}
		good = func(extra ...byte) []byte {
			block, _ := EncodeOps([]SnapOp{lit})

			return append(block, extra...)
		}
		cases = map[string][]byte{
			"before start": {4, 0x0e, 9, 0},
			"offset 0":     append(good(), CopyTag(SnapOp{nil, TagCopy2, 4, 0})...),
			"cut literal":  {8, 0x1c, 'a'},
			"cut copy":     append(good(), byte(TagCopy4)),
			"cut length":   {},
			"long length":  {8, 0xf8, 1},
			"more bytes":   good('x'),
		}
	)

	for name, block := range cases {
		n, _, err := SnappyLen(block)
		if err == nil {
			err = Snappy(make([]byte, n), block)
		}

		if !errors.Is(err, ErrFormat) {
			t.Errorf("%s: %v, want ErrFormat", name, err)
		}
	}

	block, _ := EncodeOps([]SnapOp{lit})
	if err := Snappy(make([]byte, 3), block); !errors.Is(err, ErrFormat) {
		t.Errorf("wrong dst length: %v, want ErrFormat", err)
	}
}

// BenchmarkSnappy measures Snappy on a random block with literals and copies of each kind.
//
// Revisions:
//   - 2026-12-30 14:50: initial creation
func BenchmarkSnappy(b *testing.B) {
	var (
		block, want = EncodeOps(RandomOps(rand.New(rand.NewPCG(3, 4)), 20000))
		dst         = make([]byte, len(want))
	)

	b.SetBytes(int64(len(want)))

	for b.Loop() {
		if err := Snappy(dst, block); err != nil {
			b.Fatal(err)
		}
	}
}
