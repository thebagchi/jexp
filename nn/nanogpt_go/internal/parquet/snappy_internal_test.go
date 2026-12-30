package parquet

import (
	"bytes"
	"encoding/binary"
	"errors"
	"math/rand/v2"
	"os"
	"strconv"
	"testing"

	"github.com/thebagchi/jexp/nn/nanogpt_go/internal/must"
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

// The bounds of the exhaustive tests: the offsets 1..TestOffsets, the lengths of
// TestCopyBack 1..TestLengths, the bytes before the copies (PrefixLen), the bytes of a
// literal after an element (it puts the element in Elements, not in Tail), and the largest
// result of FuzzSnappy.
//
// Revisions:
//   - 2026-12-30 18:31: initial creation
const (
	TestOffsets = 70
	TestLengths = 200
	PrefixLen   = 80
	AfterLen    = 20
	FuzzMax     = 1 << 20
)

// RefSnappy decodes a snappy block one byte at a time, with the checks of the format; it
// gives the result, or false for a block that is not correct. It is the reference of
// Snappy.
//
// No benchmark: a test helper.
//
// Revisions:
//   - 2026-12-30 18:31: initial creation
func RefSnappy(src []byte) ([]byte, bool) {
	n, k := binary.Uvarint(src)
	if k <= 0 || n > MaxPage {
		return nil, false
	}

	var (
		size = int(n)
		out  = make([]byte, 0, min(size, FuzzMax))
		ok   = true
	)

	for s := k; s < len(src) && ok; {
		if src[s]&0x03 == TagLiteral {
			out, s, ok = RefLiteral(out, src, s, size)
		} else {
			out, s, ok = RefCopy(out, src, s, size)
		}
	}

	return out, ok && len(out) == size
}

// RefCopy adds the copy element at src[s] to out, one byte at a time; size is the length
// of the result. It gives out, the position after the element, and false for a copy that
// is not correct.
//
// No benchmark: a test helper.
//
// Revisions:
//   - 2026-12-30 18:31: initial creation
func RefCopy(out, src []byte, s, size int) ([]byte, int, bool) {
	length, offset, s, ok := RefCopyOp(src, s)
	if !ok || offset <= 0 || offset > len(out) || length > size-len(out) {
		return nil, 0, false
	}

	for range length {
		out = append(out, out[len(out)-offset])
	}

	return out, s, true
}

// RefLiteral adds the literal at src[s] to out, one byte at a time; size is the length of
// the result. It gives out, the position after the literal, and false for a cut literal.
//
// No benchmark: a test helper.
//
// Revisions:
//   - 2026-12-30 18:31: initial creation
func RefLiteral(out, src []byte, s, size int) ([]byte, int, bool) {
	length := int(src[s]>>TagShift) + 1
	s++

	if length > LiteralShort+1 {
		extra := length - LiteralShort - 1
		if s+extra > len(src) {
			return nil, 0, false
		}

		length = 0
		for i := range extra {
			length |= int(src[s+i]) << (8 * i)
		}

		length, s = length+1, s+extra
	}

	if length > len(src)-s || length > size-len(out) {
		return nil, 0, false
	}

	for i := range length {
		out = append(out, src[s+i])
	}

	return out, s + length, true
}

// RefCopyOp reads the copy element at src[s] one byte at a time: its length, its offset,
// the position after it, and false for a cut element.
//
// No benchmark: a test helper.
//
// Revisions:
//   - 2026-12-30 18:31: initial creation
func RefCopyOp(src []byte, s int) (int, int, int, bool) {
	var (
		tag   = src[s]
		bytes = map[byte]int{TagCopy1: 1, TagCopy2: 2, TagCopy4: 4}[tag&0x03]
	)

	if s+1+bytes > len(src) {
		return 0, 0, 0, false
	}

	offset := 0
	for i := range bytes {
		offset |= int(src[s+1+i]) << (8 * i)
	}

	if tag&0x03 == TagCopy1 {
		return int(tag>>2&7) + 4, int(tag>>5)<<8 | offset, s + 2, true
	}

	return int(tag>>2) + 1, offset, s + 1 + bytes, true
}

// TestSnappyCopies checks Snappy on each copy kind at each offset 1..TestOffsets and each
// length of the kind, and on literals of 1..TestLengths bytes: each element after
// PrefixLen bytes of a literal, as the last element (Tail, the slow paths) and with a
// literal after it (Elements, the fast paths).
//
// Revisions:
//   - 2026-12-30 18:31: initial creation
func TestSnappyCopies(t *testing.T) {
	t.Parallel()

	var (
		rng    = rand.New(rand.NewPCG(5, 6))
		prefix = SnapOp{lit: RandomText(rng, PrefixLen), tag: 0, length: 0, offset: 0}
		after  = SnapOp{lit: RandomText(rng, AfterLen), tag: 0, length: 0, offset: 0}
		kinds  = map[byte][2]int{
			TagCopy1: {Copy1Min, Copy1Min + 7},
			TagCopy2: {1, 64},
			TagCopy4: {1, 64},
		}
	)

	for tag, lengths := range kinds {
		for offset := 1; offset <= TestOffsets; offset++ {
			for length := lengths[0]; length <= lengths[1]; length++ {
				op := SnapOp{lit: nil, tag: tag, length: length, offset: offset}
				CheckOps(t, []SnapOp{prefix, op})
				CheckOps(t, []SnapOp{prefix, op, after})
			}
		}
	}

	for n := 1; n <= TestLengths; n++ {
		op := SnapOp{lit: RandomText(rng, n), tag: 0, length: 0, offset: 0}
		CheckOps(t, []SnapOp{prefix, op})
		CheckOps(t, []SnapOp{prefix, op, after})
	}
}

// CheckOps checks Snappy and RefSnappy on the block of ops against the result of
// EncodeOps.
//
// No benchmark: a test helper.
//
// Revisions:
//   - 2026-12-30 18:31: initial creation
func CheckOps(t *testing.T, ops []SnapOp) {
	t.Helper()

	var (
		block, want = EncodeOps(ops)
		got         = make([]byte, len(want))
		ref, ok     = RefSnappy(block)
	)

	if err := Snappy(got, block); err != nil || !bytes.Equal(got, want) {
		t.Fatalf("%+v: %v, the result is not the same", ops[1:], err)
	}

	if !ok || !bytes.Equal(ref, want) {
		t.Fatalf("%+v: the reference is not the same", ops[1:])
	}
}

// RandomText gives n random letters.
//
// No benchmark: a test helper.
//
// Revisions:
//   - 2026-12-30 18:31: initial creation
func RandomText(rng *rand.Rand, n int) []byte {
	text := make([]byte, n)
	for i := range text {
		text[i] = Letters[rng.IntN(len(Letters))]
	}

	return text
}

// TestCopyBack checks CopyBack (and LongCopy, Widen) against a copy of one byte at a time,
// at each offset 1..TestOffsets, each length 1..TestLengths and 0..FastLen bytes of room
// after the copy.
//
// Revisions:
//   - 2026-12-30 18:31: initial creation
func TestCopyBack(t *testing.T) {
	t.Parallel()

	rng := rand.New(rand.NewPCG(7, 8))

	for offset := 1; offset <= TestOffsets; offset++ {
		for length := 1; length <= TestLengths; length++ {
			CheckCopyBack(t, rng, offset, length)
		}
	}
}

// CheckCopyBack checks CopyBack of length bytes from offset bytes back, after
// max(offset, PrefixLen) random bytes, with 0..FastLen bytes of room after the copy.
//
// No benchmark: a test helper.
//
// Revisions:
//   - 2026-12-30 18:31: initial creation
func CheckCopyBack(t *testing.T, rng *rand.Rand, offset, length int) {
	t.Helper()

	start := max(offset, PrefixLen)

	for room := 0; room <= FastLen; room++ {
		var (
			got  = append(RandomText(rng, start), make([]byte, length+room)...)
			want = bytes.Clone(got)
		)

		for i := start; i < start+length; i++ {
			want[i] = want[i-offset]
		}

		end, err := CopyBack(got, start, offset, length)
		if err != nil || end != start+length || !bytes.Equal(got[:end], want[:end]) {
			t.Fatalf("offset %d, length %d, room %d: %v, end %d", offset, length, room,
				err, end)
		}
	}
}

// FuzzSnappy checks Snappy against RefSnappy on any block: the same result, or ErrFormat
// for each block that the reference rejects. The seeds are the blocks of TestSnappy.
//
// Revisions:
//   - 2026-12-30 18:31: initial creation
func FuzzSnappy(f *testing.F) {
	rng := rand.New(rand.NewPCG(9, 10))
	for range 20 {
		block, _ := EncodeOps(RandomOps(rng, 1+rng.IntN(40)))
		f.Add(block)
	}

	f.Fuzz(CheckFuzz)
}

// CheckFuzz checks Snappy against RefSnappy on block (FuzzSnappy); a block with a result of
// more than FuzzMax bytes only checks SnappyLen.
//
// No benchmark: a test helper.
//
// Revisions:
//   - 2026-12-30 18:31: initial creation
func CheckFuzz(t *testing.T, block []byte) {
	want, ok := RefSnappy(block)

	n, _, err := SnappyLen(block)
	if err != nil || n > FuzzMax {
		if err != nil && ok {
			t.Fatalf("SnappyLen: %v, the reference decodes it", err)
		}

		return
	}

	got := make([]byte, n)

	err = Snappy(got, block)
	if ok != (err == nil) || (err != nil && !errors.Is(err, ErrFormat)) {
		t.Fatalf("Snappy: %v, the reference: %v", err, ok)
	}

	if ok && !bytes.Equal(got, want) {
		t.Fatal("the result is not the same as the reference")
	}
}

// RealBlocks is the most bytes of the snappy blocks of RealPages (after the decoding).
//
// Revisions:
//   - 2026-12-30 18:31: initial creation
const (
	RealBlocks = 64 << 20
)

// SnapBlock is a snappy block of a page and the length of its result.
//
// Revisions:
//   - 2026-12-30 18:31: initial creation
type SnapBlock struct {
	data []byte
	size int
}

// RealPages gives the snappy blocks of the pages of the text column of the file path (the
// dictionary pages and the values of the data pages), RealBlocks bytes of results at most.
//
// No benchmark: a test helper.
//
// Revisions:
//   - 2026-12-30 18:31: initial creation
func RealPages(tb testing.TB, path string) []SnapBlock {
	tb.Helper()

	var (
		p      = must.Get(Open(path)).Of(tb)
		blocks []SnapBlock
		total  = 0
	)

	must.Close(tb, p)

	col, maxDef, err := FindColumn(p.meta.schema, TestColumn)
	must.OK(tb, err)

	for _, g := range p.meta.groups {
		r := NewChunkReader(p, g.chunks[col], maxDef)
		for r.pos < r.end && total < RealBlocks {
			h, data, err := r.NextPage()
			must.OK(tb, err)

			head := int64(0)
			if h.typ == PageDataV2 {
				head = h.repBytes + h.defBytes
			}

			if g.chunks[col].codec != CodecSnappy || h.uncompressed {
				continue
			}

			blocks = append(blocks, SnapBlock{
				data: bytes.Clone(data[head:]),
				size: int(h.rawSize - head),
			})
			total += int(h.rawSize - head)
		}
	}

	return blocks
}

// BenchmarkSnappy measures Snappy on a random block with literals and copies of each kind,
// and on the snappy blocks of the file of EnvParquet (RealPages) when it is set.
//
// Revisions:
//   - 2026-12-30 14:50: initial creation
//   - 2026-12-30 18:31: the blocks of the real file
func BenchmarkSnappy(b *testing.B) {
	b.Run("random", func(b *testing.B) {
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
	})

	path := os.Getenv(EnvParquet)
	if path == "" {
		return
	}

	b.Run("real", func(b *testing.B) {
		var (
			blocks = RealPages(b, path)
			dst    []byte
			size   = 0
		)

		for _, block := range blocks {
			size += block.size
		}

		b.SetBytes(int64(size))

		for b.Loop() {
			for _, block := range blocks {
				if cap(dst) < block.size {
					dst = make([]byte, block.size)
				}

				if err := Snappy(dst[:block.size], block.data); err != nil {
					b.Fatal(err)
				}
			}
		}
	})
}
