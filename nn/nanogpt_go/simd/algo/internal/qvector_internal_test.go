package internal

import (
	"bytes"
	"encoding/binary"
	"math"
	"math/rand/v2"
	"slices"
	"strconv"
	"testing"
)

// TestDot4Int compares the integer dot4 kernel of each kernel set, and DotRowInt, with a
// float64 sum of the decoded weights times the decoded x, for Q8, Q4 and Q1 and several
// widths. It also checks the error against the float32 x: at most half a step of x for
// each value.
//
// Revisions:
//   - 2026-12-22 13:32: initial creation
//   - 2026-12-22 14:10: integer dot products for Q1_0, and an --int8 table
//   - 2026-12-23 17:46: integer dot4 writes the sums into the output
//   - 2026-12-25 00:30: QVector.Set and SetPart with a kernel set
func TestDot4Int(t *testing.T) {
	t.Parallel()

	rng := rand.New(rand.NewPCG(3, 4))

	for _, kind := range QKinds() {
		block, _ := kind.QInfo()

		for _, cols := range []int{block, 3 * block, 768, 3072} {
			m, err := Quantize(kind, RandomSlice(rng, 8*cols), 8, cols)
			if err != nil {
				t.Fatal(err)
			}

			var (
				x = RandomSlice(rng, cols)
				v QVector
			)

			v.Set(GoKernels(), x)

			var (
				want     = NewIntWant(m, x, v)
				exact, _ = DecodedDots(m, x)
			)

			for r := range m.rows {
				want.Check(t, "DotRowInt", float64(m.DotRowInt(r, v)), r)

				d, bound := math.Abs(want.dots[r]-exact[r]), want.bounds[r]
				if d > bound {
					t.Fatalf("%v row %d: error %g > %g", kind, r, d, bound)
				}
			}

			for _, k := range AllKernels() {
				want.CheckKernel(t, k, m, v)
			}
		}
	}
}

// IntWant holds for each row of a matrix: the float64 dot of the decoded weights with
// the decoded QVector, the sum of the sizes of its products, and the largest error
// against the float32 x (half a step of x for each value).
//
// Revisions:
//   - 2026-12-22 13:32: initial creation
type IntWant struct {
	dots   []float64
	sizes  []float64
	bounds []float64
}

// NewIntWant gives the IntWant of m with x and its QVector v.
//
// Revisions:
//   - 2026-12-22 13:32: initial creation
func NewIntWant(m *QMatrix, x []float32, v QVector) IntWant {
	var (
		dots   = make([]float64, m.rows)
		sizes  = make([]float64, m.rows)
		bounds = make([]float64, m.rows)
		w      = make([]float32, m.cols)
	)

	for r := range m.rows {
		m.DecodeRow(w, r, 0)

		for j, wj := range w {
			var (
				d  = float64(v.scales[j/QBlock8])
				xj = d * float64(int8(v.q[j])) //nolint:gosec // int8 bits
				p  = float64(wj) * xj
			)

			dots[r] += p
			sizes[r] += math.Abs(p)
			bounds[r] += math.Abs(float64(wj)) * (d/2 + 1e-6*math.Abs(float64(x[j])))
		}
	}

	return IntWant{
		dots:   dots,
		sizes:  sizes,
		bounds: bounds,
	}
}

// Check fails the test if got is not the dot of row r, with the tolerance QuantTol of its
// size.
//
// Revisions:
//   - 2026-12-22 13:32: initial creation
func (w IntWant) Check(t *testing.T, name string, got float64, r int) {
	t.Helper()

	if math.Abs(got-w.dots[r]) > QuantTol*w.sizes[r] {
		t.Fatalf("%s: %g, want %g", name, got, w.dots[r])
	}
}

// CheckKernel checks the integer dot4 of k for each 4 rows of m and v against w: with the
// arguments of Dot4IntArgs, and with the arguments of the rows before moved by NextRows
// and SetIntX.
//
// Revisions:
//   - 2026-12-23 17:46: initial creation
func (w IntWant) CheckKernel(t *testing.T, k *Kernels, m *QMatrix, v QVector) {
	t.Helper()

	var (
		moved QDotArgs
		msums [TileRows]float32
	)

	m.Dot4IntArgs(&moved, 0, v, &msums)

	for r := 0; r+TileRows <= m.rows; r += TileRows {
		var (
			a    QDotArgs
			sums [TileRows]float32
		)

		m.Dot4IntArgs(&a, r, v, &sums)
		k.Dot4Int(&a)

		if r > 0 {
			moved.NextRows()
		}

		moved.SetIntX(v, &msums)
		k.Dot4Int(&moved)

		for i, s := range sums {
			w.Check(t, k.Name(), float64(s), r+i)

			if msums[i] != s {
				t.Fatalf("%s row %d: moved %g, not %g", k.Name(), r+i, msums[i], s)
			}
		}
	}
}

// TestQVector checks Set (the blocks of EncodeQ8 and SumQ8), Part and the panics for sizes
// that do not fit.
//
// Revisions:
//   - 2026-12-22 13:32: initial creation
//   - 2026-12-23 19:48: GELU and the Q8 blocks of c_proj in the parts of c_fc
//   - 2026-12-24 01:41: the sums of the blocks of x for the Q1 integer kernel
//   - 2026-12-25 00:30: QVector.Set and SetPart with a kernel set
func TestQVector(t *testing.T) {
	t.Parallel()

	var (
		x    = RandomSlice(rand.New(rand.NewPCG(5, 6)), 3*QBlock8)
		v    QVector
		want = make([]byte, QBlock8)
	)

	v.Set(GoKernels(), make([]float32, 5*QBlock8))
	v.Set(GoKernels(), x)

	if v.Len() != len(x) || len(v.scales) != 3 {
		t.Fatalf("Len %d, %d scales", v.Len(), len(v.scales))
	}

	for b := range 3 {
		d := EncodeQ8(x[b*QBlock8:(b+1)*QBlock8], want)
		if d != v.scales[b] || !slices.Equal(want, v.q[b*QBlock8:(b+1)*QBlock8]) ||
			v.sums[b] != SumQ8(want) {
			t.Fatalf("block %d differs from EncodeQ8 and SumQ8", b)
		}
	}

	CheckPart(t, v)
	CheckSetPart(t, x, v)

	CheckQVectorPanics(t, v)
}

// CheckPart checks that Part of the blocks 1 and 2 of v (3 blocks) shares the values, the
// scales and the sums of v.
//
// Revisions:
//   - 2026-12-24 01:41: initial creation
func CheckPart(t *testing.T, v QVector) {
	t.Helper()

	p := v.Part(QBlock8, 3*QBlock8)
	if p.Len() != 2*QBlock8 || p.scales[0] != v.scales[1] || p.q[0] != v.q[QBlock8] ||
		len(p.sums) != 2 || p.sums[0] != v.sums[1] {
		t.Fatal("Part")
	}
}

// CheckSetPart checks that SetLen and SetPart of the parts of x in another order give v
// (Set of x).
//
// Revisions:
//   - 2026-12-23 19:48: initial creation
//   - 2026-12-24 01:41: the sums of the blocks of x for the Q1 integer kernel
//   - 2026-12-25 00:30: QVector.Set and SetPart with a kernel set
func CheckSetPart(t *testing.T, x []float32, v QVector) {
	t.Helper()

	var w QVector

	w.SetLen(len(x))
	w.SetPart(GoKernels(), x[QBlock8:], QBlock8)
	w.SetPart(GoKernels(), x[:QBlock8], 0)

	if !slices.Equal(w.q, v.q) || !slices.Equal(w.scales, v.scales) ||
		!slices.Equal(w.sums, v.sums) {
		t.Fatal("SetPart differs from Set")
	}
}

// CheckQVectorPanics checks that Set, Part, SetLen, SetPart and Dot4IntArgs panic for
// sizes and kinds that do not fit.
//
// Revisions:
//   - 2026-12-22 13:32: initial creation
//   - 2026-12-22 14:10: integer dot products for Q1_0, and an --int8 table
//   - 2026-12-23 17:46: integer dot4 writes the sums into the output
//   - 2026-12-23 19:48: GELU and the Q8 blocks of c_proj in the parts of c_fc
//   - 2026-12-25 00:30: QVector.Set and SetPart with a kernel set
func CheckQVectorPanics(t *testing.T, v QVector) {
	t.Helper()

	// x has 3 blocks, the rows 2
	m, err := Quantize(QKindQ8, make([]float32, TileRows*2*QBlock8), TileRows, 2*QBlock8)
	if err != nil {
		t.Fatal(err)
	}

	for name, f := range map[string]func(){
		"Set": func() {
			v.Set(GoKernels(), make([]float32, QBlock8+1))
		},
		"Part": func() {
			v.Part(1, QBlock8)
		},
		"SetLen": func() {
			v.SetLen(QBlock8 + 1)
		},
		"SetPart": func() {
			v.SetPart(GoKernels(), make([]float32, QBlock8), v.Len())
		},
		"Args": func() {
			m.Dot4IntArgs(new(QDotArgs), 0, v, new([TileRows]float32))
		},
		"NextRows": func() {
			a := m.LastIntArgs()
			a.NextRows()
		},
		"SetIntX": func() {
			a := m.LastIntArgs()
			a.SetIntX(v, new([TileRows]float32))
		},
	} {
		if !Panics(f) {
			t.Fatalf("%s does not panic", name)
		}
	}
}

// LastIntArgs gives the integer dot4 arguments of the last 4 rows of m, with a vector of
// zeros.
//
// Revisions:
//   - 2026-12-23 17:46: initial creation
//   - 2026-12-25 00:30: QVector.Set and SetPart with a kernel set
func (m *QMatrix) LastIntArgs() *QDotArgs {
	var (
		a QDotArgs
		x QVector
	)

	x.Set(GoKernels(), make([]float32, m.cols))
	m.Dot4IntArgs(&a, m.rows-TileRows, x, new([TileRows]float32))

	return &a
}

// Panics tells if f panics.
//
// Revisions:
//   - 2026-12-22 13:32: initial creation
func Panics(f func()) bool {
	var panicked bool

	func() {
		defer func() {
			panicked = recover() != nil
		}()

		f()
	}()

	return panicked
}

// TestAuxHasBit reads the feature bits from an auxiliary vector.
//
// Revisions:
//   - 2026-12-22 13:32: initial creation
func TestAuxHasBit(t *testing.T) {
	t.Parallel()

	aux := []uintptr{6, 4096, AuxHwcap, HwcapAsimdDP | 1, 0, 0}

	if !AuxHasBit(aux, AuxHwcap, HwcapAsimdDP) || AuxHasBit(aux, AuxHwcap, 2) ||
		AuxHasBit(aux, 99, 1) || AuxHasBit(aux[:3], AuxHwcap, 1) {
		t.Fatal("AuxHasBit")
	}
}

// TestSumQ8 compares SumQ8 with a sum of the int8 values, for random blocks and for the
// blocks of -128 and of 127 in each byte.
//
// Revisions:
//   - 2026-12-24 01:41: initial creation
func TestSumQ8(t *testing.T) {
	t.Parallel()

	rng := rand.New(rand.NewPCG(7, 8))

	for k := range 1000 {
		var (
			block = SumQ8Block(k, rng)
			want  int32
		)

		for _, b := range block {
			want += int32(int8(b)) //nolint:gosec // the bits of an int8
		}

		if got := SumQ8(block); got != want {
			t.Fatalf("block %d: SumQ8 %d, want %d", k, got, want)
		}
	}
}

// SumQ8Block gives the block k of TestSumQ8: -128 in each byte (k 0), 127 in each byte
// (k 1), else random bytes.
//
// Revisions:
//   - 2026-12-24 01:41: initial creation
func SumQ8Block(k int, rng *rand.Rand) []byte {
	switch k {
	case 0:
		return bytes.Repeat([]byte{0x80}, QBlock8)
	case 1:
		return bytes.Repeat([]byte{Q8Max}, QBlock8)
	}

	block := make([]byte, QBlock8)
	FillBlock(block, rng.Uint64)

	return block
}

// FillBlock sets the words of 8 bytes of a block to the values of next.
//
// Revisions:
//   - 2026-12-24 01:41: initial creation
func FillBlock(block []byte, next func() uint64) {
	for i := 0; i+Lanes8 <= len(block); i += Lanes8 {
		binary.LittleEndian.PutUint64(block[i:], next())
	}
}

// BenchmarkSumQ8 measures SumQ8 for one block.
//
// Revisions:
//   - 2026-12-24 01:41: initial creation
func BenchmarkSumQ8(b *testing.B) {
	var (
		rng   = rand.New(rand.NewPCG(9, 10))
		block = make([]byte, QBlock8)
		sum   int32
	)

	FillBlock(block, rng.Uint64)

	b.SetBytes(QBlock8)

	for b.Loop() {
		sum += SumQ8(block)
	}

	if sum == 1 {
		b.Fatal(sum)
	}
}

// BenchmarkQVector measures QVector.Set for the widths of GPT-2 (768 and 3072 values).
//
// Revisions:
//   - 2026-12-22 13:32: initial creation
//   - 2026-12-25 00:30: QVector.Set and SetPart with a kernel set
//   - 2026-12-29 09:00: GoKernels once, not in the loop (a heap object each time)
func BenchmarkQVector(b *testing.B) {
	kern := GoKernels()

	for _, n := range []int{BenchC, BenchH} {
		x := RandomSlice(BenchRng(), n)

		b.Run(strconv.Itoa(n), func(b *testing.B) {
			var v QVector

			b.SetBytes(int64(n * BytesPerFloat))

			for b.Loop() {
				v.Set(kern, x)
			}
		})
	}
}

// TestEncodeBlocks compares the EncodeBlocks kernel of each kernel set with EncodeBlocksGo,
// bit for bit: random blocks and the special blocks of EncodeBlockCases, for 0 to 96
// blocks.
//
// Revisions:
//   - 2026-12-25 00:30: initial creation
func TestEncodeBlocks(t *testing.T) {
	t.Parallel()

	var (
		rng   = rand.New(rand.NewPCG(11, 12))
		cases = EncodeBlockCases()
	)

	for _, nb := range []int{0, 1, 3, 24, 96} {
		x := RandomSlice(rng, nb*QBlock8)
		for b := range nb {
			copy(x[b*QBlock8:(b+1)*QBlock8], cases[b%len(cases)])
		}

		for _, k := range AllKernels() {
			CheckEncodeBlocks(t, k, x)
		}
	}
}

// EncodeCaseCount is the number of blocks of EncodeBlockCases.
//
// Revisions:
//   - 2026-12-25 00:30: initial creation
const (
	EncodeCaseCount = 11
)

// EncodeBlockCases gives blocks with special values: random values (nil, not copied),
// zeros, subnormal values, values just below and above the smallest maximum with a
// normal scale (127 * 2^-126), ties of the rounding (scale 1), NaN, +-Inf and large
// values.
//
// Revisions:
//   - 2026-12-25 00:30: initial creation
func EncodeBlockCases() [][]float32 {
	var (
		low   = float32(127 * math.Pow(2, -126))
		cases = make([][]float32, 0, EncodeCaseCount)
	)

	cases = append(cases, nil, make([]float32, QBlock8))

	for _, v := range []float32{1e-40, low * 0.99, low, low * 1.01} {
		block := make([]float32, QBlock8)
		for j := range block {
			block[j] = v * float32(j%7-3) / 3
		}

		cases = append(cases, block)
	}

	ties := []float32{127, 0.5, -0.5, 1.5, -1.5, 2.5, -2.5, 126.5, -126.5}
	cases = append(cases, ties)

	for _, v := range []float64{math.NaN(), math.Inf(1), math.Inf(-1), 1e30} {
		block := slices.Repeat([]float32{0.25, -7}, QBlock8/2)
		block[5] = float32(v)
		cases = append(cases, block)
	}

	return cases
}

// CheckEncodeBlocks checks the EncodeBlocks kernel of k against EncodeBlocksGo for x.
//
// Revisions:
//   - 2026-12-25 00:30: initial creation
func CheckEncodeBlocks(t *testing.T, k *Kernels, x []float32) {
	t.Helper()

	var (
		nb     = len(x) / QBlock8
		q      = make([]byte, len(x))
		scales = make([]float32, nb)
		sums   = make([]int32, nb)
		wq     = make([]byte, len(x))
		ws     = make([]float32, nb)
		wsums  = make([]int32, nb)
	)

	EncodeBlocksGo(wq, ws, wsums, x)
	k.EncodeBlocks(q, scales, sums, x)

	for b := range nb {
		var (
			s, e  = b * QBlock8, (b + 1) * QBlock8
			bits  = math.Float32bits(scales[b]) == math.Float32bits(ws[b])
			block = bytes.Equal(q[s:e], wq[s:e])
		)

		if !bits || sums[b] != wsums[b] || !block {
			t.Errorf("%s: block %d of %d: scale %v sum %d, want %v %d", k.name, b, nb,
				scales[b], sums[b], ws[b], wsums[b])
		}
	}
}

// BenchmarkEncodeBlocks measures the EncodeBlocks kernel of each kernel set for the widths
// of GPT-2 (768 and 3072 values).
//
// Revisions:
//   - 2026-12-25 00:30: initial creation
func BenchmarkEncodeBlocks(b *testing.B) {
	for _, k := range AllKernels() {
		for _, n := range []int{BenchC, BenchH} {
			var (
				x      = RandomSlice(BenchRng(), n)
				q      = make([]byte, n)
				scales = make([]float32, n/QBlock8)
				sums   = make([]int32, n/QBlock8)
			)

			b.Run(k.name+"/"+strconv.Itoa(n), func(b *testing.B) {
				b.SetBytes(int64(n * BytesPerFloat))

				for b.Loop() {
					k.EncodeBlocks(q, scales, sums, x)
				}
			})
		}
	}
}

// TestIntDotSWAR compares the SWAR integer dot products of the go set with scalar loops:
// IntDotQ1 with IntDotQ1Loop and Q4XLanes.Dot with IntDotQ4, for each byte value in each
// position of q and of x (the other bytes random or extreme), and for blocks of one byte
// value. Dot4IntQ4Go must give the same bits as Dot4IntGo.
//
// Revisions:
//   - 2026-12-25 12:30: initial creation
func TestIntDotSWAR(t *testing.T) {
	t.Parallel()

	var (
		rng = rand.New(rand.NewPCG(9, 10))
		q   = make([]byte, QBlock8)
		xq  = make([]byte, QBlock8)
	)

	for pos := range QBlock8 {
		for v := range 256 {
			for mode := range SWARModes * SWARModes {
				SWARFill(rng, q, mode%SWARModes)
				SWARFill(rng, xq, mode/SWARModes)

				if v%2 == 0 {
					q[pos] = byte(v)
				} else {
					xq[pos] = byte(v)
				}

				CheckIntDotSWAR(t, q, xq)
			}
		}
	}

	for b := range 256 {
		for v := range 256 {
			for i := range q {
				q[i], xq[i] = byte(b), byte(v)
			}

			CheckIntDotSWAR(t, q, xq)
		}
	}

	CheckDot4IntQ4(t, rng)
}

// SWARModes is the number of fills of SWARFill.
//
// Revisions:
//   - 2026-12-25 12:30: initial creation
const (
	SWARModes = 5
)

// SWARFill fills b with random bytes (mode 0, len(b) a multiple of 8), -128 (1), 127 (2),
// the extreme bytes in a random order (3) or a sequence (4).
//
// Revisions:
//   - 2026-12-25 12:30: initial creation
func SWARFill(rng *rand.Rand, b []byte, mode int) {
	if mode == 0 {
		for i := 0; i+Lanes8 <= len(b); i += Lanes8 {
			binary.LittleEndian.PutUint64(b[i:], rng.Uint64())
		}

		return
	}

	var (
		extremes = []byte{0x80, 0x7f, 0x81, 0x00, 0xff}
		next     byte
	)

	for i := range b {
		switch mode {
		case 1:
			b[i] = 0x80
		case 2:
			b[i] = 0x7f
		case 3:
			b[i] = extremes[rng.IntN(len(extremes))]
		default:
			b[i] = next
			next += 37
		}
	}
}

// CheckIntDotSWAR fails the test if IntDotQ1 or Q4XLanes.Dot of q and xq is not the sum
// of the scalar loop.
//
// Revisions:
//   - 2026-12-25 12:30: initial creation
func CheckIntDotSWAR(t *testing.T, q, xq []byte) {
	t.Helper()

	var x Q4XLanes

	x.Set(xq)

	if got, want := IntDotQ1(q, xq), IntDotQ1Loop(q[:QDotBytes], xq); got != want {
		t.Fatalf("IntDotQ1(%x, %x) = %d, want %d", q[:QDotBytes], xq, got, want)
	}

	if got, want := x.Dot(q), IntDotQ4(q[:QBlock4/2], xq); got != want {
		t.Fatalf("Q4XLanes.Dot(%x, %x) = %d, want %d", q[:QBlock4/2], xq, got, want)
	}
}

// IntDotQ1Loop is the scalar loop of IntDotQ1: +x where the bit is 1, else -x.
//
// Revisions:
//   - 2026-12-25 12:30: initial creation
func IntDotQ1Loop(q, xq []byte) int32 {
	var s int32

	for j, v := range xq[:len(q)*BitsPerByte] {
		x := int32(int8(v)) //nolint:gosec // the bits of an int8

		if q[j/BitsPerByte]>>(j%BitsPerByte)&1 == 0 {
			x = -x
		}

		s += x
	}

	return s
}

// CheckDot4IntQ4 fails the test if Dot4IntQ4Go does not give the same bits as Dot4IntGo,
// for random Q4 rows with extreme bytes and random x.
//
// Revisions:
//   - 2026-12-25 12:30: initial creation
func CheckDot4IntQ4(t *testing.T, rng *rand.Rand) {
	t.Helper()

	const cols = 768

	m, err := Quantize(QKindQ4, RandomSlice(rng, 8*cols), 8, cols)
	if err != nil {
		t.Fatal(err)
	}

	SWARFill(rng, m.q[:len(m.q)/2], 3)

	var v QVector

	v.Set(GoKernels(), RandomSlice(rng, cols))

	for r := 0; r+TileRows <= m.rows; r += TileRows {
		var (
			a, b       QDotArgs
			got, wants [TileRows]float32
		)

		m.Dot4IntArgs(&a, r, v, &got)
		m.Dot4IntArgs(&b, r, v, &wants)
		Dot4IntQ4Go(&a)
		Dot4IntGo(QKindQ4, &b)

		for i := range got {
			if math.Float32bits(got[i]) != math.Float32bits(wants[i]) {
				t.Fatalf("row %d: Dot4IntQ4Go %g, Dot4IntGo %g", r+i, got[i],
					wants[i])
			}
		}
	}
}
