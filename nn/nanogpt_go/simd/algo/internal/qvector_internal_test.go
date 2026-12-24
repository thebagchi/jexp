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

			v.Set(x)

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
func TestQVector(t *testing.T) {
	t.Parallel()

	var (
		x    = RandomSlice(rand.New(rand.NewPCG(5, 6)), 3*QBlock8)
		v    QVector
		want = make([]byte, QBlock8)
	)

	v.Set(make([]float32, 5*QBlock8))
	v.Set(x)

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
func CheckSetPart(t *testing.T, x []float32, v QVector) {
	t.Helper()

	var w QVector

	w.SetLen(len(x))
	w.SetPart(x[QBlock8:], QBlock8)
	w.SetPart(x[:QBlock8], 0)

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
func CheckQVectorPanics(t *testing.T, v QVector) {
	t.Helper()

	// x has 3 blocks, the rows 2
	m, err := Quantize(QKindQ8, make([]float32, TileRows*2*QBlock8), TileRows, 2*QBlock8)
	if err != nil {
		t.Fatal(err)
	}

	for name, f := range map[string]func(){
		"Set": func() {
			v.Set(make([]float32, QBlock8+1))
		},
		"Part": func() {
			v.Part(1, QBlock8)
		},
		"SetLen": func() {
			v.SetLen(QBlock8 + 1)
		},
		"SetPart": func() {
			v.SetPart(make([]float32, QBlock8), v.Len())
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
func (m *QMatrix) LastIntArgs() *QDotArgs {
	var (
		a QDotArgs
		x QVector
	)

	x.Set(make([]float32, m.cols))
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
func BenchmarkQVector(b *testing.B) {
	for _, n := range []int{BenchC, BenchH} {
		x := RandomSlice(BenchRng(), n)

		b.Run(strconv.Itoa(n), func(b *testing.B) {
			var v QVector

			b.SetBytes(int64(n * BytesPerFloat))

			for b.Loop() {
				v.Set(x)
			}
		})
	}
}
