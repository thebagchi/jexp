package internal

import (
	"errors"
	"math"
	"math/rand/v2"
	"slices"
	"strings"
	"testing"
)

// QuantTol is the tolerance of a quantized dot4, relative to the sum of |w*x|: the order
// of the float32 additions is different.
//
// Revisions:
//   - 2026-12-19 10:31: initial creation
const (
	QuantTol = 1e-5
)

// ByteValues is the number of values of a byte.
//
// Revisions:
//   - 2026-12-19 10:31: initial creation
const (
	ByteValues = 256
)

// TestDot4Q compares the quantized dot4 kernel of each kernel set with a float64 sum of
// the decoded weights, for each kind and for the widths of the models.
//
// Revisions:
//   - 2026-12-19 10:31: initial creation
func TestDot4Q(t *testing.T) {
	t.Parallel()

	rng := rand.New(rand.NewPCG(1, 2))

	for _, kind := range QKinds() {
		for _, cols := range []int{128, 384, 768, 3072} {
			m, err := Quantize(kind, RandomSlice(rng, 8*cols), 8, cols)
			if err != nil {
				t.Fatal(err)
			}

			x := RandomSlice(rng, cols)
			want, scale := DecodedDots(m, x)

			for _, k := range AllKernels() {
				for r := 0; r+TileRows <= m.rows; r += TileRows {
					var (
						a    QDotArgs
						sums [TileRows]float32
					)

					m.Dot4QArgs(&a, r, x, &sums)
					k.Dot4Q(&a)

					for i, v := range sums {
						if d := math.Abs(
							float64(v) - want[r+i],
						); d > QuantTol*scale[r+i] {
							t.Fatalf(
								"%s %v cols %d row %d: %g want %g",
								k.Name(),
								kind,
								cols,
								r+i,
								v,
								want[r+i],
							)
						}
					}
				}
			}
		}
	}
}

// DecodedDots gives row . x for each row of m with the decoded weights, in float64, and
// the sum of |w*x| of each row.
//
// Revisions:
//   - 2026-12-19 10:31: initial creation
func DecodedDots(m *QMatrix, x []float32) ([]float64, []float64) {
	dots, sizes := make([]float64, m.rows), make([]float64, m.rows)
	w := make([]float32, m.cols)

	for r := range m.rows {
		m.DecodeRow(w, r, 0)

		for j, v := range w {
			dots[r] += float64(v) * float64(x[j])
			sizes[r] += math.Abs(float64(v) * float64(x[j]))
		}
	}

	return dots, sizes
}

// TestQuantize checks the encoders: the decoded values are near the values (Q8, Q4), or
// have their sign and the mean size (Q1).
//
// Revisions:
//   - 2026-12-19 10:31: initial creation
func TestQuantize(t *testing.T) {
	t.Parallel()

	var (
		rng = rand.New(rand.NewPCG(3, 4))
		x   = RandomSlice(rng, 2*QBlock1)
	)

	x[5] = 0

	// the largest error: half a step of 2/255 (Q8) or 2/15 (Q4) of the largest value 1
	limits := map[QKind]float64{QKindQ8: 1.0 / Q8Max / 2 * 1.01, QKindQ4: 1.0 / 8 * 1.01}

	for _, kind := range QKinds() {
		m, err := Quantize(kind, x, 2, QBlock1)
		if err != nil {
			t.Fatal(err)
		}

		y := make([]float32, len(x))
		m.DecodeRow(y[:QBlock1], 0, 0)
		m.DecodeRow(y[QBlock1:], 1, 0)

		for i, v := range x {
			bad := math.Abs(float64(y[i]-v)) > limits[kind]
			if kind == QKindQ1 {
				bad = (v >= 0) != (y[i] > 0)
			}

			if bad {
				t.Fatalf("%v: value %d is %g, decoded %g", kind, i, v, y[i])
			}
		}
	}
}

// RoundQ8 is EncodeQ8 with math.Round.
//
// Revisions:
//   - 2026-12-21 21:09: initial creation
func RoundQ8(x []float32, q []byte) float32 {
	var amax float64

	for _, v := range x {
		amax = max(amax, math.Abs(float64(v)))
	}

	var (
		d  = float32(amax) / Q8Max
		id = float32(0)
	)

	if d != 0 {
		id = 1 / d
	}

	for j, v := range x {
		q[j] = byte(int8(math.Round(float64(float32(v * id))))) //nolint:gosec // int8 bits
	}

	return d
}

// TestRoundQ8 compares EncodeQ8 with RoundQ8: for all values k/4 with the scale 1, near them,
// and for random values of many sizes. The largest value has each place in the block.
//
// Revisions:
//   - 2026-12-21 21:09: initial creation
func TestRoundQ8(t *testing.T) {
	t.Parallel()

	var (
		rng    = rand.New(rand.NewPCG(7, 8))
		blocks = [][]float32{make([]float32, QBlock8)}
	)

	for k := range 4 * Q8Max {
		var (
			v = float32(k) / 4
			x = make([]float32, QBlock8)
		)

		copy(x, []float32{
			v,
			-v,
			math.Nextafter32(v, 0),
			math.Nextafter32(v, Q8Max),
			-math.Nextafter32(v, 0),
			-math.Nextafter32(v, Q8Max),
		})

		x[6+k%(QBlock8-6)] = Q8Max
		blocks = append(blocks, x)
	}

	for e := -30; e <= 30; e++ {
		x := RandomSlice(rng, QBlock8)
		for j := range x {
			x[j] = float32(math.Ldexp(float64(x[j]), e))
		}

		blocks = append(blocks, x)
	}

	for _, x := range blocks {
		got, want := make([]byte, QBlock8), make([]byte, QBlock8)

		if d, w := EncodeQ8(x, got), RoundQ8(x, want); d != w || !slices.Equal(got, want) {
			t.Fatalf("%v: scale %g, want %g; %v, want %v", x, d, w, got, want)
		}
	}
}

// TestSignQ1 checks the bits of EncodeQ1 for the special values: 1 for +0 and -0, 0 for a
// negative value and for NaN.
//
// Revisions:
//   - 2026-12-21 21:09: initial creation
func TestSignQ1(t *testing.T) {
	t.Parallel()

	var (
		x = make([]float32, QBlock1)
		q = make([]byte, QBlock1/BitsPerByte)
	)

	for j := range x {
		x[j] = -1
	}

	x[1], x[63], x[64], x[127] = 0, 2, float32(math.Copysign(0, -1)), 3

	var (
		d    = EncodeQ1(x, q)
		want = []byte{2, 0, 0, 0, 0, 0, 0, 0x80, 1, 0, 0, 0, 0, 0, 0, 0x80}
	)

	if !slices.Equal(q, want) || d != float32(QBlock1-4+2+3)/QBlock1 {
		t.Errorf("bits %x, want %x; scale %g", q, want, d)
	}

	x[0] = float32(math.NaN())

	if EncodeQ1(x, q); !slices.Equal(q, want) {
		t.Errorf("with NaN: bits %x, want %x", q, want)
	}
}

// TestNewQMatrix checks the sizes that NewQMatrix accepts.
//
// Revisions:
//   - 2026-12-19 10:31: initial creation
func TestNewQMatrix(t *testing.T) {
	t.Parallel()

	if _, err := NewQMatrix(QKindQ4, 64, make([]byte, 64), make([]float32, 4)); err != nil {
		t.Error(err)
	}

	if _, err := NewQMatrix(QKindQ4, 64, make([]byte, 63), make([]float32, 4)); err == nil {
		t.Error("no error for 63 bytes")
	}

	if _, err := NewQMatrix(QKindQ1, 64, make([]byte, 8), make([]float32, 1)); err == nil {
		t.Error("no error for 64 values of Q1")
	}
}

// DecodeScalar is the scalar loop of DecodeBlock: the reference of the SWAR code.
//
// Revisions:
//   - 2026-12-19 10:31: initial creation
func DecodeScalar(kind QKind, y []float32, q []byte, d float32) {
	switch kind {
	case QKindQ8:
		for j, v := range q {
			y[j] = d * float32(int8(v)) //nolint:gosec // the bits of an int8
		}
	case QKindQ4:
		for j, v := range q {
			y[j] = d * float32(int(v&NibbleMask)-Q4Zero)
			y[j+len(q)] = d * float32(int(v>>NibbleBits)-Q4Zero)
		}
	case QKindQ1:
		for j := range y {
			y[j] = -d
			if q[j/BitsPerByte]>>(j%BitsPerByte)&1 != 0 {
				y[j] = d
			}
		}
	}
}

// TestSWAR compares DecodeBlock and DotBlock (SWAR) with the scalar loop, for blocks that
// have each byte value, and a positive and a negative scale.
//
// Revisions:
//   - 2026-12-19 10:31: initial creation
func TestSWAR(t *testing.T) {
	t.Parallel()

	rng := rand.New(rand.NewPCG(5, 6))

	for _, kind := range QKinds() {
		block, bytes := kind.QInfo()

		for start := 0; start < ByteValues; start += bytes {
			q := make([]byte, bytes)
			for j := range q {
				q[j] = byte(start + j)
			}

			for _, d := range []float32{0.37, -1.5} {
				got, want := make([]float32, block), make([]float32, block)
				DecodeBlock(kind, got, q, d)
				DecodeScalar(kind, want, q, d)

				if !slices.Equal(got, want) {
					t.Fatalf(
						"%v bytes %d..: %v, want %v",
						kind,
						start,
						got,
						want,
					)
				}
			}

			var (
				x    = RandomSlice(rng, block)
				want = make([]float32, block)
			)

			DecodeScalar(kind, want, q, 1)

			var sum, size float64

			for j, v := range want {
				sum += float64(v) * float64(x[j])
				size += math.Abs(float64(v) * float64(x[j]))
			}

			if got := DotBlock(
				kind,
				q,
				x,
			); math.Abs(
				float64(got)-sum,
			) > QuantTol*size {
				t.Fatalf("%v bytes %d..: dot %v, want %v", kind, start, got, sum)
			}
		}
	}
}

// SubOf gives the rows r0..r1-1 of m (SubRows); the test stops on an error.
//
// Revisions:
//   - 2026-12-28 16:00: initial creation
func SubOf(t *testing.T, m *QMatrix, r0, r1 int) *QMatrix {
	t.Helper()

	sub, err := m.SubRows(r0, r1)
	if err != nil {
		t.Fatal(err)
	}

	return sub
}

// TestSubRowsErrors checks that rows outside the matrix give ErrQuant, not a panic, and
// that the empty range at each end is good.
//
// Revisions:
//   - 2026-12-28 16:00: initial creation
func TestSubRowsErrors(t *testing.T) {
	t.Parallel()

	m, err := Quantize(QKindQ8, make([]float32, 4*QBlock8), 4, QBlock8)
	if err != nil {
		t.Fatal(err)
	}

	for _, r := range [][2]int{{-1, 2}, {3, 2}, {0, 5}, {5, 5}} {
		if sub, err := m.SubRows(r[0], r[1]); !errors.Is(err, ErrQuant) || sub != nil {
			t.Errorf("rows %d..%d: got %v, %v, want ErrQuant", r[0], r[1]-1, sub, err)
		}
	}

	if SubOf(t, m, 0, 0).Rows() != 0 || SubOf(t, m, 4, 4).Rows() != 0 {
		t.Error("an empty range has rows")
	}
}

// TestSubRows compares the rows of a SubRows view with the rows of the matrix.
//
// Revisions:
//   - 2026-12-19 10:31: initial creation
//   - 2026-12-28 16:00: SubRows gives an error
func TestSubRows(t *testing.T) {
	t.Parallel()

	rng := rand.New(rand.NewPCG(3, 4))

	for _, kind := range QKinds() {
		const rows, cols = 12, 256

		m, err := Quantize(kind, RandomSlice(rng, rows*cols), rows, cols)
		if err != nil {
			t.Fatal(err)
		}

		sub := SubOf(t, m, 4, 9)
		want, got := make([]float32, cols), make([]float32, cols)

		for r := range sub.Rows() {
			m.DecodeRow(want, 4+r, 0)
			sub.DecodeRow(got, r, 0)

			if !slices.Equal(got, want) {
				t.Fatalf("%v row %d of the view is not row %d", kind, r, 4+r)
			}
		}
	}
}

// TestParseQKind reads the names of the kinds.
//
// Revisions:
//   - 2026-12-19 10:31: initial creation
func TestParseQKind(t *testing.T) {
	t.Parallel()

	for _, k := range QKinds() {
		got, err := ParseQKind(strings.ToLower(k.String()))
		if err != nil || got != k {
			t.Errorf("%v: %v, %v", k, got, err)
		}
	}

	if _, err := ParseQKind("q5_0"); err == nil {
		t.Error("no error for q5_0")
	}
}

// BenchmarkDot4Q measures the dot4 kernels over all rows of a GPT-2 MLP matrix (3072 rows
// of 768 values) for each kernel set: f32 (Dot4 with float32 weights) and each quantized
// kind. The bytes are the bytes of the weights.
//
// Revisions:
//   - 2026-12-19 10:31: initial creation
//   - 2026-12-22 13:32: 8-bit activations with integer dot products (--int8)
//   - 2026-12-23 22:08: packed Q4 rows for the integer dot products
//   - 2026-12-24 07:15: packed Q8 rows for the integer dot products
func BenchmarkDot4Q(b *testing.B) {
	const rows, cols = 3072, 768

	var (
		rng = rand.New(rand.NewPCG(1, 2))
		w   = RandomSlice(rng, rows*cols)
		x   = RandomSlice(rng, cols)
	)

	for _, k := range AllKernels() {
		b.Run("f32/"+k.Name(), func(b *testing.B) {
			var sums [TileRows]float32

			b.SetBytes(int64(len(w) * BytesPerFloat))

			for b.Loop() {
				for r := 0; r < rows; r += TileRows {
					k.Dot4(w[r*cols:], cols, x, &sums)
				}
			}
		})

		for _, kind := range QKinds() {
			m, err := Quantize(kind, w, rows, cols)
			if err != nil {
				b.Fatal(err)
			}

			b.Run(kind.String()+"/"+k.Name(), func(b *testing.B) {
				var (
					a    QDotArgs
					sums [TileRows]float32
				)

				b.SetBytes(int64(m.Bytes()))

				for b.Loop() {
					for r := 0; r < rows; r += TileRows {
						m.Dot4QArgs(&a, r, x, &sums)
						k.Dot4Q(&a)
					}
				}
			})

			BenchDot4Ints(b, k, m, x)
		}
	}
}

// BenchDot4Ints runs BenchDot4Int for m if its kind has integer dot products, and for its
// packed copy (PackInt) for Q4 and Q8.
//
// Revisions:
//   - 2026-12-24 07:15: initial creation
func BenchDot4Ints(b *testing.B, k *Kernels, m *QMatrix, x []float32) {
	b.Helper()

	if m.kind.IntDot() {
		BenchDot4Int(b, k, m, x)
	}

	if m.kind == QKindQ4 || m.kind == QKindQ8 {
		p := *m
		p.PackInt()
		BenchDot4Int(b, k, &p, x)
	}
}

// BenchDot4Int runs the integer dot4 kernel of k over all rows of m, with Set of x in
// each pass, as the model does for each input row; the name is the kind, then int, or
// packed for the packed copy (PackInt). The bytes are the bytes of q and the scales of m
// (one copy).
//
// Revisions:
//   - 2026-12-22 13:32: initial creation
//   - 2026-12-23 22:08: packed Q4 rows for the integer dot products
//   - 2026-12-25 00:30: QVector.Set and SetPart with a kernel set
//   - 2026-12-29 09:00: GoKernels once, not in the loop (a heap object each time)
func BenchDot4Int(b *testing.B, k *Kernels, m *QMatrix, x []float32) {
	b.Helper()

	mode := "int/"
	if m.pq != nil {
		mode = "packed/"
	}

	b.Run(m.kind.String()+mode+k.Name(), func(b *testing.B) {
		var (
			a    QDotArgs
			v    QVector
			sums [TileRows]float32
			kern = GoKernels()
		)

		b.SetBytes(int64(len(m.q) + BytesPerFloat*len(m.scales)))

		for b.Loop() {
			v.Set(kern, x)

			for r := 0; r+TileRows <= m.rows; r += TileRows {
				m.Dot4IntArgs(&a, r, v, &sums)
				k.Dot4Int(&a)
			}
		}
	})
}

// BenchmarkPackInt measures PackInt of a GPT-2 MLP matrix (3072 x 768) of Q4; the bytes
// are the bytes of q.
//
// Revisions:
//   - 2026-12-23 22:08: initial creation
func BenchmarkPackInt(b *testing.B) {
	const rows, cols = 3072, 768

	w := RandomSlice(rand.New(rand.NewPCG(1, 2)), rows*cols)

	m, err := Quantize(QKindQ4, w, rows, cols)
	if err != nil {
		b.Fatal(err)
	}

	b.SetBytes(int64(len(m.q)))

	for b.Loop() {
		m.UnpackInt()
		m.PackInt()
	}
}

// TestPackInt compares the integer dot4 of the packed Q4 and Q8 rows (PackInt) with the
// rows without it, bit for bit, for each kernel set: 10 rows (2 packed groups and 2 rows
// without a copy), each start row and NextRows; then CheckPackedCopy. It also checks that
// PackInt does nothing for Q1.
//
// Revisions:
//   - 2026-12-23 22:08: initial creation
//   - 2026-12-24 07:15: packed Q8 rows for the integer dot products
//   - 2026-12-25 00:30: QVector.Set and SetPart with a kernel set
func TestPackInt(t *testing.T) {
	t.Parallel()

	rng := rand.New(rand.NewPCG(13, 14))

	for _, kc := range []struct {
		kind QKind
		cols int
	}{
		{QKindQ4, 32},
		{QKindQ4, 96},
		{QKindQ4, 768},
		{QKindQ8, 32},
		{QKindQ8, 96},
		{QKindQ8, 768},
	} {
		cols := kc.cols

		m, err := Quantize(kc.kind, RandomSlice(rng, 10*cols), 10, cols)
		if err != nil {
			t.Fatal(err)
		}

		var v QVector

		v.Set(GoKernels(), RandomSlice(rng, cols))

		p := *m
		p.PackInt()

		for _, k := range AllKernels() {
			CheckPacked(t, k, [2]*QMatrix{m, &p}, v)
		}

		CheckPackedCopy(t, m, &p)
	}

	q1, err := Quantize(QKindQ1, RandomSlice(rng, 4*QBlock1), 4, QBlock1)
	if err != nil {
		t.Fatal(err)
	}

	if q1.PackInt(); q1.pq != nil {
		t.Fatal("PackInt of Q1")
	}
}

// CheckPackedCopy checks the packed copy of p (m with PackInt, 10 rows): Bytes (8 of the
// 10 rows once more), SubRows (the copy only from the start of a group) and UnpackInt.
//
// Revisions:
//   - 2026-12-23 22:08: initial creation
func CheckPackedCopy(t *testing.T, m, p *QMatrix) {
	t.Helper()

	bytes := m.Bytes()
	if p.Bytes() != bytes+bytes*8/10 {
		t.Fatalf("cols %d: %d bytes packed, %d without", m.cols, p.Bytes(), bytes)
	}

	if SubOf(t, p, 4, 10).pq == nil || SubOf(t, p, 2, 10).pq != nil {
		t.Fatalf("cols %d: SubRows keeps the copy only from a group start", m.cols)
	}

	p.UnpackInt()

	if p.pq != nil || p.Bytes() != bytes {
		t.Fatalf("cols %d: UnpackInt", m.cols)
	}
}

// CheckPacked checks that the integer dot4 of k gives the same sums for the matrix ms[1]
// (packed) as for ms[0], for each start row, and for the rows that NextRows gives.
//
// Revisions:
//   - 2026-12-23 22:08: initial creation
func CheckPacked(t *testing.T, k *Kernels, ms [2]*QMatrix, v QVector) {
	t.Helper()

	var (
		a, moved   QDotArgs
		want, got  [TileRows]float32
		next       [TileRows]float32
		m, p, rows = ms[0], ms[1], ms[0].rows
	)

	p.Dot4IntArgs(&moved, 0, v, &next)

	for r := 0; r+TileRows <= rows; r++ {
		m.Dot4IntArgs(&a, r, v, &want)
		k.Dot4Int(&a)
		p.Dot4IntArgs(&a, r, v, &got)

		if a.packed != (r%TileRows == 0) {
			t.Fatalf("%s row %d: packed %v", k.Name(), r, a.packed)
		}

		k.Dot4Int(&a)

		if got != want {
			t.Fatalf("%s row %d: packed %v, want %v", k.Name(), r, got, want)
		}

		if r%TileRows == 0 {
			if r > 0 {
				moved.NextRows()
			}

			moved.SetIntX(v, &next)
			k.Dot4Int(&moved)

			if next != want {
				t.Fatalf("%s row %d: moved %v, want %v", k.Name(), r, next, want)
			}
		}
	}
}

// BenchmarkQuantize measures Quantize of a GPT-2 MLP matrix (3072 x 768) for each kind;
// the bytes are the float32 input.
//
// Revisions:
//   - 2026-12-19 10:31: initial creation
func BenchmarkQuantize(b *testing.B) {
	const rows, cols = 3072, 768

	w := RandomSlice(rand.New(rand.NewPCG(1, 2)), rows*cols)

	for _, kind := range QKinds() {
		b.Run(kind.String(), func(b *testing.B) {
			b.SetBytes(int64(len(w) * BytesPerFloat))

			for b.Loop() {
				if _, err := Quantize(kind, w, rows, cols); err != nil {
					b.Fatal(err)
				}
			}
		})
	}
}

// TestDecodeKernels compares the decode kernel of each set with QMatrix.DecodeRow, bit
// for bit, for each kind: whole rows, parts of rows, and nothing; and checks the panic
// for a wrong length.
//
// Revisions:
//   - 2026-12-22 17:55: initial creation
func TestDecodeKernels(t *testing.T) {
	t.Parallel()

	rng := rand.New(rand.NewPCG(11, 12))

	for _, kind := range QKinds() {
		block, _ := kind.QInfo()
		cols := 6 * block

		m, err := Quantize(kind, RandomSlice(rng, 5*cols), 5, cols)
		if err != nil {
			t.Fatal(err)
		}

		parts := [][2]int{{0, cols}, {block, 4 * block}, {2 * block, 0}}

		for _, k := range AllKernels() {
			for _, part := range parts {
				CheckDecode(t, k, m, part)
			}

			wrong := func() {
				k.decode8(make([]float32, 3), nil, make([]float32, 1))
			}
			if !Panics(wrong) {
				t.Fatalf("%s: no panic", k.Name())
			}
		}
	}
}

// CheckDecode compares k.DecodeRow with m.DecodeRow for the values part[0] ..
// part[0]+part[1]-1 of each row.
//
// Revisions:
//   - 2026-12-22 17:55: initial creation
func CheckDecode(t *testing.T, k *Kernels, m *QMatrix, part [2]int) {
	t.Helper()

	var (
		got  = make([]float32, part[1])
		want = make([]float32, part[1])
	)

	for r := range m.rows {
		k.DecodeRow(m, got, r, part[0])
		m.DecodeRow(want, r, part[0])

		for j, w := range want {
			if math.Float32bits(got[j]) != math.Float32bits(w) {
				t.Fatalf("%s %v row %d value %d: %v, want %v", k.Name(), m.kind, r,
					part[0]+j, got[j], w)
			}
		}
	}
}

// BenchmarkDecodeRow measures the decode of all rows of a GPT-2 MLP matrix (3072 x 768)
// for each kind: QMatrix.DecodeRow (matrix) and the decode kernel of each set; the bytes
// are the float32 output.
//
// Revisions:
//   - 2026-12-19 10:31: initial creation
//   - 2026-12-22 17:55: decode quantized rows once for prompts (NEON decode kernels)
func BenchmarkDecodeRow(b *testing.B) {
	const rows, cols = 3072, 768

	w := RandomSlice(rand.New(rand.NewPCG(1, 2)), rows*cols)

	for _, kind := range QKinds() {
		m, err := Quantize(kind, w, rows, cols)
		if err != nil {
			b.Fatal(err)
		}

		b.Run(kind.String()+"/matrix", func(b *testing.B) {
			row := make([]float32, cols)

			b.SetBytes(int64(len(w) * BytesPerFloat))

			for b.Loop() {
				for r := range rows {
					m.DecodeRow(row, r, 0)
				}
			}
		})

		for _, k := range AllKernels() {
			b.Run(kind.String()+"/"+k.Name(), func(b *testing.B) {
				row := make([]float32, cols)

				b.SetBytes(int64(len(w) * BytesPerFloat))

				for b.Loop() {
					for r := range rows {
						k.DecodeRow(m, row, r, 0)
					}
				}
			})
		}
	}
}
