package internal

import (
	"math"
	"math/rand/v2"
	"testing"
)

// TestQDotVariants compares each variant of the float dot4 kernels with a float64 sum of
// the decoded weights (as TestDot4Q), and its bits with the variant named as same.
//
// Revisions:
//   - 2027-01-02 12:22: initial creation
func TestQDotVariants(t *testing.T) {
	t.Parallel()

	var (
		rng   = rand.New(rand.NewPCG(1, 2))
		all   = QDotVariants()
		named = make(map[string]QDotVariant, len(all))
	)

	for _, v := range all {
		named[v.name] = v
	}

	for _, v := range all {
		for _, cols := range []int{128, 384, 768, 3072} {
			m, err := Quantize(v.kind, RandomSlice(rng, 8*cols), 8, cols)
			if err != nil {
				t.Fatal(err)
			}

			CheckQDotVariant(t, v, named[v.same], m)
		}
	}
}

// CheckQDotVariant is TestQDotVariants for the variant v and the matrix m; same is the variant
// with the same bits, without a function if v has none.
//
// Revisions:
//   - 2027-01-02 13:08: initial creation (from TestQDotVariants)
func CheckQDotVariant(t *testing.T, v, same QDotVariant, m *QMatrix) {
	t.Helper()

	var (
		x           = RandomSlice(rand.New(rand.NewPCG(5, 6)), m.cols)
		want, scale = DecodedDots(m, x)
	)

	for r := 0; r+TileRows <= m.rows; r += TileRows {
		got := CallQDot(m, r, x, v.fn)

		for i, g := range got {
			if d := math.Abs(float64(g) - want[r+i]); d > QuantTol*scale[r+i] {
				t.Fatalf("%s cols %d row %d: %g want %g", v.name, m.cols, r+i, g,
					want[r+i])
			}
		}

		if same.fn == nil {
			continue
		}

		for i, w := range CallQDot(m, r, x, same.fn) {
			if math.Float32bits(got[i]) != math.Float32bits(w) {
				t.Fatalf(
					"%s cols %d row %d: %g, %s %g",
					v.name,
					m.cols,
					r+i,
					got[i],
					same.name,
					w,
				)
			}
		}
	}
}

// CallQDot calls the dot4 kernel fn for the rows r..r+3 of m and x, and gives the 4 sums.
//
// Revisions:
//   - 2027-01-02 12:22: initial creation
func CallQDot(m *QMatrix, r int, x []float32, fn func(*QDotArgs)) [TileRows]float32 {
	var (
		a    QDotArgs
		sums [TileRows]float32
	)

	m.Dot4QArgs(&a, r, x, &sums)
	fn(&a)

	return sums
}

// TestDecodeVariants compares the bits of each variant of the decode kernels with the go
// variant named as same, for all rows of a matrix and for the special values of the
// blocks: the smallest and the largest int8 values and 4-bit values.
//
// Revisions:
//   - 2027-01-02 12:22: initial creation
func TestDecodeVariants(t *testing.T) {
	t.Parallel()

	var (
		all   = DecodeVariants()
		named = make(map[string]DecodeVariant, len(all))
	)

	for _, v := range all {
		named[v.name] = v
	}

	for _, v := range all {
		for _, cols := range []int{32, 128, 768} {
			x := RandomSlice(rand.New(rand.NewPCG(3, 4)), 4*cols)

			m, err := Quantize(v.kind, x, 4, cols)
			if err != nil {
				t.Fatal(err)
			}

			for i := range m.q {
				m.q[i] = byte(i * QDecodeStride & math.MaxUint8)
			}

			CheckDecodeVariant(t, v, named[v.same], m)
		}
	}
}

// QDecodeStride makes the bytes of TestDecodeVariants take all 256 values (a stride prime
// to 256).
//
// Revisions:
//   - 2027-01-02 12:22: initial creation
const (
	QDecodeStride = 37
)

// CheckDecodeVariant is TestDecodeVariants for the variant v and the matrix m.
//
// Revisions:
//   - 2027-01-02 12:22: initial creation
func CheckDecodeVariant(t *testing.T, v, same DecodeVariant, m *QMatrix) {
	t.Helper()

	var (
		block, bytes = v.kind.QInfo()
		nb           = m.cols / block
		got          = make([]float32, m.cols)
		want         = make([]float32, m.cols)
	)

	for r := range m.rows {
		var (
			q = m.q[r*nb*bytes : (r+1)*nb*bytes]
			s = m.scales[r*nb : (r+1)*nb]
		)

		v.fn(got, q, s)
		same.fn(want, q, s)

		for i, g := range got {
			if math.Float32bits(g) != math.Float32bits(want[i]) {
				t.Fatalf(
					"%s cols %d row %d value %d: %g, %s %g",
					v.name,
					m.cols,
					r,
					i,
					g,
					same.name,
					want[i],
				)
			}
		}
	}
}

// BenchmarkQDotVariants measures each variant of the float dot4 kernels over all rows of a
// GPT-2 MLP matrix (3072 rows of 768 values, as BenchmarkDot4Q).
//
// Revisions:
//   - 2027-01-02 12:22: initial creation
func BenchmarkQDotVariants(b *testing.B) {
	const rows, cols = 3072, 768

	var (
		rng = rand.New(rand.NewPCG(1, 2))
		w   = RandomSlice(rng, rows*cols)
		x   = RandomSlice(rng, cols)
	)

	for _, v := range QDotVariants() {
		m, err := Quantize(v.kind, w, rows, cols)
		if err != nil {
			b.Fatal(err)
		}

		b.Run(v.name, func(b *testing.B) {
			b.SetBytes(int64(m.Bytes()))

			for b.Loop() {
				for r := 0; r < rows; r += TileRows {
					_ = CallQDot(m, r, x, v.fn)
				}
			}
		})
	}
}

// BenchmarkDecodeVariants measures each variant of the decode kernels over all rows of a
// GPT-2 MLP matrix (as BenchmarkDecodeRow); the bytes are the float32 output.
//
// Revisions:
//   - 2027-01-02 12:22: initial creation
func BenchmarkDecodeVariants(b *testing.B) {
	const rows, cols = 3072, 768

	w := RandomSlice(rand.New(rand.NewPCG(1, 2)), rows*cols)

	for _, v := range DecodeVariants() {
		m, err := Quantize(v.kind, w, rows, cols)
		if err != nil {
			b.Fatal(err)
		}

		var (
			block, bytes = v.kind.QInfo()
			nb           = cols / block
			row          = make([]float32, cols)
		)

		b.Run(v.name, func(b *testing.B) {
			b.SetBytes(int64(len(w) * BytesPerFloat))

			for b.Loop() {
				for r := range rows {
					v.fn(
						row,
						m.q[r*nb*bytes:(r+1)*nb*bytes],
						m.scales[r*nb:(r+1)*nb],
					)
				}
			}
		})
	}
}
