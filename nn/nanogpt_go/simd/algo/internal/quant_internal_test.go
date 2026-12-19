package internal

import (
	"math"
	"math/rand/v2"
	"slices"
	"strings"
	"testing"
)

// QuantTol is the tolerance of a quantized dot4, relative to the sum of |w*x|: the order
// of the float32 additions is different.
const (
	QuantTol = 1e-5
)

// ByteValues is the number of values of a byte.
const (
	ByteValues = 256
)

// TestDot4Q compares the quantized dot4 kernel of each kernel set with a float64 sum of
// the decoded weights, for each kind and for the widths of the models.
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

// TestNewQMatrix checks the sizes that NewQMatrix accepts.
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

// TestSubRows compares the rows of a SubRows view with the rows of the matrix.
func TestSubRows(t *testing.T) {
	t.Parallel()

	rng := rand.New(rand.NewPCG(3, 4))

	for _, kind := range QKinds() {
		const rows, cols = 12, 256

		m, err := Quantize(kind, RandomSlice(rng, rows*cols), rows, cols)
		if err != nil {
			t.Fatal(err)
		}

		sub := m.SubRows(4, 9)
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
		}
	}
}

// BenchmarkQuantize measures Quantize of a GPT-2 MLP matrix (3072 x 768) for each kind;
// the bytes are the float32 input.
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

// BenchmarkDecodeRow measures DecodeRow over all rows of a GPT-2 MLP matrix (3072 x 768)
// for each kind, as PackQuant decodes the weights; the bytes are the float32 output.
func BenchmarkDecodeRow(b *testing.B) {
	const rows, cols = 3072, 768

	w := RandomSlice(rand.New(rand.NewPCG(1, 2)), rows*cols)

	for _, kind := range QKinds() {
		m, err := Quantize(kind, w, rows, cols)
		if err != nil {
			b.Fatal(err)
		}

		b.Run(kind.String(), func(b *testing.B) {
			row := make([]float32, cols)

			b.SetBytes(int64(len(w) * BytesPerFloat))

			for b.Loop() {
				for r := range rows {
					m.DecodeRow(row, r, 0)
				}
			}
		})
	}
}
