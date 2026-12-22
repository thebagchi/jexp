package internal

import (
	"errors"
	"fmt"
	"math"
	"math/rand/v2"
	"path/filepath"
	"slices"
	"testing"

	"github.com/thebagchi/jexp/nn/nanogpt_go/simd/algo"
)

// QuantTol is the largest difference between the outputs of a quantized model and of a
// float32 model with the decoded weights, relative to 1 + |value|: only the order of the
// float32 sums differs.
const (
	QuantTol = 1e-4
)

// QuantConfig is a model that each kind can quantize: n_embd 128 (one Q1 block), and a
// vocabulary that is not a multiple of 4 (an lm_head row after the last dot4).
func QuantConfig() Config {
	return NewConfig(16, 67).WithLayers(2, 4, 128).WithBias(true)
}

// DecodedTwin gives a float32 model with the decoded weights of the quantized model q;
// the other tensors are those of q.
func DecodedTwin(q *GPT) *GPT {
	m := New(q.cfg)

	for i, t := range m.p.tensors {
		qt := q.quant[i]
		if qt == nil {
			copy(t, q.p.tensors[i])

			continue
		}

		for r := range qt.Rows() {
			qt.DecodeRow(RowOf(t, r, qt.Cols()), r, 0)
		}
	}

	return m
}

// QuantPair gives a model quantized with kind, and its float32 twin with the decoded
// weights. Both use 2 goroutines, so that 8 rows or more take the blocked product.
func QuantPair(t *testing.T, kind algo.QKind) (*GPT, *GPT) {
	t.Helper()

	q := New(QuantConfig())
	q.InitWeights(5)

	if err := q.Quantize(kind); err != nil {
		t.Fatal(err)
	}

	f := DecodedTwin(q)
	q.SetThreads(2)
	f.SetThreads(2)

	return q, f
}

// Close tells if got is want within QuantTol.
func Close(got, want float32) bool {
	return math.Abs(float64(got-want)) <= QuantTol*(1+math.Abs(float64(want)))
}

// TestQuantForward compares the losses and the last logits of quantized models with
// their float32 twins: B*T = 3 rows (dot4 path) and 64 rows (blocked product), each kind.
func TestQuantForward(t *testing.T) {
	t.Parallel()

	rng := rand.New(rand.NewPCG(7, 8))

	for _, kind := range []algo.QKind{algo.QKindQ8, algo.QKindQ4, algo.QKindQ1} {
		q, f := QuantPair(t, kind)

		for _, shape := range [][2]int{{1, 3}, {4, 16}} {
			b, tt := shape[0], shape[1]
			x, y := make([]int32, b*tt), make([]int32, b*tt)

			for i := range x {
				x[i], y[i] = rng.Int32N(67), rng.Int32N(67)
			}

			if got, want := q.Forward(
				x,
				y,
				b,
				tt,
			), f.Forward(
				x,
				y,
				b,
				tt,
			); !Close(
				got,
				want,
			) {
				t.Errorf(
					"%v B=%d T=%d: loss %v, float32 %v",
					kind,
					b,
					tt,
					got,
					want,
				)
			}

			q.Forward(x, nil, b, tt)
			f.Forward(x, nil, b, tt)

			for i, want := range f.Logits()[:b*67] {
				if got := q.Logits()[i]; !Close(got, want) {
					t.Fatalf(
						"%v B=%d T=%d: logit %d %v, float32 %v",
						kind,
						b,
						tt,
						i,
						got,
						want,
					)
				}
			}
		}
	}
}

// IntDotTol is the largest difference between the logits of a quantized model with the
// integer dot products and of its float32 twin, relative to 1 + |value|: the 8-bit
// activations.
const (
	IntDotTol = 0.05
)

// TestIntDotForward compares quantized models with the integer dot products on with their
// float32 twins. The logits without targets have few rows (dot4 path): for Q8 and Q4 they
// come from the integer kernels, and they are near the float32 ones, but not the same; Q1
// has no integer kernel. The loss of B*T = 64 rows takes the blocked product: it is the
// float32 one (QuantTol).
func TestIntDotForward(t *testing.T) {
	t.Parallel()

	rng := rand.New(rand.NewPCG(9, 10))

	for _, kind := range []algo.QKind{algo.QKindQ8, algo.QKindQ4, algo.QKindQ1} {
		q, f := QuantPair(t, kind)
		if err := q.Apply(NewExec().WithThreads(2).WithIntDot(true)); err != nil {
			t.Fatal(err)
		}

		for _, shape := range [][2]int{{1, 3}, {4, 16}} {
			var (
				b, tt = shape[0], shape[1]
				x, y  = make([]int32, b*tt), make([]int32, b*tt)
				name  = fmt.Sprintf("%v B=%d T=%d", kind, b, tt)
			)

			for i := range x {
				x[i], y[i] = rng.Int32N(67), rng.Int32N(67)
			}

			got, want := q.Forward(x, y, b, tt), f.Forward(x, y, b, tt)
			if b*tt > TileRows && !Close(got, want) {
				t.Fatalf("%s: loss %v, float32 %v", name, got, want)
			}

			q.Forward(x, nil, b, tt)
			f.Forward(x, nil, b, tt)

			same := CheckIntLogits(t, name, q.Logits(), f.Logits()[:b*67])
			if same != (kind == algo.QKindQ1) {
				t.Fatalf("%s: the same logits as float32: %v", name, same)
			}
		}
	}
}

// CheckIntLogits fails the test if a logit of got is farther than IntDotTol from want; it
// tells if all logits are the same (Close).
func CheckIntLogits(t *testing.T, name string, got, want []float32) bool {
	t.Helper()

	same := true

	for i, w := range want {
		same = same && Close(got[i], w)

		if d := math.Abs(float64(got[i] - w)); d > IntDotTol*(1+math.Abs(float64(w))) {
			t.Fatalf("%s: logit %d %v, float32 %v", name, i, got[i], w)
		}
	}

	return same
}

// TestQuantLimits checks what a quantized model cannot do, and its sizes.
func TestQuantLimits(t *testing.T) {
	t.Parallel()

	q, f := QuantPair(t, algo.QKindQ8)

	if q.NumParams() != f.NumParams() {
		t.Errorf("NumParams %d, float32 %d", q.NumParams(), f.NumParams())
	}

	if len(q.Tensor(TensorWte)) != 0 || q.QuantTensor(TensorWte) == nil {
		t.Error("wte is not quantized")
	}

	if err := q.Quantize(algo.QKindQ4); !errors.Is(err, ErrQuantized) {
		t.Errorf("Quantize again: %v", err)
	}

	path := filepath.Join(t.TempDir(), "q.bin")
	if err := q.Save(path, NewInfo("test")); !errors.Is(err, ErrQuantized) {
		t.Errorf("Save: %v", err)
	}

	defer func() {
		if recover() == nil {
			t.Error("no panic in Backward")
		}
	}()

	x := []int32{1, 2, 3}
	q.Forward(x, x, 1, len(x))
	q.Backward(1)
}

// TestCropQuantized crops the context of a quantized model and compares the logits.
func TestCropQuantized(t *testing.T) {
	t.Parallel()

	q, _ := QuantPair(t, algo.QKindQ4)

	var (
		c = q.CropBlockSize(8)
		x = []int32{4, 5, 6}
	)

	q.Forward(x, nil, 1, len(x))
	want := slices.Clone(q.Logits()[:67])

	c.Forward(x, nil, 1, len(x))

	if !slices.Equal(c.Logits()[:67], want) {
		t.Error("the cropped model gives other logits")
	}
}

// BenchmarkQuantForward measures Forward of a model with n_embd 768 (2 layers, vocabulary
// 8192) for one token and for 64 tokens (last logits), float32 and each kind; for Q8_0 and
// Q4_0 also with the integer dot products (<kind>int) for 1 and 16 tokens (few rows).
func BenchmarkQuantForward(b *testing.B) {
	const tokens = 64

	var (
		cfg = NewConfig(tokens, 8192).WithLayers(2, 12, 768).WithBias(true)
		x   = make([]int32, tokens)
	)

	for i := range x {
		x[i] = int32(i * 7)
	}

	for _, kind := range []algo.QKind{0, algo.QKindQ8, algo.QKindQ4, algo.QKindQ1} {
		m := New(cfg)
		m.InitWeights(1)

		name := "f32"
		if kind != 0 {
			name = kind.String()
			if err := m.Quantize(kind); err != nil {
				b.Fatal(err)
			}
		}

		m.Eval()

		for _, n := range []int{1, tokens} {
			b.Run(fmt.Sprintf("%s/%d", name, n), func(b *testing.B) {
				for b.Loop() {
					m.Forward(x[:n], nil, 1, n)
				}
			})
		}

		if kind.IntDot() {
			BenchIntForward(b, m, x, name)
		}
	}
}

// BenchIntForward measures Forward of m with the integer dot products for 1 and 16 tokens.
func BenchIntForward(b *testing.B, m *GPT, x []int32, name string) {
	b.Helper()

	if err := m.Apply(NewExec().WithIntDot(true)); err != nil {
		b.Fatal(err)
	}

	for _, n := range []int{1, 16} {
		b.Run(fmt.Sprintf("%sint/%d", name, n), func(b *testing.B) {
			for b.Loop() {
				m.Forward(x[:n], nil, 1, n)
			}
		})
	}
}
