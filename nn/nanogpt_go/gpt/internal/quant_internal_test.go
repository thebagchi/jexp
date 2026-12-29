package internal

import (
	"errors"
	"fmt"
	"math"
	"math/rand/v2"
	"path/filepath"
	"slices"
	"testing"

	"github.com/thebagchi/jexp/nn/nanogpt_go/internal/must"
	"github.com/thebagchi/jexp/nn/nanogpt_go/simd/algo"
)

// QuantTol is the largest difference between the outputs of a quantized model and of a
// float32 model with the decoded weights, relative to 1 + |value|: only the order of the
// float32 sums differs.
//
// Revisions:
//   - 2026-12-19 10:31: initial creation
const (
	QuantTol = 1e-4
)

// QuantConfig is a model that each kind can quantize: n_embd 128 (one Q1 block), and a
// vocabulary that is not a multiple of 4 (an lm_head row after the last dot4).
//
// Revisions:
//   - 2026-12-19 10:31: initial creation
func QuantConfig() Config {
	return NewConfig(16, 67).WithLayers(2, 4, 128).WithBias(true)
}

// DecodedTwin gives a float32 model with the decoded weights of the quantized model q;
// the other tensors are those of q.
//
// Revisions:
//   - 2026-12-19 10:31: initial creation
//   - 2026-12-28 08:30: tb for the errors of the model
func DecodedTwin(tb testing.TB, q *GPT) *GPT {
	tb.Helper()

	m := must.Get(New(q.cfg)).Of(tb)
	must.Close(tb, m)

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
//
// Revisions:
//   - 2026-12-19 10:31: initial creation
func QuantPair(t *testing.T, kind algo.QKind) (*GPT, *GPT) {
	t.Helper()

	q := must.Get(New(QuantConfig())).Of(t)
	must.Close(t, q)
	q.InitWeights(5)

	if err := q.Quantize(kind); err != nil {
		t.Fatal(err)
	}

	f := DecodedTwin(t, q)
	q.SetThreads(2)
	f.SetThreads(2)

	return q, f
}

// Close tells if got is want within QuantTol.
//
// Revisions:
//   - 2026-12-19 10:31: initial creation
func Close(got, want float32) bool {
	return math.Abs(float64(got-want)) <= QuantTol*(1+math.Abs(float64(want)))
}

// TestQuantForward compares the losses and the last logits of quantized models with
// their float32 twins, each kind: B*T = 1 row (quantized dot4), 5 rows (dot4 with the
// decoded rows, DecodeRows) and 64 rows (blocked product).
//
// Revisions:
//   - 2026-12-19 10:31: initial creation
//   - 2026-12-22 17:55: decode quantized rows once for prompts (NEON decode kernels)
//   - 2026-12-28 08:30: the errors of the model
func TestQuantForward(t *testing.T) {
	t.Parallel()

	rng := rand.New(rand.NewPCG(7, 8))

	for _, kind := range []algo.QKind{algo.QKindQ8, algo.QKindQ4, algo.QKindQ1} {
		q, f := QuantPair(t, kind)

		for _, shape := range [][2]int{{1, 1}, {1, DecodeRowsQ1 + 1}, {4, 16}} {
			b, tt := shape[0], shape[1]
			x, y := make([]int32, b*tt), make([]int32, b*tt)

			for i := range x {
				x[i], y[i] = rng.Int32N(67), rng.Int32N(67)
			}

			var (
				got  = must.Get(q.Forward(x, y, b, tt)).Of(t)
				want = must.Get(f.Forward(x, y, b, tt)).Of(t)
			)

			if !Close(got, want) {
				t.Errorf(
					"%v B=%d T=%d: loss %v, float32 %v",
					kind,
					b,
					tt,
					got,
					want,
				)
			}

			must.Get(q.Forward(x, nil, b, tt)).Of(t)
			must.Get(f.Forward(x, nil, b, tt)).Of(t)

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
//
// Revisions:
//   - 2026-12-22 13:32: initial creation
const (
	IntDotTol = 0.05
)

// TestIntDotForward compares quantized models with the integer dot products on with their
// float32 twins. The logits without targets have few rows (dot4 path): they come from the
// integer kernels, and they are near the float32 ones, but not the same. The loss of B*T =
// 64 rows takes the blocked product: it is the float32 one (QuantTol).
//
// Revisions:
//   - 2026-12-22 13:32: initial creation
//   - 2026-12-22 14:10: integer dot products for Q1_0, and an --int8 table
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

			got, want := must.Get(q.Forward(x, y, b, tt)).
				Of(t),
				must.Get(f.Forward(x, y, b, tt)).
					Of(t)
			if b*tt > TileRows && !Close(got, want) {
				t.Fatalf("%s: loss %v, float32 %v", name, got, want)
			}

			must.Get(q.Forward(x, nil, b, tt)).Of(t)
			must.Get(f.Forward(x, nil, b, tt)).Of(t)

			if CheckIntLogits(t, name, q.Logits(), f.Logits()[:b*67]) {
				t.Fatalf("%s: the same logits as float32", name)
			}
		}
	}
}

// CheckIntLogits fails the test if a logit of got is farther than IntDotTol from want; it
// tells if all logits are the same (Close).
//
// Revisions:
//   - 2026-12-22 13:32: initial creation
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

// TestQuantLimits checks what a quantized model cannot do (ErrQuantized), and its sizes.
//
// Revisions:
//   - 2026-12-19 10:31: initial creation
//   - 2026-12-28 08:30: ErrQuantized for ZeroGrad, Backward and Update, not a panic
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

	x := []int32{1, 2, 3}
	must.Get(q.Forward(x, x, 1, len(x))).Of(t)

	for name, err := range map[string]error{
		"ZeroGrad": q.ZeroGrad(),
		"Backward": q.Backward(1),
		"Update":   q.Update(NewAdamW(BenchLR)),
	} {
		if !errors.Is(err, ErrQuantized) {
			t.Errorf("%s: %v, want %v", name, err, ErrQuantized)
		}
	}
}

// TestQuantKinds checks the kind of each quantized tensor: wte is Q8_0 when the kind is
// Q4_0 or Q1_0, the other tensors have the kind.
//
// Revisions:
//   - 2026-12-22 21:28: initial creation
func TestQuantKinds(t *testing.T) {
	t.Parallel()

	for _, kind := range []algo.QKind{algo.QKindQ8, algo.QKindQ4, algo.QKindQ1} {
		q, _ := QuantPair(t, kind)

		for _, i := range QuantTensors() {
			want := kind
			if i == TensorWte {
				want = algo.QKindQ8
			}

			if got := q.QuantTensor(i).Kind(); got != want {
				t.Errorf("%v: tensor %s is %v, want %v", kind, TensorName(i), got,
					want)
			}
		}
	}
}

// TestCropQuantized crops the context of a quantized model and compares the logits.
//
// Revisions:
//   - 2026-12-19 10:31: initial creation
func TestCropQuantized(t *testing.T) {
	t.Parallel()

	q, _ := QuantPair(t, algo.QKindQ4)

	var (
		c = must.Get(q.CropBlockSize(8)).Of(t)
		x = []int32{4, 5, 6}
	)

	must.Close(t, c)

	must.Get(q.Forward(x, nil, 1, len(x))).Of(t)
	want := slices.Clone(q.Logits()[:67])

	must.Get(c.Forward(x, nil, 1, len(x))).Of(t)

	if !slices.Equal(c.Logits()[:67], want) {
		t.Error("the cropped model gives other logits")
	}
}

// TestCropTeam checks that a cropped model has its own Team with the settings of the
// model: the cleanup of the model stops the Team of the model, also while the cropped
// model still runs.
//
// Revisions:
//   - 2026-12-22 21:28: initial creation
func TestCropTeam(t *testing.T) {
	t.Parallel()

	m := must.Get(New(QuantConfig())).Of(t)
	must.Close(t, m)

	if err := m.Apply(NewExec().WithThreads(3).WithIntDot(true)); err != nil {
		t.Fatal(err)
	}

	c := must.Get(m.CropBlockSize(8)).Of(t)
	must.Close(t, c)

	if c.workers.team == m.workers.team {
		t.Error("the cropped model uses the Team of the model")
	}

	if len(c.workers.team.workers) != 2 || c.Threads() != 3 || !c.workers.intDot ||
		c.Kernels() != m.Kernels() {
		t.Errorf("cropped: %d workers, %d threads, intDot %v, kernels %s",
			len(c.workers.team.workers), c.Threads(), c.workers.intDot, c.Kernels())
	}
}

// BenchmarkQuantForward measures Forward of a model with n_embd 768 (2 layers, vocabulary
// 8192) for 1, 16 and 64 tokens (last logits), float32 and each kind; for the kinds also
// with the integer dot products (<kind>int) for 1 and 16 tokens (few rows).
//
// Revisions:
//   - 2026-12-19 10:31: initial creation
//   - 2026-12-22 13:32: 8-bit activations with integer dot products (--int8)
//   - 2026-12-22 17:55: decode quantized rows once for prompts (NEON decode kernels)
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
		m := must.Get(New(cfg)).Of(b)
		must.Close(b, m)
		m.InitWeights(1)

		name := "f32"
		if kind != 0 {
			name = kind.String()
			if err := m.Quantize(kind); err != nil {
				b.Fatal(err)
			}
		}

		m.Eval()

		for _, n := range []int{1, 16, tokens} {
			b.Run(fmt.Sprintf("%s/%d", name, n), func(b *testing.B) {
				for b.Loop() {
					must.Get(m.Forward(x[:n], nil, 1, n)).Of(b)
				}
			})
		}

		if kind.IntDot() {
			BenchIntForward(b, m, x, name)
		}
	}
}

// BenchIntForward measures Forward of m with the integer dot products for 1 and 16 tokens.
//
// Revisions:
//   - 2026-12-22 13:32: initial creation
func BenchIntForward(b *testing.B, m *GPT, x []int32, name string) {
	b.Helper()

	if err := m.Apply(NewExec().WithIntDot(true)); err != nil {
		b.Fatal(err)
	}

	for _, n := range []int{1, 16} {
		b.Run(fmt.Sprintf("%sint/%d", name, n), func(b *testing.B) {
			for b.Loop() {
				must.Get(m.Forward(x[:n], nil, 1, n)).Of(b)
			}
		})
	}
}

// GeluCase is one case of TestForwardGelu: the kernel set, the kind of the weights (0 for
// float32), the integer dot products, the rows n and the output columns oc.
//
// Revisions:
//   - 2026-12-23 19:48: initial creation
type GeluCase struct {
	kern   *algo.Kernels
	kind   algo.QKind
	intDot bool
	n, oc  int
}

// TestForwardGelu compares ForwardGelu with Forward and the GELU of GeluRows, bit for bit,
// and the next product (IntInput takes the blocks of ForwardGelu) with the next product after
// them: float32 and Q4 weights, the integer dot products off and on, 1, 5 and 30 rows (30:
// the blocked product), and 128 and 100 output columns (100: no blocks, float32 only).
//
// Revisions:
//   - 2026-12-23 19:48: initial creation
func TestForwardGelu(t *testing.T) {
	t.Parallel()

	rng := rand.New(rand.NewPCG(11, 12))

	for _, k := range algo.AllKernels() {
		for _, kind := range []algo.QKind{0, algo.QKindQ4} {
			for _, sh := range [][2]int{{1, 128}, {5, 128}, {30, 128}, {1, 100}} {
				for _, on := range []bool{false, true} {
					GeluCase{k, kind, on, sh[0], sh[1]}.Run(t, rng)
				}
			}
		}
	}
}

// Run checks one case: c_fc with GELU, then c_proj, as in BlockForward. Then it changes
// the GELU values: the next product converts them again (the blocks are used one time).
//
// Revisions:
//   - 2026-12-23 19:48: initial creation
func (gc GeluCase) Run(t *testing.T, rng *rand.Rand) {
	t.Helper()

	const c = 64

	// a Q4 row of c_proj is a multiple of 32 values
	if gc.kind != 0 && gc.oc%algo.QBlock8 != 0 {
		return
	}

	pool := NewPool(3, gc.kern)
	pool.intDot = gc.intDot

	defer pool.team.Stop()

	var (
		n, oc = gc.n, gc.oc
		name  = gc.String()
		fc    = GeluAffine(t, rng, gc.kind, [2]int{oc, c})
		proj  = GeluAffine(t, rng, gc.kind, [2]int{c, oc})
		inp   = RandomSlice(rng, n*c)
		d     = MatmulDims{pool: pool, n: n, c: c, oc: oc}
		next  = MatmulDims{pool: pool, n: n, c: oc, oc: c}
		want  = GeluBuffers(n, oc, c)
		got   = GeluBuffers(n, oc, c)
	)

	d.Forward(want[0], inp, fc)
	GeluRows(d, want[1], want[0])
	next.Forward(want[2], want[1], proj)

	d.ForwardGelu(got[0], got[1], inp, fc)
	next.Forward(got[2], got[1], proj)

	for i, part := range []string{"c_fc", "gelu", "c_proj"} {
		if !slices.Equal(got[i], want[i]) {
			t.Fatalf("%s: %s differs", name, part)
		}
	}

	got[1][0], want[1][0] = got[1][0]+1, want[1][0]+1
	next.Forward(want[2], want[1], proj)
	next.Forward(got[2], got[1], proj)

	if !slices.Equal(got[2], want[2]) {
		t.Fatalf("%s: c_proj after a change of the GELU values differs", name)
	}
}

// String names the case.
//
// Revisions:
//   - 2026-12-23 19:48: initial creation
func (gc GeluCase) String() string {
	return fmt.Sprintf("%s %v int %v n %d oc %d", gc.kern.Name(), gc.kind, gc.intDot, gc.n,
		gc.oc)
}

// GeluBuffers gives the outputs of c_fc (n x oc), of the GELU (n x oc) and of c_proj
// (n x c).
//
// Revisions:
//   - 2026-12-23 19:48: initial creation
func GeluBuffers(n, oc, c int) [3][]float32 {
	return [3][]float32{make([]float32, n*oc), make([]float32, n*oc), make([]float32, n*c)}
}

// GeluRows is the GELU of ForwardGelu: with few rows and blocks one kernel call for each
// row (the parts of ForwardGelu are multiples of QBlock8 values, thus no part has a
// shorter tail than the row; a SIMD kernel calculates the tail of a call with other
// bits), else GeluForward of the Pool.
//
// Revisions:
//   - 2026-12-23 19:48: initial creation
func GeluRows(d MatmulDims, gelu, out []float32) {
	if d.n >= TileRows*d.pool.threads || d.oc%algo.QBlock8 != 0 {
		d.pool.GeluForward(gelu, out)

		return
	}

	for i := range d.n {
		d.pool.kern.GeluForward(RowOf(gelu, i, d.oc), RowOf(out, i, d.oc))
	}
}

// GeluAffine gives a random weight of shape[0] rows of shape[1] values with a bias,
// quantized as kind (float32 for 0).
//
// Revisions:
//   - 2026-12-23 19:48: initial creation
func GeluAffine(t *testing.T, rng *rand.Rand, kind algo.QKind, shape [2]int) Affine {
	t.Helper()

	p := NewAffine(RandomSlice(rng, shape[0]*shape[1]), RandomSlice(rng, shape[0]))
	if kind == 0 {
		return p
	}

	q, err := algo.Quantize(kind, p.weight, shape[0], shape[1])
	if err != nil {
		t.Fatal(err)
	}

	p.q = q

	return p
}

// TestPackQuant checks that Apply with the integer dot products makes the packed copy of
// the Q4 tensors (QuantBytes grows) and frees it without them, and that the logits of 1
// and 3 rows are the same bit for bit with and without the copy.
//
// Revisions:
//   - 2026-12-23 22:08: initial creation
func TestPackQuant(t *testing.T) {
	t.Parallel()

	q, _ := QuantPair(t, algo.QKindQ4)
	base := QuantBytes(q)

	if err := q.Apply(NewExec().WithThreads(2).WithIntDot(true)); err != nil {
		t.Fatal(err)
	}

	if QuantBytes(q) <= base {
		t.Fatalf("packed: %d bytes, %d without", QuantBytes(q), base)
	}

	x := []int32{5, 17, 33}

	for _, n := range []int{1, 3} {
		must.Get(q.Forward(x[:n], nil, 1, n)).Of(t)
		packed := slices.Clone(q.Logits())

		for _, m := range q.quant {
			if m != nil {
				m.UnpackInt()
			}
		}

		must.Get(q.Forward(x[:n], nil, 1, n)).Of(t)

		if !slices.Equal(q.Logits(), packed) {
			t.Fatalf("%d rows: other logits with the packed copy", n)
		}

		must.OK(t, PackQuant(q))
	}

	if err := q.Apply(NewExec().WithThreads(2)); err != nil {
		t.Fatal(err)
	}

	if QuantBytes(q) != base {
		t.Fatalf("not packed: %d bytes, want %d", QuantBytes(q), base)
	}
}
