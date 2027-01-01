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

// TestMisuse checks that each wrong use of the model gives ErrInput or ErrState, not a
// panic: a model that New did not make, a closed model, wrong sizes, token ids outside the
// vocabulary, a wrong order of the calls, and options that NewGenerateOptions did not make.
//
// Revisions:
//   - 2026-12-28 08:30: initial creation
//   - 2026-12-28 10:00: a closed model (ClosedCases)
//   - 2027-01-01 08:54: the repeat penalty (PenaltyCases)
func TestMisuse(t *testing.T) {
	t.Parallel()

	var (
		m   = must.Get(New(QuantConfig())).Of(t)
		x   = []int32{1, 2, 3}
		opt = NewGenerateOptions(rand.New(rand.NewPCG(1, 2))).WithMaxNewTokens(2)
	)

	must.Close(t, m)
	m.InitWeights(7)

	var (
		cases   = MisuseCases(t, m, x, opt)
		closed  = ClosedCases(t, x, opt)
		penalty = PenaltyCases(m, x, opt)
	)

	for _, c := range slices.Concat(cases, closed, penalty) {
		if !errors.Is(c.err, c.want) {
			t.Errorf("%s: %v, want %v", c.name, c.err, c.want)
		}
	}
}

// Misuse is one case of TestMisuse: the error of a call and the error that it must be.
//
// Revisions:
//   - 2026-12-28 08:30: initial creation
type Misuse struct {
	name      string
	err, want error
}

// MisuseCases makes the calls of TestMisuse on a zero GPT, the model m (block_size 16,
// vocabulary 67, train mode, before the first Forward), the token ids x and the options
// opt. The order of the calls is important: Backward and Update come before Forward.
//
// Revisions:
//   - 2026-12-28 08:30: initial creation
//   - 2027-01-01 08:17: top p
func MisuseCases(tb testing.TB, m *GPT, x []int32, opt GenerateOptions) []Misuse {
	tb.Helper()

	var (
		zero     = new(GPT)
		backward = m.Backward(1)
		update   = m.Update(NewAdamW(BenchLR))
	)

	_, zeroForward := zero.Forward(x, nil, 1, len(x))
	_, zeroGenerate := zero.Generate(x, opt)
	_, badConfig := New(NewConfig(16, 67).WithLayers(2, 3, 128))
	_, noSizes := New(NewConfig(0, 67))
	_, badQuant := NewQuantized(NewConfig(16, 0), [NumTensors]*algo.QMatrix{})
	_, long := m.Forward(make([]int32, 17), nil, 1, 17)
	_, short := m.Forward(x, nil, 2, len(x))
	_, badID := m.Forward([]int32{1, 67, 3}, nil, 1, len(x))
	_, badTarget := m.Forward(x, []int32{1, -1, 3}, 1, len(x))
	_, crop0 := m.CropBlockSize(0)
	_, crop17 := m.CropBlockSize(17)
	_, empty := m.Generate(nil, opt)
	bare := opt
	bare.rng = nil
	_, noRng := m.Generate(x, bare)
	_, temp := m.Generate(x, opt.WithTemperature(0))
	_, topK := m.Generate(x, opt.WithTopK(-1))
	_, topP0 := m.Generate(x, opt.WithTopP(0))
	_, topP2 := m.Generate(x, opt.WithTopP(1.5))
	_, topPNaN := m.Generate(x, opt.WithTopP(math.NaN()))

	m.Eval()
	must.Get(m.Forward(x, x, 1, len(x))).Of(tb)

	return []Misuse{
		{"zero model Forward", zeroForward, ErrState},
		{"zero model Generate", zeroGenerate, ErrState},
		{"zero model ResetCache", zero.ResetCache(4), ErrState},
		{"zero model ZeroGrad", zero.ZeroGrad(), ErrState},
		{"n_embd not a multiple of n_head", badConfig, ErrInput},
		{"block_size 0", noSizes, ErrInput},
		{"NewQuantized with vocab_size 0", badQuant, ErrInput},
		{"Backward before Forward", backward, ErrState},
		{"Update before ZeroGrad", update, ErrState},
		{"17 positions with block_size 16", long, ErrInput},
		{"less inputs than B*T", short, ErrInput},
		{"input id 67 in a vocabulary of 67", badID, ErrInput},
		{"target id -1", badTarget, ErrInput},
		{"CropBlockSize(0)", crop0, ErrInput},
		{"CropBlockSize(17)", crop17, ErrInput},
		{"an empty prompt", empty, ErrInput},
		{"options without a random source", noRng, ErrInput},
		{"temperature 0", temp, ErrInput},
		{"top_k -1", topK, ErrInput},
		{"top_p 0", topP0, ErrInput},
		{"top_p 1.5", topP2, ErrInput},
		{"top_p NaN", topPNaN, ErrInput},
		{"ResetCache(0)", m.ResetCache(0), ErrInput},
		{"Backward in eval mode", m.Backward(1), ErrState},
	}
}

// PenaltyCases makes the calls of TestMisuse with a repeat penalty that is not a float32
// more than 0: 0, -1, 1e-50 (0 as float32), 1e39 (+Inf as float32), +Inf and NaN.
//
// Revisions:
//   - 2027-01-01 08:54: initial creation
func PenaltyCases(m *GPT, x []int32, opt GenerateOptions) []Misuse {
	cases := make([]Misuse, 0, 6)

	for _, p := range []float64{0, -1, 1e-50, 1e39, math.Inf(1), math.NaN()} {
		_, err := m.Generate(x, opt.WithRepeatPenalty(p))
		name := fmt.Sprintf("repetition_penalty %g", p)
		cases = append(cases, Misuse{name, err, ErrInput})
	}

	return cases
}

// ClosedCases makes the calls of TestMisuse on a closed model: each call that can fail
// gives ErrState.
//
// Revisions:
//   - 2026-12-28 10:00: initial creation
func ClosedCases(tb testing.TB, x []int32, opt GenerateOptions) []Misuse {
	tb.Helper()

	m := must.Get(New(QuantConfig())).Of(tb)
	m.InitWeights(7)
	must.OK(tb, m.Close())

	var (
		_, forward  = m.Forward(x, x, 1, len(x))
		_, generate = m.Generate(x, opt)
		_, crop     = m.CropBlockSize(8)
		path        = filepath.Join(tb.TempDir(), "ckpt.bin")
	)

	return []Misuse{
		{"closed model Forward", forward, ErrState},
		{"closed model Generate", generate, ErrState},
		{"closed model ResetCache", m.ResetCache(4), ErrState},
		{"closed model ForwardCached", m.ForwardCached(x), ErrState},
		{"closed model ZeroGrad", m.ZeroGrad(), ErrState},
		{"closed model Backward", m.Backward(1), ErrState},
		{"closed model Update", m.Update(NewAdamW(BenchLR)), ErrState},
		{"closed model CropBlockSize", crop, ErrState},
		{"closed model Save", m.Save(path, NewInfo("test")), ErrState},
		{"closed model Apply", m.Apply(NewExec()), ErrState},
		{"closed model Quantize", m.Quantize(algo.QKindQ8), ErrState},
	}
}

// TestClose checks Close: it stops the goroutines of the model, a second Close and Close
// of a nil model give nil, and the methods without an error result do not panic on a
// closed model or on the zero GPT.
//
// Revisions:
//   - 2026-12-28 10:00: initial creation
func TestClose(t *testing.T) {
	t.Parallel()

	m := must.Get(New(QuantConfig())).Of(t)
	m.SetThreads(4)

	team := m.workers.team

	for range 2 {
		if err := m.Close(); err != nil {
			t.Fatal(err)
		}
	}

	if err := (*GPT)(nil).Close(); err != nil {
		t.Error(err)
	}

	if len(team.workers) != 0 {
		t.Errorf("%d workers after Close", len(team.workers))
	}

	for name, g := range map[string]*GPT{"closed": m, "zero": new(GPT)} {
		CheckInert(t, name, g)
	}
}

// CheckInert calls each method of g without an error result; g is closed or the zero GPT.
// The values must be those of an empty model.
//
// Revisions:
//   - 2026-12-28 10:00: initial creation
func CheckInert(t *testing.T, name string, g *GPT) {
	t.Helper()

	g.SetThreads(3)
	g.InitWeights(1)
	g.Eval()
	g.Train()

	var (
		none  Config
		norm  = g.ClipGradNorm(1)
		sizes = []int{
			g.Threads(),
			g.NumParams(),
			len(g.Params()),
			len(g.Grads()),
			len(g.Logits()),
			len(g.Losses()),
			len(g.Tensor(0)),
		}
	)

	if slices.Max(sizes) != 0 || norm != 0 || g.Quantized() || g.QuantTensor(0) != nil ||
		g.Config() != none || g.Kernels() != "" {
		t.Errorf(
			"%s: sizes %v, norm %g, quantized %v, config %+v, kernels %q",
			name,
			sizes,
			norm,
			g.Quantized(),
			g.Config(),
			g.Kernels(),
		)
	}
}

// TestTensorIndex checks that a tensor index outside 0..NumTensors-1 gives nil or "", not a
// panic, for a float32 and a quantized model, and that the indices inside give a tensor.
//
// Revisions:
//   - 2026-12-28 14:00: initial creation
func TestTensorIndex(t *testing.T) {
	t.Parallel()

	var (
		m = must.Get(New(QuantConfig())).Of(t)
		q = must.Get(New(QuantConfig())).Of(t)
	)

	must.Close(t, m)
	must.Close(t, q)
	must.OK(t, q.Quantize(algo.QKindQ8))

	for _, i := range []int{-1, NumTensors, NumTensors + 1} {
		for name, g := range map[string]*GPT{"float32": m, "quantized": q} {
			if g.Tensor(i) != nil || g.QuantTensor(i) != nil || TensorName(i) != "" {
				t.Errorf(
					"%s: tensor %d: got %v, %v, %q, want empty values",
					name,
					i,
					g.Tensor(i),
					g.QuantTensor(i),
					TensorName(i),
				)
			}
		}
	}

	if TensorName(0) != "wte" || len(m.Tensor(NumTensors-1)) == 0 || q.QuantTensor(0) == nil {
		t.Error("a tensor inside 0..NumTensors-1 is missing")
	}
}
