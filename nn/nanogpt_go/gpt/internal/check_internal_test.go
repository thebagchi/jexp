package internal

import (
	"errors"
	"math/rand/v2"
	"testing"

	"github.com/thebagchi/jexp/nn/nanogpt_go/internal/must"
	"github.com/thebagchi/jexp/nn/nanogpt_go/simd/algo"
)

// TestMisuse checks that each wrong use of the model gives ErrInput or ErrState, not a
// panic: a model that New did not make, wrong sizes, token ids outside the vocabulary, a
// wrong order of the calls, and options that NewGenerateOptions did not make.
//
// Revisions:
//   - 2026-12-28 08:30: initial creation
func TestMisuse(t *testing.T) {
	t.Parallel()

	var (
		m   = must.Get(New(QuantConfig())).Of(t)
		x   = []int32{1, 2, 3}
		opt = NewGenerateOptions(rand.New(rand.NewPCG(1, 2))).WithMaxNewTokens(2)
	)

	m.InitWeights(7)

	for _, c := range MisuseCases(t, m, x, opt) {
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
		{"ResetCache(0)", m.ResetCache(0), ErrInput},
		{"Backward in eval mode", m.Backward(1), ErrState},
	}
}
