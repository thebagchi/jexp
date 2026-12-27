package internal

import (
	"math"
	"math/rand/v2"
	"slices"
	"testing"

	"github.com/thebagchi/jexp/nn/nanogpt_go/simd/algo"
)

// Q8CacheTol is the tolerance of the logits with the Q8 KV cache (CheckForwardCached):
// the largest error of TestForwardCachedQ8 is 1.8e-3 in each kernel set (2026-12-27), a
// wrong row or scale gives errors of 0.1 and more.
//
// Revisions:
//   - 2026-12-27 06:00: initial creation
const (
	Q8CacheTol = 5e-3
)

// CacheSteps are the parts of the test sequence that TestForwardCached gives to
// ForwardCached, one call for each part: a prompt of 3 tokens, a part of 4 tokens after
// it (several new rows after cached rows), and then one token at a time, to block_size.
//
// Revisions:
//   - 2026-12-22 22:23: initial creation
func CacheSteps() []int {
	return []int{3, 4, 1, 1, 1, 1, 1, 1, 1, 1, 1}
}

// CacheModel gives a model of QuantConfig in eval mode (2 goroutines) with random
// weights, quantized with kind (0: float32).
//
// Revisions:
//   - 2026-12-22 22:23: initial creation
func CacheModel(t *testing.T, kind algo.QKind) *GPT {
	t.Helper()

	m := New(QuantConfig())
	m.InitWeights(7)

	if kind != 0 {
		if err := m.Quantize(kind); err != nil {
			t.Fatal(err)
		}
	}

	m.SetThreads(2)
	m.Eval()

	return m
}

// TestForwardCached compares the logits of ForwardCached with the logits of Forward on
// the full sequence (no cache), after each part of CacheSteps, for float32 and each kind,
// with the best kernel set (float16 rows if it has HalfRows) and with go (float32 rows).
//
// Revisions:
//   - 2026-12-22 22:23: initial creation
//   - 2026-12-26 05:00: the kernel sets go and the best (float16 and float32 rows)
func TestForwardCached(t *testing.T) {
	t.Parallel()

	for _, kern := range []*algo.Kernels{algo.AllKernels()[0], algo.GoKernels()} {
		for _, kind := range []algo.QKind{0, algo.QKindQ8, algo.QKindQ4, algo.QKindQ1} {
			m := CacheModel(t, kind)
			m.workers.kern = kern
			CheckForwardCached(t, m, kind, QuantTol)
		}
	}
}

// TestForwardCachedQ8 is TestForwardCached with the Q8 KV cache (WithCacheQ8) in each
// kernel set: the keys, the values and q of the scores are Q8 blocks, thus the logits
// are near those of Forward (Q8CacheTol), not the same.
//
// Revisions:
//   - 2026-12-27 06:00: initial creation
func TestForwardCachedQ8(t *testing.T) {
	t.Parallel()

	for _, kern := range algo.AllKernels() {
		for _, kind := range []algo.QKind{0, algo.QKindQ8, algo.QKindQ4} {
			m := CacheModel(t, kind)
			m.workers.kern = kern
			m.kv.q8 = true
			CheckForwardCached(t, m, kind, Q8CacheTol)

			if m.kv.kq == nil {
				t.Fatalf("%s %v: the cache is not Q8", kern.Name(), kind)
			}
		}
	}
}

// CheckForwardCached is TestForwardCached for one model.
//
// Revisions:
//   - 2026-12-26 05:00: initial creation
//   - 2026-12-27 06:00: the tolerance tol (as QuantTol)
func CheckForwardCached(t *testing.T, m *GPT, kind algo.QKind, tol float64) {
	t.Helper()

	var (
		vocab = m.cfg.vocabSize
		seq   = make([]int32, m.cfg.blockSize)
		n     = 0
		tok   = int32(0)
	)

	for i := range seq {
		seq[i] = tok
		tok = (tok + 13) % 61 // ids below the vocabulary of QuantConfig (67)
	}

	m.ResetCache(len(seq))

	for _, part := range CacheSteps() {
		m.ForwardCached(seq[n : n+part])
		n += part
		got := slices.Clone(m.Logits()[:vocab])

		m.Forward(seq[:n], nil, 1, n)

		for i, want := range m.Logits()[:vocab] {
			if math.Abs(float64(got[i]-want)) > tol*(1+math.Abs(float64(want))) {
				t.Fatalf("%s %v, %d tokens: logit %d %v, no cache %v",
					m.workers.kern.Name(), kind, n, i, got[i], want)
			}
		}
	}

	if m.CacheLen() != len(seq) {
		t.Errorf("%v: %d positions in the cache, want %d", kind, m.CacheLen(),
			len(seq))
	}
}

// RefGenerate is Generate without a KV cache: each new token runs the full window, and the
// token selection is the code before SampleToken (SortKeepTopK, RefDrawToken).
//
// Revisions:
//   - 2026-12-22 22:23: initial creation
//   - 2026-12-23 18:51: select the next token on the float32 logits
func RefGenerate(m *GPT, prompt []int32, opt GenerateOptions) []int32 {
	var (
		vocab  = m.cfg.vocabSize
		seq    = slices.Clone(prompt)
		scores = make([]float64, vocab)
	)

	for range opt.maxNewTokens {
		cond := seq[max(0, len(seq)-m.cfg.blockSize):]
		m.Forward(cond, nil, 1, len(cond))

		for i, v := range m.Logits()[:vocab] {
			scores[i] = float64(v) / opt.temperature
		}

		SortKeepTopK(scores, opt.topK)
		seq = append(seq, RefDrawToken(scores, opt.rng))
	}

	return seq
}

// TestGenerateCache compares Generate with RefGenerate (the same seed): 30 new tokens
// after a prompt of 2, so that the sequence becomes longer than block_size (16) and the
// window moves.
//
// Revisions:
//   - 2026-12-22 22:23: initial creation
func TestGenerateCache(t *testing.T) {
	t.Parallel()

	var (
		m      = CacheModel(t, 0)
		prompt = []int32{5, 9}
	)

	// options with the same seed for each call
	opt := func() GenerateOptions {
		return NewGenerateOptions(rand.New(rand.NewPCG(3, 4))).WithMaxNewTokens(30)
	}

	var (
		got  = m.Generate(prompt, opt())
		want = RefGenerate(m, prompt, opt())
	)

	if !slices.Equal(got, want) {
		t.Errorf("with the cache %v,\nwithout %v", got, want)
	}
}

// TestGenerateFullWindow checks Generate with a prompt of block_size tokens (no cache)
// against RefGenerate.
//
// Revisions:
//   - 2026-12-22 22:23: initial creation
func TestGenerateFullWindow(t *testing.T) {
	t.Parallel()

	var (
		m      = CacheModel(t, algo.QKindQ8)
		prompt = make([]int32, m.cfg.blockSize)
	)

	for i := range prompt {
		prompt[i] = int32(i % 7)
	}

	// options with the same seed for each call
	opt := func() GenerateOptions {
		return NewGenerateOptions(rand.New(rand.NewPCG(5, 6))).WithMaxNewTokens(4)
	}

	var (
		got  = m.Generate(prompt, opt())
		want = RefGenerate(m, prompt, opt())
	)

	if !slices.Equal(got, want) {
		t.Errorf("full window %v, without the cache %v", got, want)
	}
}

// TestCachePanics checks that ForwardCached stops when the new tokens do not fit.
//
// Revisions:
//   - 2026-12-22 22:23: initial creation
func TestCachePanics(t *testing.T) {
	t.Parallel()

	m := CacheModel(t, 0)
	m.ResetCache(4)

	defer func() {
		if recover() == nil {
			t.Error("no panic for 5 tokens in a cache of 4")
		}
	}()

	m.ForwardCached([]int32{1, 2, 3, 4, 5})
}
