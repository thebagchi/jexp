package internal

import (
	"errors"
	"fmt"
	"math"
	"math/rand/v2"
	"runtime/debug"
	"slices"
	"testing"

	"github.com/thebagchi/jexp/nn/nanogpt_go/internal/must"
	"github.com/thebagchi/jexp/nn/nanogpt_go/simd/algo"
)

// Q8CacheTol is the tolerance of the logits with the Q8 KV cache (CheckForwardCached):
// the largest error of TestForwardCachedQ8 is 1.8e-3 in each kernel set (2026-12-27), a
// wrong row or scale gives errors of 0.1 and more. Q4CacheTol and Q1CacheTol are the same
// for the Q4 and the Q1 caches (TestForwardCachedQuant): the largest errors are 2.7e-2 (Q4)
// and 0.14 (Q1) on the PC (2027-01-01). These errors are as large as the errors of a wrong
// row, so the check of the Q4 and Q1 kernels is the comparison with the go kernels
// (QuantTol) and the tests of algo (TestKernelsQRows).
//
// Revisions:
//   - 2026-12-27 06:00: initial creation
//   - 2027-01-01 21:21: Q4CacheTol and Q1CacheTol
const (
	Q8CacheTol = 5e-3
	Q4CacheTol = 5e-2
	Q1CacheTol = 0.3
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

	m := must.Get(New(QuantConfig())).Of(t)
	must.Close(t, m)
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
			m.kv.kind = CacheQ8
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
//   - 2027-01-01 21:03: the tokens of CacheSeq
func CheckForwardCached(t *testing.T, m *GPT, kind algo.QKind, tol float64) {
	t.Helper()

	var (
		vocab = m.cfg.vocabSize
		seq   = CacheSeq(m)
		n     = 0
	)

	must.OK(t, m.ResetCache(len(seq)))

	for _, part := range CacheSteps() {
		must.OK(t, m.ForwardCached(seq[n:n+part]))
		n += part
		got := slices.Clone(m.Logits()[:vocab])

		must.Get(m.Forward(seq[:n], nil, 1, n)).Of(t)

		for i, want := range m.Logits()[:vocab] {
			if math.Abs(float64(got[i]-want)) > tol*(1+math.Abs(float64(want))) {
				t.Fatalf("%s %v, %d tokens: logit %d %v, no cache %v",
					m.workers.kern.Name(), kind, n, i, got[i], want)
			}
		}
	}

	if CacheLen(m) != len(seq) {
		t.Errorf("%v: %d positions in the cache, want %d", kind, CacheLen(m),
			len(seq))
	}
}

// RefGenerate is Generate without a KV cache: each new token runs the full window, and the
// token selection is the code before SampleToken (SortKeepTopK, RefDrawToken).
//
// Revisions:
//   - 2026-12-22 22:23: initial creation
//   - 2026-12-23 18:51: select the next token on the float32 logits
//   - 2026-12-28 08:30: tb for the errors of the model
func RefGenerate(tb testing.TB, m *GPT, prompt []int32, opt GenerateOptions) []int32 {
	tb.Helper()

	var (
		vocab  = m.cfg.vocabSize
		seq    = slices.Clone(prompt)
		scores = make([]float64, vocab)
	)

	for range opt.maxNewTokens {
		cond := seq[max(0, len(seq)-m.cfg.blockSize):]
		must.Get(m.Forward(cond, nil, 1, len(cond))).Of(tb)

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
		got  = must.Get(m.Generate(prompt, opt())).Of(t)
		want = RefGenerate(t, m, prompt, opt())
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
		got  = must.Get(m.Generate(prompt, opt())).Of(t)
		want = RefGenerate(t, m, prompt, opt())
	)

	if !slices.Equal(got, want) {
		t.Errorf("full window %v, without the cache %v", got, want)
	}
}

// TestCacheErrors checks the errors of ForwardCached: ErrState before ResetCache, ErrInput
// for new tokens that do not fit, no tokens, and an id outside the vocabulary. The cache
// does not change after an error.
//
// Revisions:
//   - 2026-12-22 22:23: initial creation (TestCachePanics)
//   - 2026-12-28 08:30: errors, not a panic (TestCacheErrors)
func TestCacheErrors(t *testing.T) {
	t.Parallel()

	m := CacheModel(t, 0)
	if err := m.ForwardCached([]int32{1}); !errors.Is(err, ErrState) {
		t.Errorf("before ResetCache: %v, want %v", err, ErrState)
	}

	must.OK(t, m.ResetCache(4))

	for _, in := range [][]int32{{1, 2, 3, 4, 5}, {}, {1, 67}, {-1}} {
		if err := m.ForwardCached(in); !errors.Is(err, ErrInput) {
			t.Errorf("%v: %v, want %v", in, err, ErrInput)
		}
	}

	if CacheLen(m) != 0 {
		t.Errorf("%d positions in the cache after the errors, want 0", CacheLen(m))
	}

	must.OK(t, m.ForwardCached([]int32{1, 2, 3, 4}))
}

// CacheAllocRuns is the number of tokens that CachedAllocs counts (after one token that is
// not counted); with the prompt of 3 tokens they fit into the block of QuantConfig (16).
// CacheAllocTries is the number of tries of TestForwardCachedAllocs.
//
// Revisions:
//   - 2026-12-28 00:30: initial creation
const (
	CacheAllocRuns  = 8
	CacheAllocTries = 3
)

// TestForwardCachedAllocs checks that ForwardCached of one new token makes no heap object
// (no garbage for each token of Generate): for the best kernel set and go, float32 and
// each kind, with and without the integer dot products, for each cache of AllocCaches. A
// sync.Pool can grow its queue of a P (one heap object) for a few tokens, when an object
// comes back on another P; garbage for each token shows in each try, thus the test takes
// the smallest count of CacheAllocTries tries. The race detector makes sync.Pool drop
// objects at random, thus the test does not run with it; a garbage collection empties the
// pools, thus the garbage collector is off while the test runs.
//
// Revisions:
//   - 2026-12-28 00:30: initial creation
//   - 2027-01-01 21:03: the Q4 and Q1 caches (AllocCaches)
//
//nolint:paralleltest // AllocsPerRun counts the objects of all goroutines
func TestForwardCachedAllocs(t *testing.T) {
	if RaceEnabled {
		t.Skip("the race detector drops objects of sync.Pool")
	}

	defer debug.SetGCPercent(debug.SetGCPercent(-1))

	for _, kern := range []*algo.Kernels{algo.AllKernels()[0], algo.GoKernels()} {
		for _, kind := range []algo.QKind{0, algo.QKindQ8, algo.QKindQ4, algo.QKindQ1} {
			for mode := range 2 * len(AllocCaches()) {
				m := CacheModel(t, kind)
				m.workers.kern = kern
				m.workers.intDot = mode&1 != 0
				m.kv.kind = AllocCaches()[mode/2]
				must.OK(t, PackQuant(m))

				if n := CachedAllocs(t, m); n != 0 {
					t.Errorf("%s %v int8 %v cache %v: %.1f objects/token",
						kern.Name(), kind, m.workers.intDot, m.kv.kind, n)
				}
			}
		}
	}
}

// CachedAllocs gives the smallest number of heap objects for each token of ForwardCached in
// CacheAllocTries tries: a new cache, a prompt of 3 tokens, then CacheAllocRuns tokens.
//
// No benchmark: the measurement of TestForwardCachedAllocs.
//
// Revisions:
//   - 2026-12-28 00:30: initial creation
//   - 2026-12-28 08:30: tb for the errors of the model
func CachedAllocs(tb testing.TB, m *GPT) float64 {
	tb.Helper()

	var (
		best = math.Inf(1)
		tok  = make([]int32, 1) // a new slice in each run would be a heap object
	)

	for range CacheAllocTries {
		must.OK(tb, m.ResetCache(m.cfg.blockSize))
		must.OK(tb, m.ForwardCached([]int32{1, 2, 3}))

		best = min(best, testing.AllocsPerRun(CacheAllocRuns, func() {
			tok[0] = int32(m.kv.n % 61)
			must.OK(tb, m.ForwardCached(tok))
		}))
	}

	return best
}

// TestCacheQ8AfterEval checks that the Q8 cache of Apply stays after Eval (sample calls
// Apply, then Eval): before 2026-12-28, Eval made the cache float16 again.
//
// Revisions:
//   - 2026-12-28 00:30: initial creation
func TestCacheQ8AfterEval(t *testing.T) {
	t.Parallel()

	m := must.Get(New(QuantConfig())).Of(t)
	must.Close(t, m)
	m.InitWeights(7)

	if err := m.Apply(NewExec().WithThreads(1).WithCacheQ8(true)); err != nil {
		t.Fatal(err)
	}

	m.Eval()
	must.OK(t, m.ResetCache(m.cfg.blockSize))

	if m.kv.kq == nil {
		t.Fatal("after Apply (Q8 cache) and Eval, the cache is not Q8")
	}
}

// TestForwardCachedF32 is TestForwardCached with the float32 KV cache (WithCacheF32) in each
// kernel set: float32 rows also with the kernel sets of HalfRows. The Exec of the last kind
// wins, the kind stays after Eval, and off gives the cache of the kernel set again (float16,
// float32 with go).
//
// Revisions:
//   - 2027-01-01 19:58: initial creation
func TestForwardCachedF32(t *testing.T) {
	t.Parallel()

	for _, kern := range algo.AllKernels() {
		for _, kind := range []algo.QKind{0, algo.QKindQ8, algo.QKindQ4} {
			m := CacheModel(t, kind)
			m.workers.kern = kern
			m.kv.kind = CacheF32
			CheckForwardCached(t, m, kind, QuantTol)

			if m.kv.k == nil || m.kv.kh != nil || m.kv.kq != nil {
				t.Fatalf("%s %v: the cache is not float32", kern.Name(), kind)
			}
		}
	}

	CheckCacheKinds(t)
}

// CheckCacheKinds checks the kind of the KV cache after Apply and Eval for each order of
// the WithCache options: the last call wins, off changes only its own kind, and Q1 with
// heads of 32 values is the cache of the kernel set.
//
// Revisions:
//   - 2027-01-01 19:58: initial creation
//   - 2027-01-01 21:03: the Q4 and Q1 kinds (the kind of the blocks)
func CheckCacheKinds(t *testing.T) {
	t.Helper()

	m := must.Get(New(QuantConfig())).Of(t)
	must.Close(t, m)
	m.InitWeights(7)

	e := NewExec()

	for _, c := range []struct {
		name  string
		ex    Exec
		f32   bool
		quant algo.QKind
	}{
		{"f32", e.WithCacheF32(true), true, 0},
		{"q8 then f32", e.WithCacheQ8(true).WithCacheF32(true), true, 0},
		{"f32 then q8", e.WithCacheF32(true).WithCacheQ8(true), false, algo.QKindQ8},
		{"f32 off", e.WithCacheF32(true).WithCacheF32(false), false, 0},
		{"q8, f32 off", e.WithCacheQ8(true).WithCacheF32(false), false, algo.QKindQ8},
		{"q8 then q4", e.WithCacheQ8(true).WithCacheQ4(true), false, algo.QKindQ4},
		{"q1 then f32", e.WithCacheQ1(true).WithCacheF32(true), true, 0},
		{"q1, heads of 32", e.WithCacheQ1(true), false, 0},
	} {
		must.OK(t, m.Apply(c.ex.WithThreads(1)))
		m.Eval()
		must.OK(t, m.ResetCache(m.cfg.blockSize))

		var (
			f16  = c.quant == 0 && !c.f32 && m.workers.kern.HalfRows()
			want = c.quant == 0 && !f16 // float32 rows; go has no float16 rows
			f32  = m.kv.k != nil
		)

		if f32 != want || m.kv.quant != c.quant || (m.kv.kq != nil) != (c.quant != 0) {
			t.Fatalf("%s: float32 %v, blocks %v; want %v, %v", c.name, f32, m.kv.quant,
				want, c.quant)
		}
	}
}

// Q8Kind gives CacheQ8 for on, else CacheDefault: the cache of the tests of the Q8 cache.
//
// Revisions:
//   - 2027-01-01 21:03: initial creation (the kind field of KVCache)
func Q8Kind(on bool) CacheKind {
	kinds := map[bool]CacheKind{false: CacheDefault, true: CacheQ8}

	return kinds[on]
}

// AllocCaches gives the caches of TestForwardCachedAllocs: the kernel set, Q8, Q4 and Q1
// (Q1 is float16 or float32 for the heads of 32 values of QuantConfig).
//
// Revisions:
//   - 2027-01-01 21:03: initial creation
func AllocCaches() []CacheKind {
	return []CacheKind{CacheDefault, CacheQ8, CacheQ4, CacheQ1}
}

// Head64Config is QuantConfig with 2 heads of 64 values, for the Q1 cache (a scale for
// each 64 values).
//
// Revisions:
//   - 2027-01-01 21:03: initial creation
func Head64Config() Config {
	return NewConfig(16, 67).WithLayers(2, 2, 128).WithBias(true)
}

// QuantCacheModel is CacheModel with the config cfg and the cache kind cache.
//
// Revisions:
//   - 2027-01-01 21:03: initial creation
func QuantCacheModel(t *testing.T, cfg Config, kind algo.QKind, cache CacheKind) *GPT {
	t.Helper()

	m := must.Get(New(cfg)).Of(t)
	must.Close(t, m)
	m.InitWeights(7)

	if kind != 0 {
		must.OK(t, m.Quantize(kind))
	}

	m.SetThreads(2)
	m.Eval()
	m.kv.kind = cache

	return m
}

// TestForwardCachedQuant checks the Q4 and Q1 caches (heads of 64 values) for float32 and
// Q4 weights: the cache has the blocks of the kind, each kernel set gives the logits of the
// go set within QuantTol after each part of CacheSteps (the same quantized keys and
// values), and the logits are near those of Forward (no cache): within QuantCacheTol.
//
// Revisions:
//   - 2027-01-01 21:03: initial creation
func TestForwardCachedQuant(t *testing.T) {
	t.Parallel()

	for _, c := range []struct {
		cache CacheKind
		quant algo.QKind
	}{{CacheQ4, algo.QKindQ4}, {CacheQ1, algo.QKindQ1}} {
		for _, w := range []struct {
			name string
			kind algo.QKind
		}{{"f32", 0}, {"q4_0", algo.QKindQ4}} {
			var (
				kind = w.kind
				name = fmt.Sprintf("cache %v, weights %s", c.quant, w.name)
				ref  = QuantCacheModel(t, Head64Config(), kind, c.cache)
				want = CachedLogits(t, ref, algo.GoKernels())
			)

			if ref.kv.quant != c.quant {
				t.Fatalf("%s: the cache is %v", name, ref.kv.quant)
			}

			StepCheck{t, name, QuantCacheTol(c.quant)}.NoCache(ref, want)

			for _, kern := range algo.AllKernels() {
				var (
					m   = QuantCacheModel(t, Head64Config(), kind, c.cache)
					got = CachedLogits(t, m, kern)
				)

				StepCheck{t, name + ", " + kern.Name(), QuantTol}.Close(got, want)
			}
		}
	}
}

// CacheSeq gives block_size tokens of m for the tests of the cache: ids below the
// vocabulary of QuantConfig (67).
//
// Revisions:
//   - 2027-01-01 21:03: initial creation (from CheckForwardCached)
func CacheSeq(m *GPT) []int32 {
	var (
		seq = make([]int32, m.cfg.blockSize)
		tok = int32(0)
	)

	for i := range seq {
		seq[i] = tok
		tok = (tok + 13) % 61
	}

	return seq
}

// QuantCacheTol gives the tolerance of the logits with the Q4 and Q1 caches against Forward
// (no cache) in TestForwardCachedQuant.
//
// Revisions:
//   - 2027-01-01 21:03: initial creation
func QuantCacheTol(quant algo.QKind) float64 {
	if quant == algo.QKindQ1 {
		return Q1CacheTol
	}

	return Q4CacheTol
}

// CachedLogits gives the logits of ForwardCached with the kernel set kern after each part
// of CacheSteps of CacheSeq.
//
// Revisions:
//   - 2027-01-01 21:03: initial creation
func CachedLogits(t *testing.T, m *GPT, kern *algo.Kernels) [][]float32 {
	t.Helper()

	var (
		seq = CacheSeq(m)
		out = make([][]float32, 0, len(CacheSteps()))
		n   = 0
	)

	m.workers.kern = kern
	must.OK(t, m.ResetCache(len(seq)))

	for _, part := range CacheSteps() {
		must.OK(t, m.ForwardCached(seq[n:n+part]))
		n += part

		out = append(out, slices.Clone(m.Logits()[:m.cfg.vocabSize]))
	}

	return out
}

// StepCheck compares the logits of the steps of CacheSteps (one row for each step) in the
// test t: name is the case, tol the tolerance (relative to 1 + |want|).
//
// Revisions:
//   - 2027-01-01 21:21: initial creation (from CheckNoCache and CloseSteps)
type StepCheck struct {
	t    *testing.T
	name string
	tol  float64
}

// NoCache compares the logits got of CachedLogits with Forward (no cache) of m on the same
// tokens, within c.tol, and logs the largest difference.
//
// Revisions:
//   - 2027-01-01 21:03: initial creation (CheckNoCache)
//   - 2027-01-01 21:21: a method of StepCheck
func (c StepCheck) NoCache(m *GPT, got [][]float32) {
	t := c.t
	t.Helper()

	var (
		seq  = CacheSeq(m)
		n    = 0
		want = make([][]float32, len(got))
	)

	for s, part := range CacheSteps() {
		n += part
		must.Get(m.Forward(seq[:n], nil, 1, n)).Of(t)
		want[s] = slices.Clone(m.Logits()[:m.cfg.vocabSize])
	}

	var worst float64

	for s := range got {
		for i, w := range want[s] {
			worst = max(worst, math.Abs(float64(got[s][i]-w))/(1+math.Abs(float64(w))))
		}
	}

	t.Logf("%s: the largest difference from Forward %.2e", c.name, worst)

	StepCheck{t, c.name + ", no cache", c.tol}.Close(got, want)
}

// Close fails c.t if a logit of got and want differs by more than c.tol.
//
// Revisions:
//   - 2027-01-01 21:03: initial creation (CloseSteps)
//   - 2027-01-01 21:21: a method of StepCheck
func (c StepCheck) Close(got, want [][]float32) {
	c.t.Helper()

	for s := range want {
		for i, w := range want[s] {
			if math.Abs(float64(got[s][i]-w)) > c.tol*(1+math.Abs(float64(w))) {
				c.t.Fatalf("%s, step %d: logit %d %v, want %v",
					c.name, s, i, got[s][i], w)
			}
		}
	}
}
