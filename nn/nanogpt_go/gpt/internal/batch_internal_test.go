package internal

import (
	"errors"
	"fmt"
	"math"
	"slices"
	"testing"

	"github.com/thebagchi/jexp/nn/nanogpt_go/internal/must"
	"github.com/thebagchi/jexp/nn/nanogpt_go/simd/algo"
)

// TestForwardBatch checks that the rows of ForwardBatch do not mix: 3 other prompts in one
// batch, then 1 and 2 new tokens in each row, give the logits of ForwardCached of each row
// alone, within QuantTol (Q8CacheTol with the Q8 cache), for float32 and Q4_0 weights and
// the caches of the kernel set, Q8, Q4 and Q1 (heads of 64 values). A row with a copy of
// the cache of row 0 (CopyKV) and the same token gives the logits of row 0.
//
// Revisions:
//   - 2027-01-01 16:04: initial creation
//   - 2027-01-01 21:03: the Q4 and Q1 caches
func TestForwardBatch(t *testing.T) {
	t.Parallel()

	for _, cache := range []CacheKind{CacheDefault, CacheQ8, CacheQ4, CacheQ1} {
		for _, kind := range []algo.QKind{0, algo.QKindQ4} {
			cfg := QuantConfig()
			if cache == CacheQ1 {
				cfg = Head64Config() // a Q1 scale for each 64 values
			}

			m := QuantCacheModel(t, cfg, kind, cache)

			CheckForwardBatch(t, m, fmt.Sprintf("cache %v, kind %v", cache, kind))
			CheckCopyKV(t, m, fmt.Sprintf("cache %v, kind %v, copy", cache, kind))
		}
	}
}

// BatchRows gives 3 rows of n token ids below the vocabulary of QuantConfig, other for each
// row (seed: other ids for the same n).
//
// Revisions:
//   - 2027-01-01 16:04: initial creation
func BatchRows(n, seed int) [][]int32 {
	rows := make([][]int32, 3)
	for b := range rows {
		rows[b] = make([]int32, n)
		for i := range rows[b] {
			rows[b][i] = int32((i*7+b*13+seed*5)%61 + 1)
		}
	}

	return rows
}

// CheckForwardBatch is TestForwardBatch for m.
//
// Revisions:
//   - 2027-01-01 16:04: initial creation
func CheckForwardBatch(t *testing.T, m *GPT, name string) {
	t.Helper()

	var (
		steps = [][][]int32{BatchRows(5, 0), BatchRows(1, 1), BatchRows(2, 2)}
		vocab = m.cfg.vocabSize
		got   = make([][]float32, len(steps))
	)

	must.OK(t, m.ResetCache(8))
	must.OK(t, ResetMore(m, 3, 8))

	for s, rows := range steps {
		must.OK(t, ForwardBatch(m, slices.Concat(rows...), 3))
		got[s] = slices.Clone(m.Logits()[:3*vocab])
	}

	for b := range 3 {
		must.OK(t, m.ResetCache(8))

		for s, rows := range steps {
			var (
				row = fmt.Sprintf("%s, step %d, row %d", name, s, b)
				w   = WindowCheck{t: t, m: m, name: row}
			)

			must.OK(t, m.ForwardCached(rows[b]))
			w.Logits(got[s][b*vocab:(b+1)*vocab], m.Logits()[:vocab])
		}
	}
}

// CheckCopyKV checks CopyKV: row 1 with a copy of the cache of row 0 and the same token has
// the logits of row 0.
//
// Revisions:
//   - 2027-01-01 16:04: initial creation
func CheckCopyKV(t *testing.T, m *GPT, name string) {
	t.Helper()

	vocab := m.cfg.vocabSize

	must.OK(t, m.ResetCache(8))
	must.OK(t, m.ForwardCached(BatchRows(6, 3)[0]))
	must.OK(t, ResetMore(m, 2, 8))
	CopyKV(m, CacheOf(m, 1), &m.kv)
	must.OK(t, ForwardBatch(m, []int32{9, 9}, 2))

	logits := m.Logits()
	WindowCheck{t: t, m: m, name: name}.Logits(logits[vocab:2*vocab], logits[:vocab])
}

// WindowCheck checks the logits and the tokens of the model m for the test t; name goes in
// front of each failure.
//
// Revisions:
//   - 2027-01-01 16:04: initial creation
type WindowCheck struct {
	t    *testing.T
	m    *GPT
	name string
}

// Tol gives the tolerance of the model: QuantTol, Q8CacheTol with the Q8 cache.
//
// Revisions:
//   - 2027-01-01 16:04: initial creation
func (w WindowCheck) Tol() float64 {
	if w.m.kv.kind == CacheQ8 {
		return Q8CacheTol
	}

	return QuantTol
}

// Logits fails the test if got and want differ by more than the tolerance (Tol).
//
// Revisions:
//   - 2027-01-01 16:04: initial creation (CloseLogits)
func (w WindowCheck) Logits(got, want []float32) {
	w.t.Helper()

	tol := w.Tol()

	for i, v := range want {
		if math.Abs(float64(got[i]-v)) > tol*(1+math.Abs(float64(v))) {
			w.t.Fatalf("%s: logit %d %v, want %v", w.name, i, got[i], v)
		}
	}
}

// TestGenerateBatch checks greedy batches (top k 1) of GenerateSamples: 5 samples in
// batches of 3 and 2, each token the largest logit of Forward (no cache) on its window
// (GreedyWindow), within the tolerance, for the windows of SamplesCases. The second batch
// must use the prompt cache when the cache keeps the prompt.
//
// Revisions:
//   - 2027-01-01 16:04: initial creation
func TestGenerateBatch(t *testing.T) {
	t.Parallel()

	for _, q8 := range []bool{false, true} {
		for _, kind := range []algo.QKind{0, algo.QKindQ4} {
			m := CacheModel(t, kind)
			m.kv.kind = Q8Kind(q8)

			for _, c := range SamplesCases() {
				CheckBatchCase(t, m, c)
			}
		}
	}
}

// CheckBatchCase is TestGenerateBatch for the case c on m.
//
// Revisions:
//   - 2027-01-01 16:04: initial creation
func CheckBatchCase(t *testing.T, m *GPT, c SamplesCase) {
	t.Helper()

	var (
		prompt = ContextPrompt(c.plen)
		opt    = ContextOptions().WithContext(c.context).WithShift(c.shift).
			WithMaxNewTokens(c.tokens).WithRepeatPenalty(c.penalty).WithTopK(1).
			WithBatch(3)
		name = fmt.Sprintf("q8 %v, %+v", m.kv.kind == CacheQ8, c)
		got  = must.Get(m.GenerateSamples(prompt, 5, opt, nil)).Of(t)
		job  = SampleJob{m: m, prompt: prompt, opt: opt, pc: new(PromptCache)}
	)

	if len(got) != 5 {
		t.Fatalf("%s: %d samples, want 5", name, len(got))
	}

	for i, seq := range got {
		WindowCheck{t: t, m: m, name: fmt.Sprintf("%s, sample %d", name, i)}.Top(seq, c, 1)
	}

	for range 2 {
		must.Get(job.Batch(3)).Of(t)
	}

	if want := min(c.uses, 1); job.pc.uses != want {
		t.Fatalf("%s: the prompt cache was used %d times, want %d", name, job.pc.uses,
			want)
	}
}

// Top fails the test if a new token of seq is not one of the k largest logits of Forward (no
// cache) on the window of the case c (the last context tokens; with the shift, the window of
// Generate), within the tolerance (Tol), after the repeat penalty of c.
//
// Revisions:
//   - 2027-01-01 16:04: initial creation (TopWindow)
func (w WindowCheck) Top(seq []int32, c SamplesCase, k int) {
	w.t.Helper()

	var (
		t, m  = w.t, w.m
		n     = c.context
		vocab = m.cfg.vocabSize
		tol   = w.Tol()
	)

	if n == 0 {
		n = m.cfg.blockSize
	}

	base := max(0, c.plen-n)

	for i := c.plen; i < len(seq); i++ {
		switch {
		case c.shift && i-base > n:
			base = i - ShiftKeep(n)
		case !c.shift:
			base = max(0, i-n)
		}

		must.Get(m.Forward(seq[base:i], nil, 1, i-base)).Of(t)

		var (
			logits = slices.Clone(m.Logits()[:vocab])
			r      = NewRepeats(vocab, c.penalty)
		)

		r.Add(seq[:i])
		r.Apply(logits)

		var (
			chosen = float64(logits[seq[i]])
			sorted = slices.Sorted(slices.Values(logits))
			low    = float64(sorted[len(sorted)-k])
		)

		if low-chosen > tol*(1+math.Abs(low)) {
			t.Fatalf("%s, token %d (window %d:%d): logit %v, top %d from %v", w.name,
				i, base, i, chosen, k, low)
		}
	}
}

// TestGenerateBatchDraw checks a batch that draws (temperature 0.8): the same options give
// the same samples, the samples differ, done gets each sample in order, and WithBatch(1)
// gives the samples of the default (one after the other). With top k 2, each token of each
// sample is one of the 2 largest logits of its own window (WindowCheck.Top).
//
// Revisions:
//   - 2027-01-01 16:04: initial creation
func TestGenerateBatchDraw(t *testing.T) {
	t.Parallel()

	var (
		m      = CacheModel(t, 0)
		prompt = ContextPrompt(3)
		opt    = func() GenerateOptions {
			return ContextOptions().WithMaxNewTokens(10)
		}
		ends [][]int32
		a    = must.Get(m.GenerateSamples(prompt, 3, opt().WithBatch(3),
			func(_ int, seq []int32) error {
				ends = append(ends, seq)

				return nil
			})).Of(t)
		b = must.Get(m.GenerateSamples(prompt, 3, opt().WithBatch(3), nil)).Of(t)
	)

	if !slices.EqualFunc(a, b, slices.Equal) || !slices.EqualFunc(a, ends, slices.Equal) {
		t.Fatalf("batch %v, again %v, done %v", a, b, ends)
	}

	if slices.Equal(a[0], a[1]) && slices.Equal(a[1], a[2]) {
		t.Fatalf("the samples of the batch are the same: %v", a)
	}

	var (
		c = SamplesCase{
			context: 0, shift: false, plen: 3, tokens: 10, penalty: 1, uses: 0,
		}
		top2 = opt().WithBatch(3).WithTopK(2)
		two  = must.Get(m.GenerateSamples(prompt, 3, top2, nil)).Of(t)
	)

	if slices.Equal(two[0], two[1]) && slices.Equal(two[1], two[2]) {
		t.Fatalf("top k 2: the samples of the batch are the same: %v", two)
	}

	for i, seq := range two {
		WindowCheck{t: t, m: m, name: fmt.Sprintf("top k 2, sample %d", i)}.Top(seq, c, 2)
	}

	var (
		one  = must.Get(m.GenerateSamples(prompt, 3, opt().WithBatch(1), nil)).Of(t)
		each = must.Get(m.GenerateSamples(prompt, 3, opt(), nil)).Of(t)
	)

	if !slices.EqualFunc(one, each, slices.Equal) {
		t.Fatalf("WithBatch(1) %v, the default %v", one, each)
	}
}

// TestGenerateBatchErrors checks the errors of a batch: ErrInput for a negative batch and
// for a batch with a token function, ErrStopped with the prompts for a closed stop channel,
// and ErrInput of ForwardBatch for rows without caches, tokens that are not a multiple of
// the rows, and caches with other positions.
//
// Revisions:
//   - 2027-01-01 16:04: initial creation
func TestGenerateBatchErrors(t *testing.T) {
	t.Parallel()

	var (
		m      = CacheModel(t, 0)
		prompt = ContextPrompt(3)
		opt    = ContextOptions().WithMaxNewTokens(4)
		stop   = make(chan struct{})
		token  = func(int32) error {
			return nil
		}
	)

	if _, err := m.GenerateSamples(prompt, 2, opt.WithBatch(-1), nil); !errors.Is(err,
		ErrInput) {
		t.Fatalf("batch -1: %v, want ErrInput", err)
	}

	if _, err := m.GenerateSamples(prompt, 2, opt.WithBatch(2).WithToken(token),
		nil); !errors.Is(err, ErrInput) {
		t.Fatalf("batch with a token function: %v, want ErrInput", err)
	}

	close(stop)

	got, err := m.GenerateSamples(prompt, 2, opt.WithBatch(2).WithStop(stop), nil)
	if !errors.Is(err, ErrStopped) || len(got) != 2 || !slices.Equal(got[1], prompt) {
		t.Fatalf("stop: %v, %v", got, err)
	}

	must.OK(t, m.ResetCache(8))
	m.more = nil

	for _, c := range []struct {
		name   string
		inputs []int32
		rows   int
	}{{"no caches", []int32{1, 2}, 2}, {"3 tokens, 2 rows", []int32{1, 2, 3}, 2}} {
		if err := ForwardBatch(m, c.inputs, c.rows); !errors.Is(err, ErrInput) {
			t.Fatalf("%s: %v, want ErrInput", c.name, err)
		}
	}

	must.OK(t, ResetMore(m, 2, 8))
	must.OK(t, m.ForwardCached([]int32{1}))

	if err := ForwardBatch(m, []int32{1, 2}, 2); !errors.Is(err, ErrInput) {
		t.Fatalf("caches with other positions: %v, want ErrInput", err)
	}
}
