package internal

import (
	"cmp"
	"errors"
	"fmt"
	"math"
	"math/rand/v2"
	"slices"
	"testing"

	"github.com/thebagchi/jexp/nn/nanogpt_go/internal/must"
	"github.com/thebagchi/jexp/nn/nanogpt_go/simd/algo"
)

// SortKeepTopK is KeepTopK with a sort of a copy of the scores (the code before
// KthLargest).
//
// Revisions:
//   - 2026-12-22 23:41: initial creation
func SortKeepTopK(scores []float64, k int) {
	if k <= 0 || k >= len(scores) {
		return
	}

	var (
		sorted = slices.Sorted(slices.Values(scores))
		limit  = sorted[len(sorted)-k]
	)

	for i, v := range scores {
		if v < limit {
			scores[i] = math.Inf(-1)
		}
	}
}

// RefDrawToken is the token selection before SampleToken: the softmax of all scores (-Inf
// after SortKeepTopK gets the probability 0) and one draw at random in the order of the
// tokens.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
//   - 2026-12-19 10:31: quantized matrices, Q1_0, SWAR decoders, var blocks
//   - 2026-12-22 23:41: faster selection of the next token
//   - 2026-12-23 18:51: select the next token on the float32 logits
func RefDrawToken(scores []float64, rng *rand.Rand) int32 {
	var (
		top = slices.Max(scores)
		low = math.Inf(-1)
		sum float64
	)

	for i, v := range scores {
		if v == low {
			scores[i] = 0

			continue
		}

		scores[i] = math.Exp(v - top)
		sum += scores[i]
	}

	var (
		target = rng.Float64() * sum
		last   = int32(0)
	)

	for i, p := range scores {
		if p == 0 {
			continue
		}

		last = int32(i)

		target -= p
		if target < 0 {
			return last
		}
	}

	return last
}

// TopKInputs gives logits of n values: random with many equal values, in increasing
// order, and in decreasing order (the most changes of the heap).
//
// Revisions:
//   - 2026-12-22 23:41: initial creation
//   - 2026-12-23 18:51: select the next token on the float32 logits
func TopKInputs(rng *rand.Rand, n int) [][]float32 {
	var (
		random = make([]float32, n)
		up     = make([]float32, n)
		down   = make([]float32, n)
	)

	for i := range random {
		random[i] = float32(rng.IntN(n/3+1)) - rng.Float32()*float32(i%2)
		up[i] = float32(i)
		down[i] = float32(n - i)
	}

	return [][]float32{random, up, down}
}

// TestKthLargest compares KthLargest and SelectKth with a sorted copy for each k from 1
// to n.
//
// Revisions:
//   - 2026-12-22 23:41: initial creation
//   - 2026-12-23 18:51: select the next token on the float32 logits
//   - 2026-12-26 03:00: SelectKth
func TestKthLargest(t *testing.T) {
	t.Parallel()

	rng := rand.New(rand.NewPCG(1, 2))

	for _, n := range []int{1, 2, 7, 100, 1000} {
		for j, x := range TopKInputs(rng, n) {
			var (
				heap   = make([]float32, n)
				sorted = slices.Sorted(slices.Values(x))
			)

			for k := 1; k <= n; k += max(1, n/37) {
				got, want := KthLargest(x, heap, k), sorted[n-k]
				if got != want {
					t.Fatalf("n %d, input %d, k %d: %v, want %v", n, j, k, got,
						want)
				}

				if got = SelectKth(slices.Clone(x), k); got != want {
					t.Fatalf("SelectKth n %d, input %d, k %d: %v, want %v",
						n, j, k, got, want)
				}
			}
		}
	}
}

// TestSampleToken compares SampleToken with the code before it (the scores, SortKeepTopK
// and RefDrawToken) for k 200 and k from 0 to n+1, and 3 temperatures: with the same
// random numbers both give the same tokens.
//
// Revisions:
//   - 2026-12-23 18:51: initial creation
//   - 2026-12-26 03:00: n 4007 and k 200 for the blocks of KeepTopK
func TestSampleToken(t *testing.T) {
	t.Parallel()

	rng := rand.New(rand.NewPCG(5, 6))

	for _, n := range []int{1, 2, 7, 100, 1000, 4007} {
		for j, logits := range TopKInputs(rng, n) {
			logits[rng.IntN(n)] = float32(math.Inf(-1))

			ks := []int{min(200, n+1)} // the k of GPT-2

			for k := 0; k <= n+1; k += max(1, n/37) {
				ks = append(ks, k)
			}

			for _, k := range ks {
				for _, temp := range []float64{0.8, 1, 1.7} {
					CheckSampleToken(t, logits, k, temp)
				}
			}

			if t.Failed() {
				t.Fatalf("n %d, input %d", n, j)
			}
		}
	}
}

// CheckSampleToken checks 5 tokens of SampleToken of each kernel set against the code
// before it, for top k and the temperature temp (WithExactDraw for top k 0).
//
// Revisions:
//   - 2026-12-23 18:51: initial creation
//   - 2026-12-24 12:30: top k 0 with RowMax and the ExpScores kernel (DrawAll)
func CheckSampleToken(t *testing.T, logits []float32, k int, temp float64) {
	t.Helper()

	scores := make([]float64, len(logits))

	for _, kern := range algo.AllKernels() {
		var (
			opt = NewGenerateOptions(rand.New(rand.NewPCG(7, 8))).WithTopK(k).
				WithTemperature(temp).WithExactDraw(true)
			ref     = rand.New(rand.NewPCG(7, 8))
			sampler = NewSampler(k, len(logits), kern)
		)

		for range 5 {
			for i, v := range logits {
				scores[i] = float64(v) / temp
			}

			SortKeepTopK(scores, k)

			got, want := sampler.SampleToken(logits, opt), RefDrawToken(scores, ref)
			if got != want {
				t.Errorf("%s k %d, temperature %g: token %d, want %d",
					kern.Name(), k, temp, got, want)
			}
		}
	}
}

// TestDrawAll compares DrawAll (float32) of each kernel set with DrawAllExact (float64):
// the probabilities within DrawTol of the float64 ones, no token with a logit of -Inf,
// and the same token for almost all draws with the same random numbers.
//
// Revisions:
//   - 2026-12-24 12:30: initial creation
func TestDrawAll(t *testing.T) {
	t.Parallel()

	rng := rand.New(rand.NewPCG(21, 22))

	for _, kern := range algo.AllKernels() {
		for _, n := range []int{1, 7, 1000, 50257} {
			logits := make([]float32, n)
			for i := range logits {
				logits[i] = float32(rng.NormFloat64() * 3)
			}

			if n > 1 {
				logits[rng.IntN(n)] = float32(math.Inf(-1))
			}

			for _, temp := range []float64{0.8, 1.7} {
				CheckDrawAll(t, NewSampler(0, n, kern), logits, temp)
			}
		}
	}
}

// DrawTol is the largest relative difference of a probability of DrawAll from
// DrawAllExact in TestDrawAll; DrawSame is the smallest part of the draws with the same
// token.
//
// Revisions:
//   - 2026-12-24 12:30: initial creation
const (
	DrawTol  = 1e-5
	DrawSame = 0.99
)

// CheckDrawAll checks DrawAll of s against DrawAllExact for logits and temp (TestDrawAll):
// the probabilities, then 200 draws with the same random numbers.
//
// Revisions:
//   - 2026-12-24 12:30: initial creation
func CheckDrawAll(t *testing.T, s Sampler, logits []float32, temp float64) {
	t.Helper()

	var (
		name  = s.kern.Name()
		opt   = NewGenerateOptions(rand.New(rand.NewPCG(9, 10))).WithTemperature(temp)
		exact = NewGenerateOptions(rand.New(rand.NewPCG(9, 10))).WithTemperature(temp)
		same  = 0
	)

	for range 200 {
		got, want := s.DrawAll(logits, opt), s.DrawAllExact(logits, exact)
		if math.IsInf(float64(logits[got]), -1) {
			t.Fatalf("%s n %d: token %d has the logit -Inf", name, len(logits), got)
		}

		if got == want {
			same++
		}
	}

	var (
		q4     = s.probs4[:len(logits)]
		q8     = s.probs[:len(logits)]
		s4, s8 float64
	)

	for j := range logits {
		s4 += float64(q4[j])
		s8 += q8[j]
	}

	for j := range logits {
		p4, p8 := float64(q4[j])/s4, q8[j]/s8
		if math.Abs(p4-p8) > DrawTol*p8 {
			t.Fatalf("%s n %d temp %g: p[%d] %v, float64 %v", name, len(logits), temp,
				j, p4, p8)
		}
	}

	if float64(same) < DrawSame*200 {
		t.Errorf("%s n %d temp %g: %d of 200 tokens the same", name, len(logits), temp,
			same)
	}
}

// TestGenerateContext checks that Generate with WithContext(n) gives the tokens of the
// model with block_size n (CropBlockSize): for float32 and Q4_0, prompts shorter and
// longer than n, and more new tokens than n (the window moves).
//
// Revisions:
//   - 2026-12-28 03:00: initial creation
func TestGenerateContext(t *testing.T) {
	t.Parallel()

	for _, kind := range []algo.QKind{0, algo.QKindQ4} {
		m := CacheModel(t, kind)

		for _, n := range []int{4, 8} {
			CheckContext(t, m, n)
		}
	}
}

// CheckContext is TestGenerateContext for the context n of m.
//
// Revisions:
//   - 2026-12-28 03:00: initial creation
//   - 2026-12-28 05:00: the prompt from ContextPrompt
func CheckContext(t *testing.T, m *GPT, n int) {
	t.Helper()

	c := must.Get(m.CropBlockSize(n)).Of(t)
	must.Close(t, c)
	c.Eval()

	for _, plen := range []int{1, 3, 10} {
		var (
			prompt = ContextPrompt(plen)
			got    = must.Get(m.Generate(prompt, ContextOptions().WithContext(n))).
				Of(t)
			want = must.Get(c.Generate(prompt, ContextOptions())).Of(t)
		)

		if !slices.Equal(got, want) {
			t.Fatalf("context %d prompt %d: %v, want %v", n, plen, got, want)
		}
	}
}

// ContextOptions gives the options of TestGenerateContext: 20 new tokens, with a new
// random source of the same seed for each call.
//
// Revisions:
//   - 2026-12-28 03:00: initial creation
func ContextOptions() GenerateOptions {
	return NewGenerateOptions(rand.New(rand.NewPCG(3, 4))).WithMaxNewTokens(20)
}

// ContextPrompt gives a prompt of n token ids below the vocabulary of QuantConfig.
//
// Revisions:
//   - 2026-12-28 05:00: initial creation
func ContextPrompt(n int) []int32 {
	prompt := make([]int32, n)
	for i := range prompt {
		prompt[i] = int32(i*7%61 + 1)
	}

	return prompt
}

// TestGenerateShift checks Generate with WithShift. Each new token is the greedy choice (top
// k 1) of the model on the window that the shift keeps: its logit is the largest logit of
// Forward (no cache) on that window, within QuantTol. When the window is never full, the
// shift does not change the tokens. For float32 and Q4_0, contexts 4 and 8, prompts shorter
// and longer than the context, and more new tokens than the context (some shifts), with
// the float cache (QuantTol) and the Q8 cache (Q8CacheTol).
//
// Revisions:
//   - 2026-12-28 05:00: initial creation
//   - 2026-12-28 07:00: the Q8 cache
func TestGenerateShift(t *testing.T) {
	t.Parallel()

	for _, q8 := range []bool{false, true} {
		for _, kind := range []algo.QKind{0, algo.QKindQ4} {
			m := CacheModel(t, kind)
			m.kv.kind = Q8Kind(q8)

			for _, n := range []int{4, 8} {
				for _, plen := range []int{1, 3, 10} {
					CheckShift(t, m, n, ContextPrompt(plen))
					CheckNoShift(t, m, n, ContextPrompt(plen))
				}
			}

			if q8 && m.kv.kq == nil {
				t.Fatalf("%v: the cache is not Q8", kind)
			}
		}
	}
}

// CheckShift is the greedy check of TestGenerateShift for the context n of m. The window
// starts at base = max(0, len(prompt)-n); when the next token does not fit, base moves to
// keep the last ShiftKeep(n) tokens, as in Generate. At the end the cache has the last
// window, and the last logits of Generate are those of Forward on it, within QuantTol
// (Q8CacheTol with the Q8 cache).
//
// Revisions:
//   - 2026-12-28 05:00: initial creation
//   - 2026-12-28 07:00: the tolerance of the Q8 cache
func CheckShift(t *testing.T, m *GPT, n int, prompt []int32) {
	t.Helper()

	tol := QuantTol
	if m.kv.kind == CacheQ8 {
		tol = Q8CacheTol
	}

	var (
		opt   = ContextOptions().WithContext(n).WithShift(true).WithTopK(1)
		got   = must.Get(m.Generate(prompt, opt)).Of(t)
		vocab = m.cfg.vocabSize
		last  = slices.Clone(m.Logits()[:vocab])
		cache = CacheLen(m)
		base  = max(0, len(prompt)-n)
		name  = fmt.Sprintf("context %d prompt %d", n, len(prompt))
	)

	for i := len(prompt); i < len(got); i++ {
		if i-base > n {
			base = i - ShiftKeep(n)
		}

		must.Get(m.Forward(got[base:i], nil, 1, i-base)).Of(t)

		var (
			logits = m.Logits()[:vocab]
			best   = float64(slices.Max(logits))
			chosen = float64(logits[got[i]])
		)

		if best-chosen > tol*(1+math.Abs(best)) {
			t.Fatalf("%s, token %d (window %d:%d): logit %v, max %v", name, i, base,
				i, chosen, best)
		}
	}

	if want := len(got) - 1 - base; cache != want {
		t.Fatalf("%s: %d positions in the cache, want %d", name, cache, want)
	}

	for i, want := range m.Logits()[:vocab] {
		if math.Abs(float64(last[i]-want)) > tol*(1+math.Abs(float64(want))) {
			t.Fatalf("%s: last logit %d %v, no cache %v", name, i, last[i], want)
		}
	}
}

// CheckNoShift checks that WithShift does not change the tokens when the window of the
// context n is never full: a prompt shorter than n and n-len(prompt) new tokens.
//
// Revisions:
//   - 2026-12-28 05:00: initial creation
func CheckNoShift(t *testing.T, m *GPT, n int, prompt []int32) {
	t.Helper()

	if len(prompt) >= n {
		return
	}

	var (
		fill = n - len(prompt)
		opt  = func() GenerateOptions {
			return ContextOptions().WithContext(n).WithMaxNewTokens(fill)
		}
		plain = must.Get(m.Generate(prompt, opt())).Of(t)
		shift = must.Get(m.Generate(prompt, opt().WithShift(true))).Of(t)
	)

	if !slices.Equal(shift, plain) {
		t.Fatalf("context %d prompt %d: %v with the shift, want %v", n, len(prompt), shift,
			plain)
	}
}

// TestGenerateStop checks that Generate with a closed stop channel gives the prompt and
// ErrStopped, and that a nil channel does not stop it.
//
// Revisions:
//   - 2026-12-28 12:00: initial creation
func TestGenerateStop(t *testing.T) {
	t.Parallel()

	var (
		m      = must.Get(New(QuantConfig())).Of(t)
		prompt = []int32{1, 2, 3}
		done   = make(chan struct{})
		opt    = NewGenerateOptions(rand.New(rand.NewPCG(1, 2))).WithMaxNewTokens(4)
	)

	must.Close(t, m)
	m.InitWeights(7)
	close(done)

	ids, err := m.Generate(prompt, opt.WithStop(done))
	if !errors.Is(err, ErrStopped) || !slices.Equal(ids, prompt) {
		t.Errorf("ids %v, error %v; want the prompt and ErrStopped", ids, err)
	}

	if ids := must.Get(m.Generate(prompt, opt.WithStop(nil))).Of(t); len(ids) != 7 {
		t.Errorf("%d ids without a stop, want 7", len(ids))
	}
}

// RefTopP gives the tokens that TopPLogitsWarper of transformers keeps for the probabilities
// p (not normalized) and top p: in ascending order, a token is removed when the running sum
// of the normalized probabilities is at most 1 - topP; the largest one is always kept.
//
// No benchmark: a test reference.
//
// Revisions:
//   - 2027-01-01 08:17: initial creation
func RefTopP(p []float64, topP float64) []bool {
	var (
		order = make([]int, len(p))
		keep  = make([]bool, len(p))
		total float64
		cum   float64
	)

	for i, v := range p {
		order[i] = i
		total += v
	}

	slices.SortStableFunc(order, func(a, b int) int {
		return cmp.Compare(p[a], p[b])
	})

	for j, i := range order {
		cum += p[i] / total
		keep[i] = p[i] > 0 && (cum > 1-topP || j == len(order)-1)
	}

	return keep
}

// TestNucleusLimit compares KeepNucleus in float64 and float32 with RefTopP for random
// probabilities (no two the same) of 1 to 50,257 tokens and 6 values of top p: the same
// kept tokens, and the sum of the kept probabilities.
//
// Revisions:
//   - 2027-01-01 08:17: initial creation
func TestNucleusLimit(t *testing.T) {
	t.Parallel()

	rng := rand.New(rand.NewPCG(31, 32))

	for _, n := range []int{1, 2, 16, 17, 100, 5000, 50257} {
		p := make([]float64, n)
		for i := range p {
			p[i] = math.Exp(rng.NormFloat64() * 3)
		}

		for _, topP := range []float64{1e-9, 0.1, 0.5, 0.9, 0.999, 1} {
			CheckNucleus(t, p, topP)
		}
	}
}

// CheckNucleus checks KeepNucleus of p (float64, and float32 if the float32 values stay
// different) for top p against RefTopP (TestNucleusLimit).
//
// Revisions:
//   - 2027-01-01 08:17: initial creation
func CheckNucleus(t *testing.T, p []float64, topP float64) {
	t.Helper()

	var (
		want = RefTopP(p, topP)
		got  = slices.Clone(p)
		buf  []float64
		sum  = KeepNucleus(got, &buf, SumOf(p), topP)
		kept float64
	)

	for i, v := range got {
		if (v > 0) != want[i] {
			t.Fatalf("n %d, top p %g: token %d kept %v", len(p), topP, i, v > 0)
		}

		kept += v
	}

	if sum != kept {
		t.Errorf("n %d, top p %g: sum %g, want %g", len(p), topP, sum, kept)
	}

	var (
		got4 = make([]float32, len(p))
		ref4 = make([]float64, len(p))
		buf4 []float32
	)

	for i, v := range p {
		got4[i] = float32(v)
		ref4[i] = float64(got4[i])
	}

	want = RefTopP(ref4, topP)
	KeepNucleus(got4, &buf4, SumOf(got4), topP)

	for i, v := range got4 {
		if (v > 0) != want[i] {
			t.Fatalf("float32 n %d, top p %g: token %d kept %v", len(p), topP, i,
				v > 0)
		}
	}
}

// TestSampleTopP draws 300 tokens with top p 0.5 for top k 200, top k 0 (DrawAll) and top k
// 0 with WithExactDraw (DrawAllExact): each token must be one that RefTopP keeps after top k,
// and top p 1 must give the tokens of the draw without top p.
//
// Revisions:
//   - 2027-01-01 08:17: initial creation
func TestSampleTopP(t *testing.T) {
	t.Parallel()

	var (
		rng    = rand.New(rand.NewPCG(33, 34))
		n      = 4007
		logits = make([]float32, n)
	)

	for i := range logits {
		logits[i] = float32(rng.NormFloat64() * 2)
	}

	for _, c := range []struct {
		k     int
		exact bool
	}{{200, false}, {0, false}, {0, true}} {
		var (
			opt = NewGenerateOptions(rand.New(rand.NewPCG(1, 2))).WithTopK(c.k).
				WithExactDraw(c.exact)
			keep = RefTopP(TopKProbs(logits, c.k, DefTemperature), 0.5)
			s    = NewSampler(c.k, n, algo.AllKernels()[0])
			off  = NewSampler(c.k, n, algo.AllKernels()[0])
			one  = opt.WithTopP(1)
			half = opt.WithTopP(0.5)
		)

		for range 300 {
			if id := s.SampleToken(logits, half); !keep[id] {
				t.Fatalf("k %d, exact %v: token %d is not in the nucleus",
					c.k, c.exact, id)
			}
		}

		ref := rand.New(rand.NewPCG(5, 6))
		one.rng, opt.rng = rand.New(rand.NewPCG(5, 6)), ref

		for range 50 {
			a, b := off.SampleToken(logits, one), s.SampleToken(logits, opt)
			if a != b {
				t.Fatalf("k %d, exact %v: top p 1 gives %d, no top p %d",
					c.k, c.exact, a, b)
			}
		}
	}
}

// TopKProbs gives the probabilities (not normalized) of the tokens that top k keeps for the
// logits and the temperature: e^(logit/temp - max), 0 for the other tokens (TestSampleTopP).
//
// No benchmark: a test reference.
//
// Revisions:
//   - 2027-01-01 08:17: initial creation
func TopKProbs(logits []float32, k int, temp float64) []float64 {
	var (
		p      = make([]float64, len(logits))
		sorted = slices.Clone(logits)
		limit  = float32(math.Inf(-1))
		top    = float64(slices.Max(logits)) / temp
	)

	if k > 0 && k < len(logits) {
		slices.Sort(sorted)
		limit = sorted[len(sorted)-k]
	}

	for i, v := range logits {
		if v >= limit {
			p[i] = math.Exp(float64(v)/temp - top)
		}
	}

	return p
}

// TestRepeats checks Apply against the rule of transformers in float32: each token of the
// prompt changes one time (the ids repeat), the other logits do not change, and a penalty of
// 1 changes nothing.
//
// Revisions:
//   - 2027-01-01 08:54: initial creation
func TestRepeats(t *testing.T) {
	t.Parallel()

	var (
		logits = []float32{-2, -0.5, 0, 0.5, 3, 7, -1}
		ids    = []int32{3, 1, 3, 0, 2, 1, 5}
		seen   = map[int32]bool{0: true, 1: true, 2: true, 3: true, 5: true}
	)

	for _, p := range []float64{1.3, 0.7, 1} {
		var (
			got = slices.Clone(logits)
			r   = NewRepeats(len(logits), p)
		)

		r.Add(ids[:4])
		r.Add(ids[4:])
		r.Apply(got)

		for i, v := range logits {
			want := v
			if seen[int32(i)] && v < 0 {
				want = v * float32(p)
			} else if seen[int32(i)] {
				want = v / float32(p)
			}

			if got[i] != want {
				t.Fatalf("penalty %g, token %d: %v, want %v", p, i, got[i], want)
			}
		}
	}
}

// TestGeneratePenalty checks Generate with WithRepeatPenalty: each new token is the greedy
// choice (top k 1) on the logits of Forward (no cache) with the penalty of transformers for
// the tokens so far, within QuantTol. The greedy text without the penalty repeats one token:
// the penalty 2 must change it (1.2 is too small for this model, and 0.5 gives more repeats).
//
// Revisions:
//   - 2027-01-01 08:54: initial creation
func TestGeneratePenalty(t *testing.T) {
	t.Parallel()

	var (
		m      = CacheModel(t, 0)
		prompt = ContextPrompt(3)
		opt    = ContextOptions().WithTopK(1).WithMaxNewTokens(12)
		plain  = must.Get(m.Generate(prompt, opt)).Of(t)
	)

	for _, p := range []float64{2, 1.2, 0.5} {
		got := must.Get(m.Generate(prompt, opt.WithRepeatPenalty(p))).Of(t)
		if p == 2 && slices.Equal(got, plain) {
			t.Fatalf("penalty %g: the same tokens as without the penalty: %v", p, got)
		}

		for i := len(prompt); i < len(got); i++ {
			must.Get(m.Forward(got[:i], nil, 1, i)).Of(t)

			var (
				logits = slices.Clone(m.Logits()[:m.cfg.vocabSize])
				r      = NewRepeats(len(logits), p)
			)

			r.Add(got[:i])
			r.Apply(logits)

			best, chosen := float64(slices.Max(logits)), float64(logits[got[i]])
			if best-chosen > QuantTol*(1+math.Abs(best)) {
				t.Fatalf("penalty %g, token %d: logit %v, max %v", p, i, chosen,
					best)
			}
		}
	}
}

// errEnd is the error of the token function of TestGenerateToken.
//
// Revisions:
//   - 2027-01-01 09:13: initial creation
var (
	errEnd = errors.New("enough tokens")
)

// TestGenerateToken checks WithToken: the function gets each new token in order, an error of
// the function stops Generate after that token (the error wraps ErrToken and the error), and
// a panic gives ErrToken after the first token.
//
// Revisions:
//   - 2027-01-01 09:13: initial creation
func TestGenerateToken(t *testing.T) {
	t.Parallel()

	var (
		m      = CacheModel(t, 0)
		prompt = ContextPrompt(3)
		all    = must.Get(m.Generate(prompt, ContextOptions())).Of(t)
		got    []int32
	)

	seq := must.Get(m.Generate(prompt, ContextOptions().WithToken(func(id int32) error {
		got = append(got, id)

		return nil
	}))).Of(t)

	if !slices.Equal(seq, all) || !slices.Equal(got, all[len(prompt):]) {
		t.Fatalf("tokens %v, sequence %v, want %v", got, seq, all)
	}

	calls := 0

	seq, err := m.Generate(prompt, ContextOptions().WithToken(func(int32) error {
		if calls++; calls == 3 {
			return errEnd
		}

		return nil
	}))
	if !errors.Is(err, ErrToken) || !errors.Is(err, errEnd) || len(seq) != len(prompt)+3 {
		t.Fatalf("error: %d tokens, %v", len(seq), err)
	}

	seq, err = m.Generate(prompt, ContextOptions().WithToken(func(int32) error {
		panic("the function fails")
	}))
	if !errors.Is(err, ErrToken) || len(seq) != len(prompt)+1 {
		t.Fatalf("panic: %d tokens, %v", len(seq), err)
	}
}

// TestGenerateSamples checks that GenerateSamples gives the tokens of the same number of
// Generate calls with the same options, for float32 and Q4_0, the float cache and the Q8
// cache, and windows that do not move, move (no shift), shift, or are full with the prompt.
// The prompt cache must be used for each sample after the first (uses) only when the cache
// keeps the prompt: not after a shift, and not without the cache.
//
// Revisions:
//   - 2027-01-01 09:36: initial creation
func TestGenerateSamples(t *testing.T) {
	t.Parallel()

	for _, q8 := range []bool{false, true} {
		for _, kind := range []algo.QKind{0, algo.QKindQ4} {
			m := CacheModel(t, kind)
			m.kv.kind = Q8Kind(q8)

			for _, c := range SamplesCases() {
				CheckSamples(t, m, c)
			}
		}
	}
}

// SamplesCase is one case of TestGenerateSamples: the context, the shift, the prompt length,
// the new tokens, the repeat penalty, and the uses of the prompt cache for 3 samples.
//
// Revisions:
//   - 2027-01-01 09:36: initial creation
type SamplesCase struct {
	context int
	shift   bool
	plen    int
	tokens  int
	penalty float64
	uses    int
}

// SamplesCases gives the cases of TestGenerateSamples (block_size 16).
//
// Revisions:
//   - 2027-01-01 09:36: initial creation
func SamplesCases() []SamplesCase {
	return []SamplesCase{
		{context: 0, shift: false, plen: 3, tokens: 8, penalty: 1, uses: 2},
		{context: 0, shift: false, plen: 5, tokens: 6, penalty: 1.5, uses: 2},
		{context: 8, shift: false, plen: 3, tokens: 10, penalty: 1, uses: 2},
		{context: 8, shift: true, plen: 3, tokens: 10, penalty: 1, uses: 0},
		{context: 8, shift: true, plen: 3, tokens: 4, penalty: 1, uses: 2},
		{context: 4, shift: false, plen: 10, tokens: 3, penalty: 1, uses: 0},
		{context: 4, shift: true, plen: 10, tokens: 3, penalty: 1, uses: 0},
	}
}

// CheckSamples is TestGenerateSamples for the case c on m.
//
// Revisions:
//   - 2027-01-01 09:36: initial creation
func CheckSamples(t *testing.T, m *GPT, c SamplesCase) {
	t.Helper()

	var (
		prompt = ContextPrompt(c.plen)
		opts   = func() GenerateOptions {
			return ContextOptions().WithContext(c.context).WithShift(c.shift).
				WithMaxNewTokens(c.tokens).WithRepeatPenalty(c.penalty)
		}
		name = fmt.Sprintf("q8 %v, %+v", m.kv.kind == CacheQ8, c)
		seq  = opts()
		want = make([][]int32, 3)
		ends []int
	)

	for i := range want {
		want[i] = must.Get(m.Generate(prompt, seq)).Of(t)
	}

	got := must.Get(m.GenerateSamples(prompt, 3, opts(), func(i int, s []int32) error {
		if !slices.Equal(s, want[i]) {
			t.Errorf("%s: done of sample %d: %v, want %v", name, i, s, want[i])
		}

		ends = append(ends, i)

		return nil
	})).Of(t)

	if !slices.EqualFunc(got, want, slices.Equal) || !slices.Equal(ends, []int{0, 1, 2}) {
		t.Fatalf("%s: %v (done %v), want %v", name, got, ends, want)
	}

	var (
		pc  PromptCache
		opt = opts()
	)

	for i := range 3 {
		s := must.Get(GenerateFrom(m, prompt, opt, &pc)).Of(t)
		if !slices.Equal(s, want[i]) {
			t.Fatalf("%s: GenerateFrom sample %d: %v, want %v", name, i, s, want[i])
		}
	}

	if pc.uses != c.uses {
		t.Fatalf("%s: the prompt cache was used %d times, want %d", name, pc.uses, c.uses)
	}
}

// TestGenerateSamplesErrors checks the errors of GenerateSamples: ErrInput for -1 samples,
// no samples for 0, and ErrToken (with the samples so far) when done gives an error or
// panics.
//
// Revisions:
//   - 2027-01-01 09:36: initial creation
func TestGenerateSamplesErrors(t *testing.T) {
	t.Parallel()

	var (
		m      = CacheModel(t, 0)
		prompt = ContextPrompt(3)
		opt    = ContextOptions().WithMaxNewTokens(4)
	)

	if _, err := m.GenerateSamples(prompt, -1, opt, nil); !errors.Is(err, ErrInput) {
		t.Fatalf("-1 samples: %v, want ErrInput", err)
	}

	if got := must.Get(m.GenerateSamples(prompt, 0, opt, nil)).Of(t); len(got) != 0 {
		t.Fatalf("0 samples: %v", got)
	}

	got, err := m.GenerateSamples(prompt, 3, opt, func(i int, _ []int32) error {
		if i == 1 {
			return errEnd
		}

		return nil
	})
	if !errors.Is(err, ErrToken) || !errors.Is(err, errEnd) || len(got) != 2 {
		t.Fatalf("error of done: %d samples, %v", len(got), err)
	}

	got, err = m.GenerateSamples(prompt, 3, opt, func(int, []int32) error {
		panic("done fails")
	})
	if !errors.Is(err, ErrToken) || len(got) != 1 {
		t.Fatalf("panic of done: %d samples, %v", len(got), err)
	}
}
