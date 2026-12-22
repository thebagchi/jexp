package internal

// Text generation, as generate() in model.py, with a KV cache: the prompt runs one time,
// then each new token runs as one row (kvcache.go).

import (
	"math"
	"math/rand/v2"
	"slices"
)

// The defaults of GenerateOptions, as in sample.py.
const (
	DefNewTokens   = 500
	DefTopK        = 200
	DefTemperature = 0.8
)

// GenerateOptions are the settings of Generate.
type GenerateOptions struct {
	// rng selects the tokens; the same seed gives the same text.
	rng *rand.Rand
	// maxNewTokens is the number of tokens to add.
	maxNewTokens int
	// topK keeps only the topK most probable tokens; 0 keeps all tokens.
	topK int
	// temperature divides the logits: less than 1 is more predictable, more than 1 is
	// more random. It must be more than 0.
	temperature float64
}

// NewGenerateOptions gives the settings of Generate with the defaults of sample.py. rng
// selects the tokens.
func NewGenerateOptions(rng *rand.Rand) GenerateOptions {
	return GenerateOptions{
		rng:          rng,
		maxNewTokens: DefNewTokens,
		topK:         DefTopK,
		temperature:  DefTemperature,
	}
}

// WithMaxNewTokens gives o with the number of tokens to add. The default is 500.
func (o GenerateOptions) WithMaxNewTokens(n int) GenerateOptions {
	o.maxNewTokens = n

	return o
}

// WithTopK gives o set to select each token from the k tokens with the highest probability;
// 0 keeps all tokens. The default is 200.
func (o GenerateOptions) WithTopK(k int) GenerateOptions {
	o.topK = k

	return o
}

// WithTemperature gives o with the temperature: less than 1 gives more usual text, more than
// 1 gives more random text. It must be more than 0. The default is 0.8.
func (o GenerateOptions) WithTemperature(temperature float64) GenerateOptions {
	o.temperature = temperature

	return o
}

// Generate continues the prompt by maxNewTokens tokens and returns the prompt with
// the new tokens. The KV cache keeps the keys and the values of the earlier positions:
// the prompt runs one time, then each new token runs as one row. If the sequence is
// longer than block_size, the model sees only the last block_size tokens; the positions
// then move, so each new token runs the full window again. The activations are made for
// the prompt (not more than block_size), the cache for all tokens (not more than
// block_size).
func (m *GPT) Generate(prompt []int32, opt GenerateOptions) []int32 {
	var (
		block  = m.cfg.blockSize
		vocab  = m.cfg.vocabSize
		seq    = slices.Clone(prompt)
		scores = make([]float64, vocab)
		top    = make([]float64, max(0, min(opt.topK, vocab)))
	)

	if first := min(block, len(prompt)); m.maxT < first {
		AllocActs(m, max(1, m.maxB), first)
	}

	cached := len(prompt) < block // a full window never uses the cache
	if cached {
		m.ResetCache(len(prompt) + opt.maxNewTokens)
	}

	for range opt.maxNewTokens {
		if cached && len(seq) <= block {
			m.ForwardCached(seq[m.kv.n:])
		} else {
			m.Forward(seq[len(seq)-block:], nil, 1, block)
		}

		for i, v := range m.Logits()[:vocab] {
			scores[i] = float64(v) / opt.temperature
		}

		KeepTopK(scores, top, opt.topK)
		seq = append(seq, DrawToken(scores, opt.rng))
	}

	return seq
}

// KeepTopK sets all scores below the k-th largest score to -Inf; k <= 0 keeps all scores.
// buf (k floats or more) holds the k largest scores (KthLargest), thus it makes no
// garbage.
//
// Benchmark: BenchmarkSampleToken.
func KeepTopK(scores, buf []float64, k int) {
	if k <= 0 || k >= len(scores) {
		return
	}

	var (
		limit = KthLargest(scores, buf, k)
		low   = math.Inf(-1)
	)

	for i, v := range scores {
		if v < limit {
			scores[i] = low
		}
	}
}

// HeapArity is the number of children of a node of the heap of KthLargest: the children
// of node i are HeapArity*i+1 and HeapArity*i+2.
const (
	HeapArity = 2
)

// KthLargest gives the k-th largest value of x (1 <= k <= len(x)), as the value at
// len(x)-k of a sorted copy. heap (k floats or more) keeps the k largest values seen so
// far as a min-heap: a value larger than the smallest of them takes its place. Values in
// a random order seldom change the heap, so this is approximately one comparison for
// each value; a sort of the 50,257 scores of GPT-2 took 6 ms on the Jetson.
//
// Benchmark: BenchmarkSampleToken.
func KthLargest(x, heap []float64, k int) float64 {
	h := heap[:k]
	copy(h, x[:k])

	for i := k/HeapArity - 1; i >= 0; i-- {
		SiftDown(h, i)
	}

	for _, v := range x[k:] {
		if v > h[0] {
			h[0] = v
			SiftDown(h, 0)
		}
	}

	return h[0]
}

// SiftDown moves h[i] down the min-heap h until it is not larger than its children.
//
// Benchmark: BenchmarkSampleToken.
func SiftDown(h []float64, i int) {
	for {
		c := HeapArity*i + 1
		if c >= len(h) {
			return
		}

		if c+1 < len(h) && h[c+1] < h[c] {
			c++
		}

		if h[i] <= h[c] {
			return
		}

		h[i], h[c] = h[c], h[i]
		i = c
	}
}

// MaxScore gives the largest of the scores (not empty, no NaN). slices.Max also checks
// for NaN at each value, and it took half of the time of DrawToken.
//
// Benchmark: BenchmarkSampleToken.
func MaxScore(x []float64) float64 {
	m := [SumLanes]float64{x[0], x[0], x[0], x[0]}

	n4 := len(x) &^ (SumLanes - 1)
	for j := 0; j < n4; j += SumLanes {
		v := (*[SumLanes]float64)(x[j:])

		for l := range SumLanes {
			if v[l] > m[l] {
				m[l] = v[l]
			}
		}
	}

	for _, v := range x[n4:] {
		if v > m[0] {
			m[0] = v
		}
	}

	return max(m[0], m[1], m[2], m[3])
}

// DrawToken changes the scores into probabilities (softmax) and selects one token at
// random with these probabilities, as torch.multinomial. A score of -Inf (KeepTopK) gets
// the probability 0 without a call of math.Exp.
func DrawToken(scores []float64, rng *rand.Rand) int32 {
	var (
		top = MaxScore(scores)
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
