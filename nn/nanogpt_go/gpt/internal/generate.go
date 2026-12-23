package internal

// Text generation, as generate() in model.py, with a KV cache: the prompt runs one time,
// then each new token runs as one row (kvcache.go).

import (
	"math"
	"math/rand/v2"
	"slices"
)

// The defaults of GenerateOptions, as in sample.py.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
const (
	DefNewTokens   = 500
	DefTopK        = 200
	DefTemperature = 0.8
)

// GenerateOptions are the settings of Generate.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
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
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func NewGenerateOptions(rng *rand.Rand) GenerateOptions {
	return GenerateOptions{
		rng:          rng,
		maxNewTokens: DefNewTokens,
		topK:         DefTopK,
		temperature:  DefTemperature,
	}
}

// WithMaxNewTokens gives o with the number of tokens to add. The default is 500.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func (o GenerateOptions) WithMaxNewTokens(n int) GenerateOptions {
	o.maxNewTokens = n

	return o
}

// WithTopK gives o set to select each token from the k tokens with the highest probability;
// 0 keeps all tokens. The default is 200.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func (o GenerateOptions) WithTopK(k int) GenerateOptions {
	o.topK = k

	return o
}

// WithTemperature gives o with the temperature: less than 1 gives more usual text, more than
// 1 gives more random text. It must be more than 0. The default is 0.8.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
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
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
//   - 2026-12-19 10:31: quantized matrices, Q1_0, SWAR decoders, var blocks
//   - 2026-12-22 21:03: less RAM for sample, and the RAM in the --int8 table
//   - 2026-12-22 22:23: KV cache for Generate
//   - 2026-12-22 23:41: faster selection of the next token
//   - 2026-12-23 18:51: select the next token on the float32 logits
func (m *GPT) Generate(prompt []int32, opt GenerateOptions) []int32 {
	var (
		block   = m.cfg.blockSize
		vocab   = m.cfg.vocabSize
		seq     = slices.Clone(prompt)
		sampler = NewSampler(opt.topK, vocab)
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

		seq = append(seq, sampler.SampleToken(m.Logits()[:vocab], opt))
	}

	return seq
}

// Sampler holds the buffers of SampleToken: the heap of KthLargest, the kept tokens and
// their probabilities. With them a new token makes no garbage.
//
// Revisions:
//   - 2026-12-23 18:51: initial creation
type Sampler struct {
	heap  []float32
	kept  []int32
	probs []float64
}

// NewSampler makes a Sampler for the k largest logits of a vocabulary of n tokens (all
// tokens if k <= 0 or k >= n).
//
// Revisions:
//   - 2026-12-23 18:51: initial creation
func NewSampler(k, n int) Sampler {
	var (
		heap []float32
		kept = n
	)

	if k > 0 && k < n {
		heap, kept = make([]float32, k), k
	}

	return Sampler{
		heap:  heap,
		kept:  make([]int32, 0, kept),
		probs: make([]float64, 0, kept),
	}
}

// SampleToken selects the next token from the logits, as generate() in model.py: the
// scores are the logits divided by the temperature, the scores below the k-th largest are
// removed (top k), and one token is drawn at random with the softmax of the kept scores
// as probabilities (torch.multinomial). The temperature is larger than 0, thus the order
// of the logits is the order of the scores: KthLargest uses the logits, and only the kept
// tokens get a division and an exponential. A division of all 50,257 logits of GPT-2 and
// the passes of the softmax over all of them took about 0.4 ms for each token on the
// Jetson, while the 5 other goroutines waited.
//
// Benchmark: BenchmarkSampleToken.
//
// Revisions:
//   - 2026-12-23 18:51: initial creation
func (s *Sampler) SampleToken(logits []float32, opt GenerateOptions) int32 {
	limit := float32(math.Inf(-1))
	if k := opt.topK; k > 0 && k < len(logits) {
		limit = KthLargest(logits, s.heap, k)
	}

	s.kept = s.kept[:0]

	for i, v := range logits {
		if v >= limit {
			s.kept = append(s.kept, int32(i))
		}
	}

	return s.Draw(logits, opt)
}

// Draw selects one of the kept tokens at random with the softmax of their scores as
// probabilities. A score of -Inf gets the probability 0 without a call of math.Exp.
//
// Benchmark: BenchmarkSampleToken.
//
// Revisions:
//   - 2026-12-23 18:51: initial creation
func (s *Sampler) Draw(logits []float32, opt GenerateOptions) int32 {
	var (
		top = math.Inf(-1)
		low = math.Inf(-1)
		sum float64
	)

	for _, i := range s.kept {
		top = max(top, float64(logits[i])/opt.temperature)
	}

	s.probs = s.probs[:0]

	for _, i := range s.kept {
		var p float64
		if v := float64(logits[i]) / opt.temperature; v != low {
			p = math.Exp(v - top)
		}

		s.probs = append(s.probs, p)
		sum += p
	}

	var (
		target = opt.rng.Float64() * sum
		last   = int32(0)
	)

	for j, p := range s.probs {
		if p == 0 {
			continue
		}

		last = s.kept[j]

		target -= p
		if target < 0 {
			return last
		}
	}

	return last
}

// HeapArity is the number of children of a node of the heap of KthLargest: the children
// of node i are HeapArity*i+1 and HeapArity*i+2.
//
// Revisions:
//   - 2026-12-22 23:41: initial creation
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
//
// Revisions:
//   - 2026-12-22 23:41: initial creation
//   - 2026-12-23 18:51: select the next token on the float32 logits
func KthLargest(x, heap []float32, k int) float32 {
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
//
// Revisions:
//   - 2026-12-22 23:41: initial creation
//   - 2026-12-23 18:51: select the next token on the float32 logits
func SiftDown(h []float32, i int) {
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
