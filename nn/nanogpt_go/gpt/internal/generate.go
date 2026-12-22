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
		sorted = make([]float64, vocab)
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

		KeepTopK(scores, sorted, opt.topK)
		seq = append(seq, DrawToken(scores, opt.rng))
	}

	return seq
}

// KeepTopK sets all scores below the k-th largest score to -Inf; k <= 0 keeps all scores.
// buf (len(scores) floats or more) holds a sorted copy of the scores, thus it makes no
// garbage.
func KeepTopK(scores, buf []float64, k int) {
	if k <= 0 || k >= len(scores) {
		return
	}

	sorted := buf[:len(scores)]
	copy(sorted, scores)
	slices.Sort(sorted)
	limit := sorted[len(sorted)-k]

	for i, v := range scores {
		if v < limit {
			scores[i] = math.Inf(-1)
		}
	}
}

// DrawToken changes the scores into probabilities (softmax) and selects one token at
// random with these probabilities, as torch.multinomial.
func DrawToken(scores []float64, rng *rand.Rand) int32 {
	top := slices.Max(scores)

	var sum float64

	for i, v := range scores {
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
