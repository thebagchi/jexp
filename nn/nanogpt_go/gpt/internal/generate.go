package internal

// Text generation, as generate() in model.py, with a KV cache: the prompt runs one time,
// then each new token runs as one row (kvcache.go).

import (
	"fmt"
	"math"
	"math/rand/v2"
	"slices"

	"github.com/thebagchi/jexp/nn/nanogpt_go/simd/algo"
)

// The defaults of GenerateOptions, as in sample.py; DefTopP 1 keeps all tokens of top k (no
// top p) and DefPenalty 1 changes no logit (no repeat penalty), as the defaults of
// transformers.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
//   - 2027-01-01 08:17: DefTopP
//   - 2027-01-01 08:54: DefPenalty
const (
	DefNewTokens   = 500
	DefTopK        = 200
	DefTemperature = 0.8
	DefTopP        = 1
	DefPenalty     = 1
)

// GenerateOptions are the settings of Generate.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
//   - 2026-12-24 12:30: top k 0 in float32 (DrawAll), WithExactDraw for float64
//   - 2026-12-28 03:00: the size of the context (WithContext)
//   - 2026-12-28 05:00: the context shift (WithShift)
//   - 2026-12-28 12:00: the stop channel (WithStop)
//   - 2027-01-01 08:17: top p (WithTopP)
//   - 2027-01-01 08:54: the repeat penalty (WithRepeatPenalty)
//   - 2027-01-01 09:13: the function of each new token (WithToken)
//   - 2027-01-01 16:04: the samples of a batch (WithBatch)
type GenerateOptions struct {
	// rng selects the tokens; the same seed gives the same text.
	rng *rand.Rand
	// maxNewTokens is the number of tokens to add.
	maxNewTokens int
	// topK keeps only the topK most probable tokens; 0 keeps all tokens.
	topK int
	// topP keeps, after top k, the most probable tokens with a sum of at least topP of the
	// probability (0 < topP <= 1); 1 keeps all of them.
	topP float64
	// penalty changes the logit of each token of the sequence so far: a logit v < 0 becomes
	// v * penalty, else v / penalty (WithRepeatPenalty); 1 changes nothing.
	penalty float64
	// temperature divides the logits: less than 1 is more predictable, more than 1 is
	// more random. It must be more than 0.
	temperature float64
	// exact draws with top k 0 in float64 (DrawAllExact), with the tokens of the code
	// before 2026-12-24; the default is float32 (DrawAll).
	exact bool
	// context is the number of positions that the model sees (at most block_size);
	// 0 is block_size.
	context int
	// shift keeps the last half of the window in a new cache when the window is full,
	// in place of a full window for each token (WithShift).
	shift bool
	// stop ends Generate before the next token when it is closed (WithStop); nil never.
	stop <-chan struct{}
	// onToken gets each new token when it is ready (WithToken); nil for none.
	onToken func(id int32) error
	// batch is the number of samples of GenerateSamples in one batch (WithBatch); 0 and 1
	// are one sample after the other.
	batch int
}

// NewGenerateOptions gives the settings of Generate with the defaults of sample.py. rng
// selects the tokens.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
//   - 2026-12-28 03:00: the size of the context (WithContext)
//   - 2026-12-28 05:00: the context shift (WithShift)
//   - 2026-12-28 12:00: the stop channel (WithStop)
//   - 2027-01-01 08:17: no top p
//   - 2027-01-01 08:54: no repeat penalty
//   - 2027-01-01 09:13: no token function
//   - 2027-01-01 16:04: one sample after the other (batch 1)
func NewGenerateOptions(rng *rand.Rand) GenerateOptions {
	return GenerateOptions{
		rng:          rng,
		maxNewTokens: DefNewTokens,
		topK:         DefTopK,
		topP:         DefTopP,
		penalty:      DefPenalty,
		temperature:  DefTemperature,
		exact:        false,
		context:      0,
		shift:        false,
		stop:         nil,
		onToken:      nil,
		batch:        1,
	}
}

// WithStop gives o set to stop Generate before the next token when done is closed, such as
// ctx.Done() of a context; Generate then gives the tokens so far and ErrStopped.
//
// Revisions:
//   - 2026-12-28 12:00: initial creation
func (o GenerateOptions) WithStop(done <-chan struct{}) GenerateOptions {
	o.stop = done

	return o
}

// WithToken gives o with a function that gets each new token of Generate when it is ready,
// for example to show the text while the model writes it; nil (the default) for none. If f
// gives an error or panics, Generate stops and gives the tokens so far (with this token) and
// an error that wraps ErrToken (and the error of f).
//
// Revisions:
//   - 2027-01-01 09:13: initial creation
func (o GenerateOptions) WithToken(f func(id int32) error) GenerateOptions {
	o.onToken = f

	return o
}

// WithBatch gives o set to write up to n samples of GenerateSamples as one batch: each step
// makes the next token of all samples of the batch with one pass over the weights (about
// 2 to 5 times the tokens per second on the Jetson Orin Nano for 3 to 8 samples). The
// samples draw in the order of the samples in each step, thus a seed gives other text than
// one sample after the other. Each sample needs its own KV cache. n = 0 or 1 (the default)
// is one sample after the other; a batch cannot have the function of WithToken (ErrInput):
// use the done function of GenerateSamples. Generate does not use it.
//
// Revisions:
//   - 2027-01-01 16:04: initial creation
func (o GenerateOptions) WithBatch(n int) GenerateOptions {
	o.batch = n

	return o
}

// WithMaxNewTokens gives o with the number of tokens to add. The default is 500.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func (o GenerateOptions) WithMaxNewTokens(n int) GenerateOptions {
	o.maxNewTokens = n

	return o
}

// WithExactDraw gives o set to draw with top k 0 in float64 (exact), with the same tokens
// as the code before 2026-12-24 for the same seed. The default (false) is float32, as
// the softmax of PyTorch: approximately 4 times faster, and 1 token in 10,000 to 40,000
// is another one.
//
// Revisions:
//   - 2026-12-24 12:30: initial creation
func (o GenerateOptions) WithExactDraw(exact bool) GenerateOptions {
	o.exact = exact

	return o
}

// WithContext gives o with the number of positions that the model sees, as -c of
// llama.cpp: the prompt, the activations and the KV cache use at most n positions, and a
// longer text moves the window as after block_size tokens. The model is not changed: the
// tokens are those of a model with block_size n (CropBlockSize). n = 0 (the default) or
// n > block_size is block_size.
//
// Revisions:
//   - 2026-12-28 03:00: initial creation
func (o GenerateOptions) WithContext(n int) GenerateOptions {
	o.context = n

	return o
}

// WithShift gives o with the context shift (as llama.cpp) on or off. Without it (the
// default, as generate() in model.py), each new token after a full window calculates the
// whole window again: the window moves by one position for each token. With it, a full
// window keeps its last half (ShiftKeep): these tokens run again as a new prompt, at the
// positions 0.., into a new KV cache, and the next tokens use the cache. This costs one
// prompt of half the window for each half window of new tokens, but the text is not the
// same as without it: the model sees the last half to one window of tokens, at other
// positions. A prompt longer than the window also uses the cache: its last window.
//
// Revisions:
//   - 2026-12-28 05:00: initial creation
func (o GenerateOptions) WithShift(on bool) GenerateOptions {
	o.shift = on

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

// WithTopP gives o set to keep, after top k, the smallest set of the most probable tokens
// with a sum of at least p of the probability (nucleus sampling, as top_p of transformers:
// at least one token). p must be more than 0 and at most 1; the default 1 keeps all tokens.
// Tokens with the same probability at the limit are all kept.
//
// Revisions:
//   - 2027-01-01 08:17: initial creation
func (o GenerateOptions) WithTopP(p float64) GenerateOptions {
	o.topP = p

	return o
}

// WithRepeatPenalty gives o with the penalty of repeated tokens, as repetition_penalty of
// transformers (RepetitionPenaltyLogitsProcessor): before the temperature, top k and top p,
// the logit v of each token of the prompt and of the new tokens so far (one time for each
// token) becomes v * p if v < 0, else v / p, in float32. p > 1 makes repeats less
// probable, p < 1 more probable. p must be more than 0 (and a float32); the default 1
// changes nothing.
//
// Revisions:
//   - 2027-01-01 08:54: initial creation
func (o GenerateOptions) WithRepeatPenalty(p float64) GenerateOptions {
	o.penalty = p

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
// block_size). If the stop channel of opt (WithStop) is closed, Generate gives the prompt
// with the tokens so far and ErrStopped. The repeat penalty (WithRepeatPenalty) changes the
// logits of the model in place: after Generate, Logits has the changed logits of the last
// token. The function of WithToken gets each new token; if it fails, Generate gives the
// tokens so far and an error that wraps ErrToken.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
//   - 2026-12-19 10:31: quantized matrices, Q1_0, SWAR decoders, var blocks
//   - 2026-12-22 21:03: less RAM for sample, and the RAM in the --int8 table
//   - 2026-12-22 22:23: KV cache for Generate
//   - 2026-12-22 23:41: faster selection of the next token
//   - 2026-12-23 18:51: select the next token on the float32 logits
//   - 2026-12-24 12:30: top k 0 with RowMax and the ExpScores kernel (DrawAll)
//   - 2026-12-28 00:30: room for all new tokens in seq (no garbage for each token)
//   - 2026-12-28 03:00: the size of the context (WithContext)
//   - 2026-12-28 05:00: the context shift (WithShift)
//   - 2026-12-28 08:30: an error for a wrong use, not a panic
//   - 2026-12-28 12:00: the stop channel (WithStop)
//   - 2027-01-01 08:54: the repeat penalty (Repeats) on the logits of the model
//   - 2027-01-01 09:13: the function of each new token (CallToken), StartWindow
//   - 2027-01-01 09:36: the code in GenerateFrom
func (m *GPT) Generate(prompt []int32, opt GenerateOptions) ([]int32, error) {
	return GenerateFrom(m, prompt, opt, nil)
}

// GenerateSamples writes n samples of the prompt, one after the other, as n calls of Generate
// with opt (the same random source): the same tokens. The prompt runs only for the first
// sample; the next samples use its part of the KV cache and its logits (PromptCache), unless
// the cache was reset in a sample (a context shift). done (nil for none) gets each sample
// when it ends: its index and its tokens (the prompt with the new tokens). The function of
// WithToken gets each new token. If done gives an error or panics, GenerateSamples stops with
// an error that wraps ErrToken. It gives the samples so far (with the tokens so far of a
// sample that stopped) and the error of Generate; ErrInput for n < 0. With WithBatch(k), k
// samples at a time grow together (SampleJob.Batch): the prompt runs one time for all of
// them, and done gets each sample of a batch when the batch ends.
//
// Revisions:
//   - 2027-01-01 09:36: initial creation
//   - 2027-01-01 16:04: a batch of samples (WithBatch, SampleJob)
func (m *GPT) GenerateSamples(
	prompt []int32, n int, opt GenerateOptions, done func(i int, seq []int32) error,
) ([][]int32, error) {
	if n < 0 {
		return nil, fmt.Errorf("%w: %d samples: it must be 0 or more", ErrInput, n)
	}

	var (
		job = SampleJob{m: m, prompt: prompt, opt: opt, pc: new(PromptCache)}
		out = make([][]int32, 0, n)
	)

	for i := 0; i < n; {
		seqs, err := job.Next(min(max(opt.batch, 1), n-i))
		out = append(out, seqs...)

		if err != nil {
			return out, err
		}

		for _, seq := range seqs {
			if err := CallDone(done, i, seq); err != nil {
				return out, err
			}

			i++
		}
	}

	return out, nil
}

// PromptCache is the prompt of GenerateSamples after its pass: the positions of the KV cache
// (n), the logits of the last position, and the count of the resets of the cache (resets).
// A later reset (a context shift) makes it not valid. ready tells if the next sample can use
// it; uses counts the samples that used it.
//
// Revisions:
//   - 2027-01-01 09:36: initial creation
type PromptCache struct {
	logits          []float32
	n, resets, uses int
	ready           bool
}

// GenerateFrom is Generate with the prompt cache pc (nil for none): when pc is valid, the
// first step uses it in place of the pass of the prompt (PromptStep); else the pass of the
// prompt fills it.
//
// Benchmark: BenchmarkGenerate, BenchmarkGenerateSamples.
//
// Revisions:
//   - 2027-01-01 09:36: initial creation (from Generate)
func GenerateFrom(m *GPT, prompt []int32, opt GenerateOptions, pc *PromptCache) (
	[]int32, error,
) {
	if err := CheckGenerate(m, prompt, opt); err != nil {
		return nil, err
	}

	if pc != nil {
		pc.ready = pc.logits != nil && pc.resets == m.kv.resets
	}

	w, err := StartWindow(m, prompt, opt)
	if err != nil {
		return nil, err
	}

	var (
		vocab   = m.cfg.vocabSize
		seq     = append(make([]int32, 0, len(prompt)+opt.maxNewTokens), prompt...)
		sampler = NewSampler(opt.topK, vocab, m.workers.kern)
		repeats = NewRepeats(vocab, opt.penalty)
	)

	repeats.Add(prompt)

	for i := range opt.maxNewTokens {
		if Stopped(opt.stop) {
			return seq, fmt.Errorf(
				"%w after %d new tokens",
				ErrStopped,
				len(seq)-len(prompt),
			)
		}

		if i == 0 {
			err = PromptStep(m, &w, seq, pc)
		} else {
			err = w.Step(m, seq)
		}

		if err != nil {
			return nil, err
		}

		logits := m.Logits()[:vocab]
		repeats.Apply(logits)

		seq = append(seq, sampler.SampleToken(logits, opt))
		repeats.Add(seq[len(seq)-1:])

		if err := CallToken(opt.onToken, seq[len(seq)-1]); err != nil {
			return seq, err
		}
	}

	return seq, nil
}

// PromptStep is the first step of GenerateFrom (the prompt, len(seq) tokens). With a ready
// pc and a window that uses the cache, the cache keeps the n positions of pc (the reset of
// StartWindow keeps the memory of the same size) and the logits are those of pc: no pass.
// Else it is the step of w; with the cache, pc then keeps the positions and the logits.
//
// No benchmark: a copy of the logits; BenchmarkGenerateSamples.
//
// Revisions:
//   - 2027-01-01 09:36: initial creation
func PromptStep(m *GPT, w *GenWindow, seq []int32, pc *PromptCache) error {
	vocab := m.cfg.vocabSize

	if pc != nil && pc.ready && w.cached {
		m.kv.n = pc.n
		copy(m.Logits()[:vocab], pc.logits)
		pc.resets, pc.uses = m.kv.resets, pc.uses+1

		return nil
	}

	if err := w.Step(m, seq); err != nil {
		return err
	}

	if pc != nil && w.cached {
		pc.logits = append(pc.logits[:0], m.Logits()[:vocab]...)
		pc.n, pc.resets = m.kv.n, m.kv.resets
	}

	return nil
}

// CallDone calls done (the function of GenerateSamples) with the index and the tokens of a
// sample; nil done does nothing. It gives an error that wraps ErrToken when done gives an
// error (wrapped too) or panics.
//
// Revisions:
//   - 2027-01-01 09:36: initial creation
func CallDone(done func(i int, seq []int32) error, i int, seq []int32) (err error) {
	if done == nil {
		return nil
	}

	defer func() {
		if v := recover(); v != nil {
			err = fmt.Errorf("%w: panic after sample %d: %v", ErrToken, i, v)
		}
	}()

	if err := done(i, seq); err != nil {
		return fmt.Errorf("%w: sample %d: %w", ErrToken, i, err)
	}

	return nil
}

// CallToken calls f (the function of WithToken) with the token id; nil f does nothing. It
// gives an error that wraps ErrToken when f gives an error (wrapped too) or panics (the
// panic value in the text).
//
// Revisions:
//   - 2027-01-01 09:13: initial creation
func CallToken(f func(id int32) error, id int32) (err error) {
	if f == nil {
		return nil
	}

	defer func() {
		if v := recover(); v != nil {
			err = fmt.Errorf("%w: panic for token %d: %v", ErrToken, id, v)
		}
	}()

	if err := f(id); err != nil {
		return fmt.Errorf("%w: %w", ErrToken, err)
	}

	return nil
}

// Repeats are the tokens of the repeat penalty (WithRepeatPenalty): seen tells for each
// token of the vocabulary if it is in ids, the tokens so far in the order of their first
// use. A penalty of 1 has no seen and no ids: Add and Apply then do nothing.
//
// Revisions:
//   - 2027-01-01 08:54: initial creation
type Repeats struct {
	seen    []bool
	ids     []int32
	penalty float32
}

// NewRepeats gives the Repeats of a vocabulary of vocab tokens for the penalty (as float32,
// as a Python float with a float32 tensor in PyTorch).
//
// Revisions:
//   - 2027-01-01 08:54: initial creation
func NewRepeats(vocab int, penalty float64) Repeats {
	p := float32(penalty)
	if p == 1 {
		return Repeats{seen: nil, ids: nil, penalty: 1}
	}

	return Repeats{seen: make([]bool, vocab), ids: nil, penalty: p}
}

// Add puts each token of ids in r that is not in r yet. The ids are tokens of the vocabulary
// (Generate checks the prompt).
//
// Benchmark: BenchmarkRepeatPenalty.
//
// Revisions:
//   - 2027-01-01 08:54: initial creation
func (r *Repeats) Add(ids []int32) {
	if r.seen == nil {
		return
	}

	for _, id := range ids {
		if !r.seen[id] {
			r.seen[id] = true
			r.ids = append(r.ids, id)
		}
	}
}

// Apply changes the logit v of each token of r: v * penalty if v < 0, else v / penalty, as
// torch.where(score < 0, score * penalty, score / penalty) of transformers (a division, not
// a product with 1 / penalty: the bits of PyTorch). On the Jetson Orin Nano, 1.8 us for
// 1,000 tokens of the GPT-2 vocabulary (Add included).
//
// Benchmark: BenchmarkRepeatPenalty.
//
// Revisions:
//   - 2027-01-01 08:54: initial creation
func (r *Repeats) Apply(logits []float32) {
	for _, id := range r.ids {
		if v := logits[id]; v < 0 {
			logits[id] = v * r.penalty
		} else {
			logits[id] = v / r.penalty
		}
	}
}

// StartWindow gives the window of Generate for the prompt: the activations for its first
// window, and a new KV cache when the window uses the cache. Without the shift, a full window
// never uses the cache.
//
// Revisions:
//   - 2027-01-01 09:13: initial creation (from Generate)
func StartWindow(m *GPT, prompt []int32, opt GenerateOptions) (GenWindow, error) {
	var (
		block = ContextOf(m, opt)
		w     = GenWindow{
			base:   max(0, len(prompt)-block),
			block:  block,
			cached: len(prompt) < block || opt.shift,
			shift:  opt.shift,
		}
	)

	if first := min(block, len(prompt)); m.maxT < first {
		AllocActs(m, max(1, m.maxB), first)
	}

	if w.cached && opt.maxNewTokens > 0 {
		if err := m.ResetCache(
			min(len(prompt)-w.base+opt.maxNewTokens, block),
		); err != nil {
			return w, err
		}
	}

	return w, nil
}

// Stopped tells if the channel done is closed; a nil channel is never closed.
//
// Revisions:
//   - 2026-12-28 12:00: initial creation
func Stopped(done <-chan struct{}) bool {
	select {
	case <-done:
		return true
	default:
		return false
	}
}

// CheckGenerate gives the error of Generate: ErrState for a model without weights,
// ErrInput for an empty prompt, an id that is not a token of the vocabulary, or the
// options (CheckOptions).
//
// Revisions:
//   - 2026-12-28 08:30: initial creation
func CheckGenerate(m *GPT, prompt []int32, opt GenerateOptions) error {
	if err := CheckModel(m); err != nil {
		return err
	}

	if len(prompt) == 0 {
		return fmt.Errorf(
			"%w: an empty prompt: Generate needs one token or more",
			ErrInput,
		)
	}

	if err := CheckTokens(m, prompt, len(prompt)); err != nil {
		return fmt.Errorf("prompt: %w", err)
	}

	return CheckOptions(opt)
}

// GenWindow is the window of Generate: the cache has the tokens seq[base:], block is the
// context. cached is false for a full window without the context shift (shift).
//
// Revisions:
//   - 2026-12-28 08:30: initial creation (from Generate)
type GenWindow struct {
	base, block   int
	cached, shift bool
}

// Step runs the model for the next token after seq: through the KV cache, after a context
// shift (the last ShiftKeep(block) tokens as a new prompt), or on the full window.
//
// Revisions:
//   - 2026-12-28 08:30: initial creation (from Generate)
func (w *GenWindow) Step(m *GPT, seq []int32) error {
	switch {
	case w.cached && len(seq)-w.base <= w.block:
		return m.ForwardCached(seq[w.base+m.kv.n:])
	case w.cached && w.shift:
		w.base = len(seq) - ShiftKeep(w.block)
		if err := m.ResetCache(w.block); err != nil {
			return err
		}

		return m.ForwardCached(seq[w.base:])
	}

	_, err := m.Forward(seq[len(seq)-w.block:], nil, 1, w.block)

	return err
}

// ShiftKeep gives the number of tokens that the context shift keeps of a full window of
// block positions: the last half (at least one).
//
// Revisions:
//   - 2026-12-28 05:00: initial creation
func ShiftKeep(block int) int {
	return max(1, block/ShiftPart)
}

// ShiftPart is the part of the window that the context shift keeps (1/ShiftPart), as the
// half that llama.cpp keeps.
//
// Revisions:
//   - 2026-12-28 05:00: initial creation
const (
	ShiftPart = 2
)

// ContextOf gives the number of positions that Generate uses: the context of opt if it is
// more than 0 and at most block_size, else block_size.
//
// Revisions:
//   - 2026-12-28 03:00: initial creation
func ContextOf(m *GPT, opt GenerateOptions) int {
	if opt.context > 0 && opt.context < m.cfg.blockSize {
		return opt.context
	}

	return m.cfg.blockSize
}

// Sampler holds the buffers of SampleToken: the heap of KthLargest, the maxima of the
// blocks of the logits and a copy for SelectKth, the blocks and the logits that KeepTopK
// looks at again, the kept tokens and their probabilities (float32 for DrawAll), and the
// kernel set of ExpSum and ExpScores, and the copies of the probabilities for top p (made at
// the first token with top p). With them a new token makes no garbage.
//
// Revisions:
//   - 2026-12-23 18:51: initial creation
//   - 2026-12-24 12:30: top k 0 with RowMax and the ExpScores kernel (DrawAll)
//   - 2026-12-26 03:00: the maxima of the blocks of 16 logits for top k (KeepTopK)
//   - 2027-01-01 08:17: the copies for top p (nuc, nuc4)
type Sampler struct {
	heap   []float32
	maxima []float32
	sel    []float32
	blocks []int32
	cand   []float32
	kept   []int32
	probs  []float64
	probs4 []float32
	nuc    []float64
	nuc4   []float32
	kern   *algo.Kernels
}

// TopBlock is the number of logits in each block of KeepTopK; SelectKth sorts the parts of
// SelectSmall values or fewer. The buffer of KeepNucleus has NucleusParts parts of the length
// of the probabilities (the copy and the buffer of NucleusLimit).
//
// Revisions:
//   - 2026-12-26 03:00: initial creation
//   - 2027-01-01 08:29: NucleusParts
const (
	TopBlock     = 16
	SelectSmall  = 16
	NucleusParts = 2
)

// NewSampler makes a Sampler for the k largest logits of a vocabulary of n tokens (all
// tokens if k <= 0 or k >= n) with the kernel set kern.
//
// Revisions:
//   - 2026-12-23 18:51: initial creation
//   - 2026-12-24 12:30: top k 0 with RowMax and the ExpScores kernel (DrawAll)
//   - 2026-12-26 03:00: the maxima of the blocks of 16 logits for top k (KeepTopK)
//   - 2027-01-01 08:17: no copies for top p
func NewSampler(k, n int, kern *algo.Kernels) Sampler {
	var (
		heap, maxima, sel, cand []float32
		blocks, kept            []int32
	)

	if k > 0 && k < n {
		heap, kept = make([]float32, k), make([]int32, 0, k)
	}

	if nb := (n + TopBlock - 1) / TopBlock; k > 0 && k <= nb {
		maxima, sel = make([]float32, nb), make([]float32, nb)
		blocks, cand = make([]int32, 0, k), make([]float32, 0, k*TopBlock)
	}

	return Sampler{
		heap:   heap,
		maxima: maxima,
		sel:    sel,
		blocks: blocks,
		cand:   cand,
		kept:   kept,
		probs:  make([]float64, 0, max(len(heap), n)),
		probs4: make([]float32, 0, n),
		nuc:    nil,
		nuc4:   nil,
		kern:   kern,
	}
}

// SampleToken selects the next token from the logits, as generate() in model.py: the
// scores are the logits divided by the temperature, the scores below the k-th largest are
// removed (top k), and one token is drawn at random with the softmax of the kept scores
// as probabilities (torch.multinomial). The temperature is larger than 0, thus the order
// of the logits is the order of the scores: KeepTopK uses the logits, and only the kept
// tokens get a division and an exponential. A division of all 50,257 logits of GPT-2 and
// the passes of the softmax over all of them took about 0.4 ms for each token on the
// Jetson, while the 5 other goroutines waited.
//
// Benchmark: BenchmarkSampleToken.
//
// Revisions:
//   - 2026-12-23 18:51: initial creation
//   - 2026-12-24 12:30: top k 0 with RowMax and the ExpScores kernel (DrawAll)
//   - 2026-12-26 03:00: the kept tokens from KeepTopK
func (s *Sampler) SampleToken(logits []float32, opt GenerateOptions) int32 {
	k := opt.topK
	if (k <= 0 || k >= len(logits)) && opt.exact {
		return s.DrawAllExact(logits, opt)
	}

	if k <= 0 || k >= len(logits) {
		return s.DrawAll(logits, opt)
	}

	s.KeepTopK(logits, k)

	return s.Draw(logits, opt)
}

// KeepTopK sets kept to the tokens with a logit of at least the k-th largest logit, in the
// order of the tokens (1 <= k < len(logits)). With at least k blocks of TopBlock logits it
// looks first at the maxima of the blocks: their k-th largest L is at most the k-th largest
// logit (k blocks have a logit of L or more), so each kept token is in a block with a
// maximum of L or more. The limit (SelectKth of the logits of L or more in these blocks)
// and the kept tokens then use only these blocks (approximately k blocks): the same limit
// and the same tokens as a pass over all logits. The heap of KthLargest is slow here: for
// 3,142 maxima it changes as often as for all 50,257 logits (about k ln(n/k) times). On
// the Jetson (GPT-2, k 200): 146 -> 68 us.
//
// Benchmark: BenchmarkSampleToken.
//
// Revisions:
//   - 2026-12-26 03:00: initial creation (from SampleToken)
func (s *Sampler) KeepTopK(logits []float32, k int) {
	s.kept = s.kept[:0]

	if nb := (len(logits) + TopBlock - 1) / TopBlock; len(s.maxima) != nb {
		limit := KthLargest(logits, s.heap, k)

		for i, v := range logits {
			if v >= limit {
				s.kept = append(s.kept, int32(i))
			}
		}

		return
	}

	BlockMaxima(s.maxima, logits)
	copy(s.sel, s.maxima)

	s.Candidates(logits, SelectKth(s.sel, k))

	var (
		limit = SelectKth(s.cand, k)
		n     = int32(len(logits)) //nolint:gosec // fewer than 2^31 tokens
	)

	for _, b := range s.blocks {
		for i := b * TopBlock; i < min((b+1)*TopBlock, n); i++ {
			if logits[i] >= limit {
				s.kept = append(s.kept, i)
			}
		}
	}
}

// Candidates sets blocks to the blocks with a maximum of low or more, and cand to their
// logits of low or more (KeepTopK).
//
// Benchmark: BenchmarkSampleToken.
//
// Revisions:
//   - 2026-12-26 03:00: initial creation
func (s *Sampler) Candidates(logits []float32, low float32) {
	s.blocks, s.cand = s.blocks[:0], s.cand[:0]

	for b, m := range s.maxima {
		if m < low {
			continue
		}

		s.blocks = append(s.blocks, int32(b))

		for _, v := range logits[b*TopBlock : min((b+1)*TopBlock, len(logits))] {
			if v >= low {
				s.cand = append(s.cand, v)
			}
		}
	}
}

// SelectKth gives the k-th largest value of x (1 <= k <= len(x)), as KthLargest, and
// changes the order of x (quickselect): the median of 3 values is the pivot, a pass puts
// the values below, equal to and above it in 3 parts, and the search goes on in the part
// with the position len(x)-k (or ends in the equal part). Parts of SelectSmall values or
// fewer are sorted. The values have no NaN.
//
// Benchmark: BenchmarkSampleToken.
//
// Revisions:
//   - 2026-12-26 03:00: initial creation
func SelectKth(x []float32, k int) float32 {
	var (
		t      = len(x) - k
		lo, hi = 0, len(x)
	)

	for hi-lo > SelectSmall {
		var (
			a, b, c   = x[lo], x[lo+(hi-lo)/2], x[hi-1]
			p         = max(min(a, b), min(max(a, b), c))
			lt, i, gt = lo, lo, hi
		)

		for i < gt {
			switch v := x[i]; {
			case v < p:
				x[lt], x[i] = v, x[lt]
				lt++
				i++
			case v > p:
				gt--
				x[i], x[gt] = x[gt], v
			default:
				i++
			}
		}

		switch {
		case t < lt:
			hi = lt
		case t >= gt:
			lo = gt
		default:
			return p
		}
	}

	slices.Sort(x[lo:hi])

	return x[t]
}

// BlockMaxima sets maxima[b] to the largest of the logits b*TopBlock..(b+1)*TopBlock-1
// (the last block can be shorter), with 4 lanes as RowMax. The logits have no NaN.
//
// Benchmark: BenchmarkSampleToken.
//
// Revisions:
//   - 2026-12-26 03:00: initial creation
func BlockMaxima(maxima, logits []float32) {
	full := len(logits) / TopBlock

	for b := range full {
		var (
			v              = (*[TopBlock]float32)(logits[b*TopBlock:])
			m0, m1, m2, m3 = v[0], v[1], v[2], v[3]
		)

		for j := SumLanes; j < TopBlock; j += SumLanes {
			m0 = max(m0, v[j])
			m1 = max(m1, v[j+1])
			m2 = max(m2, v[j+2])
			m3 = max(m3, v[j+3])
		}

		maxima[b] = max(m0, m1, m2, m3)
	}

	if full < len(maxima) {
		maxima[full] = slices.Max(logits[full*TopBlock:])
	}
}

// Draw selects one of the kept tokens at random with the softmax of their scores as
// probabilities, after top p (KeepNucleus). A score of -Inf gets the probability 0 without a
// call of math.Exp.
//
// Benchmark: BenchmarkSampleToken, BenchmarkSampleTopP.
//
// Revisions:
//   - 2026-12-23 18:51: initial creation
//   - 2027-01-01 08:17: top p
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

	sum = KeepNucleus(s.probs, &s.nuc, sum, opt.topP)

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

// DrawAll is DrawAllExact in float32, as generate() of nanoGPT in PyTorch: the scores
// are logits / temperature in float32 (a division, with the bits of PyTorch), and the
// ExpSum kernel writes e^(score - max) for all of them, as F.softmax before the division
// by the sum. The total is the float64 sum of these values, the same sum as the search of
// Pick (a float32 total would move the limits of all tokens). A logit of -Inf gets the
// probability 0. torch.multinomial draws one token as argmax(p / q) with q ~ Exp(1), one
// random number for each token; Pick keeps the search of Draw (one random number). On the
// Jetson: 0.30 ms for the 50,257 logits of GPT-2 (DrawAllExact 0.93 ms); each probability
// is within 3e-6 of the float64 one, and 1 token in 10,000 to 40,000 is another one. Top p
// (KeepNucleus) comes before the draw.
//
// Benchmark: BenchmarkSampleAll, BenchmarkSampleTopP.
//
// Revisions:
//   - 2026-12-24 12:30: initial creation
//   - 2027-01-01 08:17: top p
//   - 2027-01-01 09:28: no KeepNucleus call for top p 1 (0.33 -> 0.30 ms)
func (s *Sampler) DrawAll(logits []float32, opt GenerateOptions) int32 {
	if cap(s.probs4) < len(logits) {
		s.probs4 = make([]float32, 0, len(logits))
	}

	var (
		p    = s.probs4[:len(logits)]
		low  = float32(math.Inf(-1))
		temp = float32(opt.temperature)
		sum  float64
	)

	// a loop in Go: NEON was not faster (the divider is the limit, 44 us on the Jetson)
	for j, v := range logits {
		p[j] = v / temp
	}

	s.kern.ExpSum(p, RowMax(logits)/temp, 1)

	for j, v := range logits {
		if v == low {
			p[j] = 0
		}

		sum += float64(p[j])
	}

	// The inlined KeepNucleus made the loops above slower, also for top p 1 (kit: 0.30 ->
	// 0.33 ms); without the call for top p 1 they have the speed of the code before top p.
	if opt.topP < 1 {
		sum = KeepNucleus(p, &s.nuc4, sum, opt.topP)
	}

	return Pick(p, opt.rng.Float64()*sum)
}

// DrawAllExact is Draw for all tokens (top k 0), with the same bits: the largest score is
// RowMax of the logits divided by the temperature (a division by a value larger than 0
// keeps the order), and the ExpScores kernel gives the probabilities and their sum in the
// order of the tokens, as math.Exp and the loop of Draw. There is no list of the kept
// tokens: the index of a probability is its token. The logits have no NaN. Top p
// (KeepNucleus) comes before the draw.
//
// Benchmark: BenchmarkSampleAllExact, BenchmarkSampleTopP.
//
// Revisions:
//   - 2026-12-24 12:30: initial creation
//   - 2027-01-01 08:17: top p
func (s *Sampler) DrawAllExact(logits []float32, opt GenerateOptions) int32 {
	if cap(s.probs) < len(logits) {
		s.probs = make([]float64, 0, len(logits))
	}

	var (
		top = float64(RowMax(logits)) / opt.temperature
		p   = s.probs[:len(logits)]
		sum = s.kern.ExpScores(p, logits, opt.temperature, top)
	)

	sum = KeepNucleus(p, &s.nuc, sum, opt.topP)

	return Pick(p, opt.rng.Float64()*sum)
}

// KeepNucleus is top p for the probabilities p (not normalized; their sum is sum): it sets
// to 0 each probability below the limit of NucleusLimit (the smallest set of the largest
// probabilities with a sum of at least topP*sum), and gives the sum of the kept ones. buf
// holds the copy of the probabilities and the buffer of NucleusLimit (2 len(p) values); it
// grows at the first call. The copy
// leaves out each probability of at most (1-topP)*sum/len(p): all of them together have a
// sum of at most (1-topP)*sum, thus top p removes them, and the sums of the larger ones do
// not change. topP >= 1 changes nothing. As TopPLogitsWarper of transformers, which removes
// a token when the sum of the probabilities up to it in ascending order is at most 1 - top_p,
// it keeps a token when the sum of the larger probabilities is less than topP; at least one
// token.
//
// Benchmark: BenchmarkSampleTopP.
//
// Revisions:
//   - 2027-01-01 08:17: initial creation
func KeepNucleus[T float32 | float64](p []T, buf *[]T, sum, topP float64) float64 {
	if topP >= 1 || !(sum > 0) {
		return sum
	}

	if cap(*buf) < NucleusParts*len(p) {
		*buf = make([]T, 0, NucleusParts*len(p))
	}

	var (
		x = (*buf)[:len(p)]
		n = CopyAbove(x, p, (1-topP)*sum/float64(len(p)))
	)

	if n == 0 { // the rounding of the low limit: the copy of all probabilities above 0
		n = CopyAbove(x, p, 0)
	}

	return KeepFrom(p, NucleusLimit(x[:n], (*buf)[n:2*n], topP*sum))
}

// KeepFrom sets to 0 each value of p below limit and gives the sum of the others
// (KeepNucleus). The store of the value or 0 and the sum have no branch.
//
// Benchmark: BenchmarkSampleTopP.
//
// Revisions:
//   - 2027-01-01 08:17: initial creation
func KeepFrom[T float32 | float64](p []T, limit T) float64 {
	var kept float64

	for j, v := range p {
		if v < limit {
			v = 0
		}

		p[j] = v
		kept += float64(v)
	}

	return kept
}

// NucleusLimit gives the smallest value L of x such that the values of L or more have a sum
// of at least target, as the value where the running sum of x in descending order first
// reaches target; the smallest value of x if the rounding never reaches it. It changes the
// order of x and y (the same length; a quickselect as SelectKth, with the sums of the
// parts): a pass writes the values above the pivot first into y (SplitAbove), and x and y
// change places; if these values have the target, the search goes on there, else in the rest
// with the rest of the target. If the pivot is the largest value, NucleusStep takes the
// values equal to it. Parts of SelectSmall values or fewer are sorted. The values are above 0
// and have no NaN; x is not empty. On the PC (GPT-2, top k 0, normal logits, top p 0.9):
// 3 parts in place 1.4 ms more than no top p, 2 parts in place (a store then a load of the
// same value for each value) 1.3 ms, SplitAbove 0.7 ms. On the Jetson Orin Nano SampleAll
// takes 0.32 ms, with top p 0.9 1.00 ms (exact: 1.59 ms).
//
// Benchmark: BenchmarkSampleTopP.
//
// Revisions:
//   - 2027-01-01 08:17: initial creation
func NucleusLimit[T float32 | float64](x, y []T, target float64) T {
	lo, hi := 0, len(x)

	for hi-lo > SelectSmall {
		var (
			a, b, c = x[lo], x[lo+(hi-lo)/2], x[hi-1]
			pivot   = max(min(a, b), min(max(a, b), c))
			gt      = SplitAbove(y[lo:hi], x[lo:hi], pivot)
			above   = SumOf(y[lo : lo+gt])
		)

		x, y = y, x

		switch {
		case above >= target:
			hi = lo + gt
		case gt > 0:
			target -= above
			lo += gt
		default:
			n, done := NucleusStep(x[lo:hi], pivot, target)
			if done {
				return pivot
			}

			target -= float64(pivot) * float64(n)
			lo += n
		}
	}

	part := x[lo:hi]
	slices.Sort(part)

	for j := len(part) - 1; j > 0; j-- {
		if target -= float64(part[j]); target <= 0 {
			return part[j]
		}
	}

	return part[0]
}

// SplitAbove writes the values of src above pivot at the start of dst and the others at its
// end, and gives the number of the first ones (NucleusLimit; dst has the length of src). Each
// value goes to both free places, and only the counts depend on the comparison (conditional
// moves, no branch to predict): the next value takes the place that is not its own.
//
// Benchmark: BenchmarkSampleTopP.
//
// Revisions:
//   - 2027-01-01 08:17: initial creation
func SplitAbove[T float32 | float64](dst, src []T, pivot T) int {
	j, k := 0, len(dst)-1

	for _, v := range src {
		dst[j] = v
		dst[k] = v

		c := 0
		if v > pivot {
			c = 1
		}

		j += c
		k -= 1 - c
	}

	return j
}

// NucleusStep is the step of NucleusLimit when pivot is the largest value of x: it puts the
// values equal to pivot first and gives their number, and true if their sum has the target
// or they are all the values of x (the rounding).
//
// Benchmark: BenchmarkSampleTopP.
//
// Revisions:
//   - 2027-01-01 08:17: initial creation
func NucleusStep[T float32 | float64](x []T, pivot T, target float64) (int, bool) {
	n := 0

	for i, v := range x {
		if v == pivot {
			x[i], x[n] = x[n], v
			n++
		}
	}

	return n, float64(pivot)*float64(n) >= target || n == len(x)
}

// CopyAbove writes the values of p above low at the start of x (the length of p) and gives
// their number (KeepNucleus). Each value goes to the next free place, and only the count
// depends on the comparison (no branch to predict). With KeepFrom without branches, top p
// on the Jetson Orin Nano (GPT-2, top k 0, top p 0.9): 1.094 -> 1.002 ms, exact 1.669 ->
// 1.588 ms.
//
// Benchmark: BenchmarkSampleTopP.
//
// Revisions:
//   - 2027-01-01 08:17: initial creation
func CopyAbove[T float32 | float64](x, p []T, low float64) int {
	n := 0

	for _, v := range p {
		x[n] = v

		if float64(v) > low {
			n++
		}
	}

	return n
}

// SumOf gives the float64 sum of x.
//
// Benchmark: BenchmarkSampleTopP.
//
// Revisions:
//   - 2027-01-01 08:17: initial creation
func SumOf[T float32 | float64](x []T) float64 {
	var s float64

	for _, v := range x {
		s += float64(v)
	}

	return s
}

// Pick gives the token of the probability p[j] where the running sum of p first passes
// target (the search of Draw over all tokens): the index j, the last token with p > 0 if
// the rounding never passes it, 0 if all p are 0.
//
// Benchmark: BenchmarkSampleAll.
//
// Revisions:
//   - 2026-12-24 12:30: initial creation
func Pick[T float32 | float64](p []T, target float64) int32 {
	last := int32(0)

	for j, v := range p {
		if v == 0 {
			continue
		}

		last = int32(j)

		target -= float64(v)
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
