package internal

// The samples of GenerateSamples as a batch (WithBatch): the prompt runs one time, its KV
// cache is copied to the cache of each sample, and each step makes the next token of all
// samples with one pass over the weights (ForwardBatch).

import (
	"fmt"
)

// GenBatch is one batch of GenerateSamples: the samples (seqs), the repeat penalty of each
// sample, the logits of the prompt (first, the same for all samples), the row of logits of
// the first token of a sample (row), and the tokens of a step (inputs).
//
// Revisions:
//   - 2027-01-01 16:04: initial creation
type GenBatch struct {
	seqs       [][]int32
	repeats    []Repeats
	first, row []float32
	inputs     []int32
}

// NewGenBatch gives the GenBatch of k samples of the prompt with the repeat penalty of opt
// for a vocabulary of vocab tokens.
//
// No benchmark: the memory of a batch; BenchmarkGenerateSamples.
//
// Revisions:
//   - 2027-01-01 16:04: initial creation
func NewGenBatch(prompt []int32, k int, opt GenerateOptions, vocab int) GenBatch {
	g := GenBatch{
		seqs:    make([][]int32, k),
		repeats: make([]Repeats, k),
		first:   nil,
		row:     make([]float32, vocab),
		inputs:  nil,
	}

	for b := range k {
		g.seqs[b] = append(make([]int32, 0, len(prompt)+opt.maxNewTokens), prompt...)
		g.repeats[b] = NewRepeats(vocab, opt.penalty)
		g.repeats[b].Add(prompt)
	}

	return g
}

// SampleJob is the work of GenerateSamples: the model, the prompt, the options, and the
// prompt cache of all its samples.
//
// Revisions:
//   - 2027-01-01 16:04: initial creation
type SampleJob struct {
	m      *GPT
	prompt []int32
	opt    GenerateOptions
	pc     *PromptCache
}

// Next gives the next k samples of the job: one sample of GenerateFrom for a batch of 1
// (WithBatch 0 or 1), else Batch.
//
// Benchmark: BenchmarkGenerateSamples.
//
// Revisions:
//   - 2027-01-01 16:04: initial creation (NextSamples)
func (j *SampleJob) Next(k int) ([][]int32, error) {
	if j.opt.batch > 1 {
		return j.Batch(k)
	}

	seq, err := GenerateFrom(j.m, j.prompt, j.opt, j.pc)
	if seq == nil {
		return nil, err
	}

	return [][]int32{seq}, err
}

// Start checks the job and makes the window and the caches of a batch of k samples: the
// cache of row 0 (StartWindow) and the caches of the other rows (ResetMore).
//
// Revisions:
//   - 2027-01-01 16:04: initial creation
func (j *SampleJob) Start(k int) (GenWindow, error) {
	var (
		m    = j.m
		none GenWindow
	)

	if err := CheckGenerate(m, j.prompt, j.opt); err != nil {
		return none, err
	}

	j.pc.ready = j.pc.logits != nil && j.pc.resets == m.kv.resets

	w, err := StartWindow(m, j.prompt, j.opt)
	if err != nil {
		return w, err
	}

	if w.cached && j.opt.maxNewTokens > 0 {
		if err := ResetMore(m, k, m.kv.size); err != nil {
			return w, err
		}
	}

	return w, nil
}

// Batch writes k samples of the prompt as a batch: in each step the samples draw their
// tokens in the order 0..k-1 with the random source of the options. The first step is the
// prompt in the cache of row 0 (PromptStep, with the prompt cache of the job); its cache and
// its logits then go to all samples. It gives the samples and the errors of Generate; after
// ErrStopped, the samples so far.
//
// Benchmark: BenchmarkGenerateSamples.
//
// Revisions:
//   - 2027-01-01 16:04: initial creation (GenerateBatch)
func (j *SampleJob) Batch(k int) ([][]int32, error) {
	w, err := j.Start(k)
	if err != nil {
		return nil, err
	}

	var (
		m, opt  = j.m, j.opt
		vocab   = m.cfg.vocabSize
		g       = NewGenBatch(j.prompt, k, opt, vocab)
		sampler = NewSampler(opt.topK, vocab, m.workers.kern)
	)

	for i := range opt.maxNewTokens {
		if Stopped(opt.stop) {
			return g.seqs, fmt.Errorf("%w after %d new tokens", ErrStopped, i)
		}

		if err := g.Step(m, &w, i, j.pc); err != nil {
			return nil, err
		}

		for b := range k {
			logits := g.Logits(m, b, i)
			g.repeats[b].Apply(logits)

			g.seqs[b] = append(g.seqs[b], sampler.SampleToken(logits, opt))
			g.repeats[b].Add(g.seqs[b][len(g.seqs[b])-1:])
		}
	}

	return g.seqs, nil
}

// Step runs the model for step i of the batch: the prompt for i = 0 (PromptStep, then
// CopyKV of its cache to the other rows), else StepBatch.
//
// Benchmark: BenchmarkGenerateSamples.
//
// Revisions:
//   - 2027-01-01 16:04: initial creation
func (g *GenBatch) Step(m *GPT, w *GenWindow, i int, pc *PromptCache) error {
	if i > 0 {
		return w.StepBatch(m, g)
	}

	if err := PromptStep(m, w, g.seqs[0], pc); err != nil {
		return err
	}

	g.first = append(g.first[:0], m.Logits()[:m.cfg.vocabSize]...)

	if w.cached {
		for b := 1; b < len(g.seqs); b++ {
			CopyKV(m, CacheOf(m, b), &m.kv)
		}
	}

	return nil
}

// Logits gives the logits of sample b after step i: a copy of the logits of the prompt for
// i = 0 (the repeat penalty changes them), else row b of the logits of the model.
//
// Revisions:
//   - 2027-01-01 16:04: initial creation
func (g *GenBatch) Logits(m *GPT, b, i int) []float32 {
	if i == 0 {
		copy(g.row, g.first)

		return g.row
	}

	vocab := m.cfg.vocabSize

	return m.Logits()[b*vocab : (b+1)*vocab]
}

// Inputs gives the tokens seqs[b][from:] of all samples, one sample after the other, in the
// memory of g (the samples have the same length).
//
// No benchmark: a copy of a few tokens for each step.
//
// Revisions:
//   - 2027-01-01 16:04: initial creation
func (g *GenBatch) Inputs(from int) []int32 {
	g.inputs = g.inputs[:0]
	for _, s := range g.seqs {
		g.inputs = append(g.inputs, s[from:]...)
	}

	return g.inputs
}

// StepBatch is Step of the window for all samples of g: through the caches (ForwardBatch),
// after a context shift of all samples (new caches of the last ShiftKeep(block) tokens), or
// on the full windows (Forward with one row of the batch for each sample).
//
// Benchmark: BenchmarkGenerateSamples.
//
// Revisions:
//   - 2027-01-01 16:04: initial creation
func (w *GenWindow) StepBatch(m *GPT, g *GenBatch) error {
	var (
		k = len(g.seqs)
		n = len(g.seqs[0])
	)

	switch {
	case w.cached && n-w.base <= w.block:
		return ForwardBatch(m, g.Inputs(w.base+m.kv.n), k)
	case w.cached && w.shift:
		w.base = n - ShiftKeep(w.block)
		if err := m.ResetCache(w.block); err != nil {
			return err
		}

		if err := ResetMore(m, k, w.block); err != nil {
			return err
		}

		return ForwardBatch(m, g.Inputs(w.base), k)
	}

	_, err := m.Forward(g.Inputs(n-w.block), nil, k, w.block)

	return err
}
