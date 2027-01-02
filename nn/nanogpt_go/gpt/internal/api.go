// Package internal is the code of package gpt.
package internal

// NewConfig gives the size of a model with the block size and the vocabulary size; the
// other values come from WithLayers and WithBias.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func NewConfig(blockSize, vocabSize int) Config {
	return Config{
		blockSize: blockSize,
		vocabSize: vocabSize,
		nLayer:    0,
		nHead:     0,
		nEmbd:     0,
		bias:      false,
	}
}

// WithLayers gives c with the number of layers, the number of heads and the width.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func (c Config) WithLayers(nLayer, nHead, nEmbd int) Config {
	c.nLayer, c.nHead, c.nEmbd = nLayer, nHead, nEmbd

	return c
}

// WithBias gives c with or without the bias vectors in the linear layers and layernorms.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func (c Config) WithBias(bias bool) Config {
	c.bias = bias

	return c
}

// BlockSize gives the longest sequence of the model.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func (c Config) BlockSize() int {
	return c.blockSize
}

// VocabSize gives the number of tokens of the model.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func (c Config) VocabSize() int {
	return c.vocabSize
}

// NLayer gives the number of layers.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func (c Config) NLayer() int {
	return c.nLayer
}

// NHead gives the number of attention heads.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func (c Config) NHead() int {
	return c.nHead
}

// NEmbd gives the width of the model.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func (c Config) NEmbd() int {
	return c.nEmbd
}

// Bias tells if the linear layers and layernorms have bias vectors.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func (c Config) Bias() bool {
	return c.bias
}

// NewInfo gives the content of a model file other than the parameters, with the name of the
// data set: iteration 0, and no AdamW state.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func NewInfo(dataset string) Info {
	return Info{
		dataset:      dataset,
		iterNum:      0,
		bestValLoss:  0,
		hasOptimizer: false,
	}
}

// WithProgress gives i with the number of training iterations done and the best validation
// loss so far.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func (i Info) WithProgress(iterNum int, bestValLoss float32) Info {
	i.iterNum, i.bestValLoss = iterNum, bestValLoss

	return i
}

// WithOptimizer gives i set to write the AdamW state too, so that the training can continue.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func (i Info) WithOptimizer() Info {
	i.hasOptimizer = true

	return i
}

// Dataset gives the name of the data folder.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func (i Info) Dataset() string {
	return i.dataset
}

// IterNum gives the number of training iterations done.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func (i Info) IterNum() int {
	return i.iterNum
}

// BestValLoss gives the best validation loss so far.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func (i Info) BestValLoss() float32 {
	return i.bestValLoss
}

// HasOptimizer tells if the file has the AdamW state (or if Save must write it).
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func (i Info) HasOptimizer() bool {
	return i.hasOptimizer
}

// NewExec gives the run-time settings: one goroutine for each CPU and the best kernel set of
// this CPU.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
//   - 2026-12-22 13:32: 8-bit activations with integer dot products (--int8)
//   - 2026-12-27 06:00: the Q8 KV cache
//   - 2027-01-01 19:58: the kind of the cache (CacheDefault)
func NewExec() Exec {
	return Exec{threads: 0, kernels: "", intDot: false, cache: CacheDefault}
}

// WithThreads gives e with the number of goroutines; 0 stands for one for each CPU.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func (e Exec) WithThreads(threads int) Exec {
	e.threads = threads

	return e
}

// WithKernels gives e with a kernel set, one of KernelNames; "" stands for the best one.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func (e Exec) WithKernels(name string) Exec {
	e.kernels = name

	return e
}

// WithIntDot gives e with the integer dot products (on) or without them: the products of
// few rows (the generation of text, one token at a time) with quantized weights then
// change the activations into 8-bit values too, as llama.cpp does. This is faster, but the
// results are not the same as with the float32 activations.
//
// Revisions:
//   - 2026-12-22 13:32: initial creation
//   - 2026-12-22 14:10: integer dot products for Q1_0, and an --int8 table
func (e Exec) WithIntDot(on bool) Exec {
	e.intDot = on

	return e
}

// WithCacheQ8 gives e with the KV cache as Q8 blocks (on: about a quarter of float32,
// as llama.cpp -ctk q8_0 -ctv q8_0) or as the kernel set keeps it (off: float16 or
// float32). The scores q . k then use the integer dot products with q as Q8 blocks; the
// results are not the same as without it. It needs a head size of a multiple of 32 (else
// the cache stays float16 or float32); ResetCache makes the new cache. On replaces the
// other kinds; off changes only a Q8 cache.
//
// Revisions:
//   - 2026-12-27 06:00: initial creation
//   - 2027-01-01 19:58: one kind of cache (CacheKind)
func (e Exec) WithCacheQ8(on bool) Exec {
	e.cache = SetCache(e.cache, CacheQ8, on)

	return e
}

// WithCacheQ4 gives e with the KV cache as Q4_0 blocks (on: about a sixth of float32, as
// llama.cpp -ctk q4_0 -ctv q4_0, a float32 scale for each 32 values) or as the kernel set
// keeps it (off). As WithCacheQ8, with larger changes of the results; it needs a head size
// of a multiple of 32. On replaces the other kinds; off changes only a Q4 cache.
//
// Revisions:
//   - 2027-01-01 21:03: initial creation
func (e Exec) WithCacheQ4(on bool) Exec {
	e.cache = SetCache(e.cache, CacheQ4, on)

	return e
}

// WithCacheQ1 gives e with the KV cache as one bit for each value and a float32 scale for
// each 64 values (on: about a twentieth of float32) or as the kernel set keeps it (off).
// The results change much more than with the Q8 and Q4 caches: an experiment. It needs a
// head size of a multiple of 64. On replaces the other kinds; off changes only a Q1 cache.
//
// Revisions:
//   - 2027-01-01 21:03: initial creation
func (e Exec) WithCacheQ1(on bool) Exec {
	e.cache = SetCache(e.cache, CacheQ1, on)

	return e
}

// WithCacheF32 gives e with the KV cache as float32 values (on: twice the memory of the
// float16 cache of the SIMD kernel sets, as llama.cpp -ctk f32 -ctv f32) or as the kernel
// set keeps it (off). ResetCache makes the new cache. On replaces the other kinds; off
// changes only a float32 cache.
//
// Revisions:
//   - 2027-01-01 19:58: initial creation
func (e Exec) WithCacheF32(on bool) Exec {
	e.cache = SetCache(e.cache, CacheF32, on)

	return e
}

// SetCache gives kind for on, else CacheDefault in place of kind, else now.
//
// Revisions:
//   - 2027-01-01 19:58: initial creation
func SetCache(now, kind CacheKind, on bool) CacheKind {
	switch {
	case on:
		return kind
	case now == kind:
		return CacheDefault
	}

	return now
}

// Config gives the size of the model.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func (m *GPT) Config() Config {
	return m.cfg
}

// Params gives the parameters, all tensors in one slice (see TensorName for the order).
// The slice is the model's memory, not a copy: a write changes the model, and InitWeights
// and Update write into it. Quantize makes new memory (without the quantized tensors) and
// Close drops it; after that the old slice is no longer the model's.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
//   - 2026-12-28 14:00: the slice is the model's memory
func (m *GPT) Params() []float32 {
	return m.mem
}

// Grads gives the gradients of the parameters, in the same layout as Params; nil before
// the first ZeroGrad. The slice is the model's own: ZeroGrad clears it, Backward adds to
// it, ClipGradNorm scales it; Quantize and Close drop it.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
//   - 2026-12-28 14:00: the slice is the model's own
func (m *GPT) Grads() []float32 {
	return m.grad
}

// Threads gives the number of goroutines (0: one for each CPU).
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func (e Exec) Threads() int {
	return e.threads
}

// Kernels gives the name of the kernel set ("": the best set of this CPU).
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func (e Exec) Kernels() string {
	return e.kernels
}
