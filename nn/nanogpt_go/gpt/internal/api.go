// Package internal is the code of package gpt.
package internal

// NewConfig gives the size of a model with the block size and the vocabulary size; the
// other values come from WithLayers and WithBias.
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
func (c Config) WithLayers(nLayer, nHead, nEmbd int) Config {
	c.nLayer, c.nHead, c.nEmbd = nLayer, nHead, nEmbd

	return c
}

// WithBias gives c with or without the bias vectors in the linear layers and layernorms.
func (c Config) WithBias(bias bool) Config {
	c.bias = bias

	return c
}

// BlockSize gives the longest sequence of the model.
func (c Config) BlockSize() int {
	return c.blockSize
}

// VocabSize gives the number of tokens of the model.
func (c Config) VocabSize() int {
	return c.vocabSize
}

// NLayer gives the number of layers.
func (c Config) NLayer() int {
	return c.nLayer
}

// NHead gives the number of attention heads.
func (c Config) NHead() int {
	return c.nHead
}

// NEmbd gives the width of the model.
func (c Config) NEmbd() int {
	return c.nEmbd
}

// Bias tells if the linear layers and layernorms have bias vectors.
func (c Config) Bias() bool {
	return c.bias
}

// NewInfo gives the content of a model file other than the parameters, with the name of the
// data set: iteration 0, and no AdamW state.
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
func (i Info) WithProgress(iterNum int, bestValLoss float32) Info {
	i.iterNum, i.bestValLoss = iterNum, bestValLoss

	return i
}

// WithOptimizer gives i set to write the AdamW state too, so that the training can continue.
func (i Info) WithOptimizer() Info {
	i.hasOptimizer = true

	return i
}

// Dataset gives the name of the data folder.
func (i Info) Dataset() string {
	return i.dataset
}

// IterNum gives the number of training iterations done.
func (i Info) IterNum() int {
	return i.iterNum
}

// BestValLoss gives the best validation loss so far.
func (i Info) BestValLoss() float32 {
	return i.bestValLoss
}

// HasOptimizer tells if the file has the AdamW state (or if Save must write it).
func (i Info) HasOptimizer() bool {
	return i.hasOptimizer
}

// NewExec gives the run-time settings: one goroutine for each CPU and the best kernel set of
// this CPU.
func NewExec() Exec {
	return Exec{threads: 0, kernels: "", intDot: false}
}

// WithThreads gives e with the number of goroutines; 0 stands for one for each CPU.
func (e Exec) WithThreads(threads int) Exec {
	e.threads = threads

	return e
}

// WithKernels gives e with a kernel set, one of KernelNames; "" stands for the best one.
func (e Exec) WithKernels(name string) Exec {
	e.kernels = name

	return e
}

// WithIntDot gives e with the integer dot products (on) or without them: the products of
// few rows (the generation of text, one token at a time) with Q8_0 and Q4_0 weights then
// change the activations into 8-bit values too, as llama.cpp does. This is faster, but the
// results are not the same as with the float32 activations.
func (e Exec) WithIntDot(on bool) Exec {
	e.intDot = on

	return e
}

// Config gives the size of the model.
func (m *GPT) Config() Config {
	return m.cfg
}

// Params gives the parameters, all tensors in one slice (see TensorName for the order).
func (m *GPT) Params() []float32 {
	return m.mem
}

// Grads gives the gradients of the parameters, in the same layout as Params; nil before
// the first ZeroGrad.
func (m *GPT) Grads() []float32 {
	return m.grad
}

// ResetOptimizer removes the AdamW state and sets the step count to 0, for a new
// training run that starts from loaded weights.
func (m *GPT) ResetOptimizer() {
	m.m, m.v, m.step = nil, nil, 0
}

// Threads gives the number of goroutines (0: one for each CPU).
func (e Exec) Threads() int {
	return e.threads
}

// Kernels gives the name of the kernel set ("": the best set of this CPU).
func (e Exec) Kernels() string {
	return e.kernels
}
