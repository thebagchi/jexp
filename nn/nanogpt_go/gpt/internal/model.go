package internal

// The GPT model: the parameters, the activations, the forward pass, the backward pass
// and AdamW. It follows model.py of nanoGPT. Differences: no dropout, float32 only.

import (
	"fmt"
	"math"
	"math/rand/v2"
	"runtime"

	"github.com/thebagchi/jexp/nn/nanogpt_go/simd/algo"
)

// NumTensors is the number of parameter tensors of a model.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
const (
	NumTensors = 16
)

// InitStd is the standard deviation of the random start values, as in model.py.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
const (
	InitStd = 0.02
)

// ResidualPaths is the number of residual additions in each block; the c_proj weights
// start with InitStd / sqrt(ResidualPaths * n_layer), as in the GPT-2 paper.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
const (
	ResidualPaths = 2
)

// AdamEps is the epsilon of AdamW, as in torch.optim.AdamW.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
const (
	AdamEps = 1e-8
)

// ClipEps is added to the gradient norm before the division, as in clip_grad_norm_.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
const (
	ClipEps = 1e-6
)

// NormBlock is the number of gradients in one partial sum of ClipGradNorm.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
const (
	NormBlock = 1 << 16
)

// ActGrowth is the factor of the sequence length when Prepare makes larger buffers.
//
// Revisions:
//   - 2026-12-22 21:03: initial creation
const (
	ActGrowth = 2
)

// BytesPerFloat is the size of a float32, HalfBytes the size of a float16 (the KV cache).
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
//   - 2026-12-26 05:00: HalfBytes
const (
	BytesPerFloat = 4
	HalfBytes     = 2
)

// ParamCopies is the number of floats for each parameter during training:
// the weight, the gradient, and the AdamW m and v.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
const (
	ParamCopies = 4
)

// The start values of a tensor: InitZero (zeros), InitOnes (ones), InitNormal (normal
// with InitStd), InitProj (normal with the smaller std of the c_proj weights).
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
const (
	InitZero InitKind = iota
	InitOnes
	InitNormal
	InitProj
)

// InitKind is the kind of start value of a tensor.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
type InitKind int

// TensorSpec is the name, the weight decay and the start value of one parameter tensor.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
type TensorSpec struct {
	name  string
	decay bool
	init  InitKind
}

// Config is the size of a GPT model, as GPTConfig in model.py.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
type Config struct {
	blockSize int
	vocabSize int
	nLayer    int
	nHead     int
	nEmbd     int
	bias      bool
}

// Params has one slice for each tensor; all slices point into one flat block of floats.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
type Params struct {
	tensors                                  [NumTensors][]float32
	wte, wpe, ln1w, ln1b, qkvw, qkvb         []float32
	attprojw, attprojb, ln2w, ln2b, fcw, fcb []float32
	fcprojw, fcprojb, lnfw, lnfb             []float32
}

// Acts are the activations that the forward pass keeps for the backward pass.
// A layer activation has all layers in one slice: (n_layer, B, T, ...).
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
type Acts struct {
	encoded, ln1, ln1Mean, ln1Rstd, qkv, atty, att, residual2 []float32
	ln2, ln2Mean, ln2Rstd, fch, fchGelu, residual3            []float32
	lnf, lnfMean, lnfRstd, logits, probs, losses              []float32
}

// GradActs are the gradient buffers of the backward pass; all layers use the same buffers.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
type GradActs struct {
	dres, dln, datty, dqkv, dfch, dfchGelu []float32
}

// GPT is the model with its parameters, gradients, AdamW state and buffers.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
//   - 2026-12-19 10:31: quantized matrices, Q1_0, SWAR decoders, var blocks
//   - 2026-12-22 22:23: KV cache for Generate
//   - 2026-12-28 00:30: the rows of each layer of the quantized tensors (qrows)
//   - 2026-12-28 08:30: back (Backward only after a Forward with targets)
//   - 2026-12-28 10:00: cleanup (Close stops the cleanup of the garbage collector)
//   - 2027-01-01 16:04: the KV caches of the rows 1.. of a batch (more), their layer rows (rows)
type GPT struct {
	cfg     Config
	sizes   [NumTensors]int
	workers Pool
	cleanup runtime.Cleanup
	mem     []float32
	grad    []float32
	m, v    []float32
	step    int
	p, g    Params
	acts    Acts
	grads   GradActs
	maxB    int
	maxT    int
	curB    int
	curT    int
	inputs  []int32
	targets []int32
	eval    bool
	back    bool
	quant   [NumTensors]*algo.QMatrix
	qrows   [NumTensors][]*algo.QMatrix
	kv      KVCache
	more    []KVCache
	rows    []CacheRows
}

// Buffer is one activation buffer and its size in floats.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
type Buffer struct {
	p *[]float32
	n int
}

// ActSizes are the sizes of the activations for a batch size B and a sequence length T.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
type ActSizes struct {
	btc, bt, layerBTC, layerBT, qkv, att, fch, logits, probs int
}

// BlockParams are the weights and biases of one block (or their gradients).
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
type BlockParams struct {
	ln1, attn, attnProj, ln2, fc, fcProj Affine
}

// LayerActs are the activations of one block for the current B and T.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
type LayerActs struct {
	ln1, qkv, atty, att, residual2, ln2, fch, fchGelu, residual3 []float32
	norm1, norm2                                                 NormSaved
}

// New makes a model with all parameters set to zero. It gives ErrInput for a size of cfg
// less than 1, or an n_embd that is not a multiple of n_head. Call Close when you do not
// need the model.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
//   - 2026-12-19 10:31: quantized matrices, Q1_0, SWAR decoders, var blocks
//   - 2026-12-28 08:30: an error for a wrong use, not a panic
//   - 2026-12-28 10:00: Close
func New(cfg Config) (*GPT, error) {
	return NewSized(cfg, TensorSizes(cfg))
}

// NewSized makes a model with float32 tensors of these sizes, set to zero (a quantized
// tensor has the size 0). It gives the error of CheckConfig. Call Close when you do not
// need the model; the garbage collector also stops the goroutines of a model that nobody
// uses, but later.
//
// Benchmark: BenchmarkNew.
//
// Revisions:
//   - 2026-12-19 10:31: initial creation
//   - 2026-12-19 21:41: a benchmark for each function, convention check
//   - 2026-12-28 08:30: an error for a wrong use, not a panic
//   - 2026-12-28 10:00: Close
func NewSized(cfg Config, sizes [NumTensors]int) (*GPT, error) {
	if err := CheckConfig(cfg); err != nil {
		return nil, err
	}

	total := 0
	for _, n := range sizes {
		total += n
	}

	m := new(GPT)
	m.cfg = cfg
	m.sizes = sizes
	m.workers = NewPool(runtime.NumCPU(), algo.AllKernels()[0])
	m.cleanup = runtime.AddCleanup(m, (*Team).Stop, m.workers.team)
	m.mem = make([]float32, total)
	m.p = NewParams(m.mem, m.sizes)

	return m, nil
}

// Close stops the goroutines of the model and frees its memory. After Close the model is
// as the zero GPT: each method that can fail gives ErrState. Close can be called more than
// one time; it always gives nil.
//
// Revisions:
//   - 2026-12-28 10:00: initial creation
func (m *GPT) Close() error {
	if m == nil || m.workers.team == nil {
		return nil
	}

	m.cleanup.Stop()
	m.workers.team.Stop()

	var closed GPT

	*m = closed

	return nil
}

// ParamCount gives the number of floats in all parameter tensors of a config.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func ParamCount(cfg Config) int {
	total := 0
	for _, n := range TensorSizes(cfg) {
		total += n
	}

	return total
}

// TensorSizes gives the number of floats in each tensor; the bias tensors are empty if
// cfg.Bias is false.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func TensorSizes(cfg Config) [NumTensors]int {
	vocab, block, layers, c := cfg.vocabSize, cfg.blockSize, cfg.nLayer, cfg.nEmbd
	lc, b := layers*c, 0

	if cfg.bias {
		b = 1
	}

	return [NumTensors]int{
		vocab * c,
		block * c,
		lc,
		b * lc,
		lc * QkvParts * c,
		b * lc * QkvParts,
		lc * c,
		b * lc,
		lc,
		b * lc,
		lc * MlpRatio * c,
		b * lc * MlpRatio,
		lc * MlpRatio * c,
		b * lc,
		c,
		b * c,
	}
}

// TensorSpecs gives the parameter tensors in the order of the memory and of the model
// files, with their weight decay (only the matrices, as configure_optimizers in model.py)
// and their start values (as _init_weights in model.py). A layer tensor has all layers in
// one tensor: (n_layer, ...).
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func TensorSpecs() [NumTensors]TensorSpec {
	return [NumTensors]TensorSpec{
		{"wte", true, InitNormal},
		{"wpe", true, InitNormal},
		{"ln_1.weight", false, InitOnes},
		{"ln_1.bias", false, InitZero},
		{"attn.c_attn.weight", true, InitNormal},
		{"attn.c_attn.bias", false, InitZero},
		{"attn.c_proj.weight", true, InitProj},
		{"attn.c_proj.bias", false, InitZero},
		{"ln_2.weight", false, InitOnes},
		{"ln_2.bias", false, InitZero},
		{"mlp.c_fc.weight", true, InitNormal},
		{"mlp.c_fc.bias", false, InitZero},
		{"mlp.c_proj.weight", true, InitProj},
		{"mlp.c_proj.bias", false, InitZero},
		{"ln_f.weight", false, InitOnes},
		{"ln_f.bias", false, InitZero},
	}
}

// TensorName gives the name of parameter tensor i, for example "attn.c_attn.weight"; ""
// for an i outside 0..NumTensors-1.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
//   - 2026-12-28 14:00: "" for an i outside the tensors
func TensorName(i int) string {
	if !ValidTensor(i) {
		return ""
	}

	return TensorSpecs()[i].name
}

// ValidTensor tells if i is the index of a parameter tensor: 0..NumTensors-1.
//
// Revisions:
//   - 2026-12-28 14:00: initial creation
func ValidTensor(i int) bool {
	return i >= 0 && i < NumTensors
}

// MemoryBytes estimates the memory for training: the parameters, the gradients, the
// AdamW state, the activations and the gradient buffers.
//
// No benchmark: a sum over the list of buffers, not over data.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
//   - 2026-12-19 10:31: quantized matrices, Q1_0, SWAR decoders, var blocks
//   - 2026-12-19 21:41: a benchmark for each function, convention check
func MemoryBytes(cfg Config, batch, seqLen int) int {
	var (
		s      = SizesOf(cfg, batch, seqLen)
		floats = ParamCopies * ParamCount(cfg)
	)

	for _, b := range new(Acts).Buffers(s) {
		floats += b.n
	}

	for _, b := range new(GradActs).Buffers(s.btc) {
		floats += b.n
	}

	return BytesPerFloat * floats
}

// EvalMemoryBytes estimates the memory for evaluation and sampling (eval mode): the
// parameters and the activations of one block.
//
// No benchmark: a sum over the list of buffers, not over data.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
//   - 2026-12-19 21:41: a benchmark for each function, convention check
func EvalMemoryBytes(cfg Config, batch, seqLen int) int {
	floats := ParamCount(cfg)

	for _, b := range new(Acts).Buffers(EvalSizesOf(cfg, batch, seqLen)) {
		floats += b.n
	}

	return BytesPerFloat * floats
}

// NumParams counts the parameters without the position embedding, as get_num_params
// in model.py; the weights of the quantized tensors count too.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
//   - 2026-12-19 10:31: quantized matrices, Q1_0, SWAR decoders, var blocks
func (m *GPT) NumParams() int {
	return len(m.mem) - m.sizes[1] + QuantParams(m)
}

// SetThreads sets the number of goroutines of the kernels; a value less than 1 means one
// goroutine for each CPU. On a closed model (or the zero GPT) it does nothing.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
//   - 2026-12-28 10:00: nothing on a closed model (no Team)
func (m *GPT) SetThreads(n int) {
	if m.workers.team == nil {
		return
	}

	if n < 1 {
		n = runtime.NumCPU()
	}

	if n != m.workers.threads {
		m.workers.threads = n
		m.workers.team.Resize(n - 1)
	}
}

// Threads gives the number of goroutines of the kernels.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func (m *GPT) Threads() int {
	return m.workers.threads
}

// InitWeights sets random start values, as _init_weights in model.py.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
//   - 2026-12-19 10:31: quantized matrices, Q1_0, SWAR decoders, var blocks
func (m *GPT) InitWeights(seed uint64) {
	var (
		rng     = rand.New(rand.NewPCG(seed, seed))
		projStd = InitStd / math.Sqrt(ResidualPaths*float64(m.cfg.nLayer))
	)

	specs := TensorSpecs()

	for i, t := range m.p.tensors {
		switch specs[i].init {
		case InitOnes:
			for j := range t {
				t[j] = 1
			}
		case InitNormal:
			for j := range t {
				t[j] = float32(rng.NormFloat64() * InitStd)
			}
		case InitProj:
			for j := range t {
				t[j] = float32(rng.NormFloat64() * projStd)
			}
		case InitZero:
			clear(t)
		}
	}
}

// Logits gives the logits buffer of the last Forward call: (B, T, V) with targets, (B, V)
// without targets. Backward writes the logits gradient into the same buffer. In eval mode
// with targets the buffer holds no logits: the loss (EvalLoss) uses it as scratch. The
// buffer is the model's own, not a copy: the next Forward, ForwardCached or Generate writes
// into it or makes a new one, and Quantize and Close drop it; copy the values to keep them.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
//   - 2026-12-24 07:15: no logits in eval mode with targets (RowLoss writes into them)
//   - 2026-12-28 14:00: how long the buffer is valid
func (m *GPT) Logits() []float32 {
	return m.acts.logits
}

// Losses gives the loss of each position of the last Forward call with targets: B*T values,
// one row of the batch after the other. As Logits, the buffer is valid until the next
// Forward, ForwardCached, Generate, Quantize or Close.
//
// Revisions:
//   - 2026-12-18 17:32: initial creation
//   - 2026-12-28 14:00: how long the buffer is valid
func (m *GPT) Losses() []float32 {
	return m.acts.losses[:m.curB*m.curT]
}

// Forward runs the model on inputs (B, T). With targets it calculates the logits of all
// positions and returns the mean loss. Without targets it calculates only the logits of
// the last position of each row, into Logits()[b*V : (b+1)*V], and returns 0. It gives
// ErrInput for a wrong shape (CheckShape), less than B*T inputs or targets, or an id that
// is not a token of the vocabulary; ErrState for a model without weights.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
//   - 2026-12-19 10:31: quantized matrices, Q1_0, SWAR decoders, var blocks
//   - 2026-12-22 22:23: KV cache for Generate
//   - 2026-12-28 08:30: an error for a wrong use, not a panic
func (m *GPT) Forward(inputs, targets []int32, batch, seqLen int) (float32, error) {
	if err := CheckForward(m, inputs, targets, [2]int{batch, seqLen}); err != nil {
		return 0, err
	}

	Prepare(m, inputs, batch, seqLen)
	RunBlocks(m, inputs, 0)

	m.back = targets != nil && !m.eval

	switch {
	case targets == nil:
		LastLogits(m)

		return 0, nil
	case m.eval:
		return EvalLoss(m, targets), nil
	}

	return Loss(m, targets), nil
}

// CheckForward gives the error of Forward for the inputs and the targets of the shape
// (batch, seqLen) in shape, or nil.
//
// Revisions:
//   - 2026-12-28 08:30: initial creation
func CheckForward(m *GPT, inputs, targets []int32, shape [2]int) error {
	if err := CheckModel(m); err != nil {
		return err
	}

	if err := CheckShape(m, shape[0], shape[1]); err != nil {
		return err
	}

	n := shape[0] * shape[1]
	if err := CheckTokens(m, inputs, n); err != nil {
		return fmt.Errorf("inputs: %w", err)
	}

	if targets == nil {
		return nil
	}

	if err := CheckTokens(m, targets, n); err != nil {
		return fmt.Errorf("targets: %w", err)
	}

	return nil
}

// RunBlocks runs the embedding (the first position is start), all blocks and ln_f on the
// inputs of the current batch (Prepare).
//
// Benchmark: BenchmarkForward.
//
// Revisions:
//   - 2026-12-22 22:23: initial creation
func RunBlocks(m *GPT, inputs []int32, start int) {
	bt, c := m.curB*m.curT, m.cfg.nEmbd

	emb := Embedding{wte: m.p.wte, wpe: m.p.wpe, q: m.quant[TensorWte], start: start}
	DimsOf(m).EncoderForward(m.acts.encoded, emb, inputs)

	for l := range m.cfg.nLayer {
		BlockForward(m, l)
	}

	lnf := m.acts.lnf[:bt*c]
	RowShape(m, bt, c).LayernormForward(lnf, FinalNorm(m), NewAffine(m.p.lnfw, m.p.lnfb))
}

// Eval switches the model to eval mode, as model.eval() in PyTorch: the forward pass
// keeps the activations of one block only and calculates the loss in parts of max(B, T)
// rows, without probabilities. This needs much less memory; Backward is not possible.
// After a Forward call with targets, Logits() has the logits of the last part only.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func (m *GPT) Eval() {
	if !m.eval {
		m.eval = true
		FreeActs(m)
	}
}

// Train switches the model back to train mode (the default), as model.train().
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func (m *GPT) Train() {
	if m.eval {
		m.eval = false
		FreeActs(m)
	}
}

// FreeActs removes the activation and gradient buffers and the KV cache (it keeps the kind
// of the cache that Apply set); the next Forward call makes them again for the mode of the
// model.
//
// No benchmark: frees the buffers (one time for each change of mode).
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
//   - 2026-12-19 21:41: a benchmark for each function, convention check
//   - 2026-12-22 22:23: KV cache for Generate
//   - 2026-12-28 00:30: keep the kind of the KV cache (q8, from Apply)
//   - 2027-01-01 16:04: the caches of a batch; keep the count of resets (PromptCache)
//   - 2027-01-01 19:58: keep f32 (WithCacheF32)
//   - 2027-01-01 21:03: keep the kind of the cache (kind)
func FreeActs(m *GPT) {
	for _, b := range m.acts.Buffers(SizesOf(m.cfg, 0, 0)) {
		*b.p = nil
	}

	for _, b := range m.grads.Buffers(0) {
		*b.p = nil
	}

	m.maxB, m.maxT = 0, 0

	var (
		none   KVCache
		kind   = m.kv.kind
		resets = m.kv.resets
	)

	m.kv = none
	m.kv.kind, m.kv.resets = kind, resets+1
	m.more, m.rows = nil, nil
	m.back = false
}

// ZeroGrad sets all parameter gradients to zero; it makes the gradient memory at the
// first call. It gives ErrQuantized for a quantized model, ErrState for a model without
// weights.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
//   - 2026-12-19 10:31: quantized matrices, Q1_0, SWAR decoders, var blocks
//   - 2026-12-28 08:30: an error for a wrong use, not a panic
func (m *GPT) ZeroGrad() error {
	if err := CheckModel(m); err != nil {
		return err
	}

	if err := CheckTrain(m, "ZeroGrad"); err != nil {
		return err
	}

	ClearGrads(m)

	return nil
}

// ClearGrads is ZeroGrad without the checks, for a float32 model.
//
// Revisions:
//   - 2026-12-28 08:30: initial creation (from ZeroGrad)
func ClearGrads(m *GPT) {
	if m.grad == nil {
		m.grad = make([]float32, len(m.mem))
		m.g = NewParams(m.grad, m.sizes)
	}

	m.workers.Zeroed(m.grad)
}

// Backward adds the gradients of (scale * the sum of the losses of the last Forward call)
// to the parameter gradients. Use scale = 1 / (B * T * gradient_accumulation_steps). It
// gives ErrState if the last forward pass was not a Forward with targets in train mode
// (Train), ErrQuantized for a quantized model.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
//   - 2026-12-19 10:31: quantized matrices, Q1_0, SWAR decoders, var blocks
//   - 2026-12-28 08:30: an error for a wrong use, not a panic
func (m *GPT) Backward(scale float32) error {
	if err := CheckModel(m); err != nil {
		return err
	}

	if err := CheckTrain(m, "Backward"); err != nil {
		return err
	}

	if !m.back {
		return fmt.Errorf("%w: Backward needs a Forward with targets in train mode first",
			ErrState)
	}

	EnsureGrads(m)
	bt, c, vocab := m.curB*m.curT, m.cfg.nEmbd, m.cfg.vocabSize
	gr := &m.grads

	// the loss and the lm_head (the same matrix as wte)
	dlogits := m.acts.logits[:bt*vocab]
	RowShape(m, bt, vocab).CrossEntropyBackward(dlogits, m.acts.probs, m.targets, scale)

	var (
		dln        = gr.dln[:bt*c]
		lmHead     = Matmul(m, bt, c, vocab)
		lmHeadGrad = NewAffine(m.g.wte, nil)
	)
	lmHead.Backward(GradIO{dln, dlogits}, lmHeadGrad, m.acts.lnf[:bt*c], m.p.wte)

	// ln_f; dres is the gradient of the residual stream
	dres := m.workers.Zeroed(gr.dres[:bt*c])
	lnfGrad, lnf := NewAffine(m.g.lnfw, m.g.lnfb), NewAffine(m.p.lnfw, m.p.lnfb)
	RowShape(m, bt, c).LayernormBackward(GradIO{dres, dln}, lnfGrad, lnf, FinalNorm(m))

	for l := m.cfg.nLayer - 1; l >= 0; l-- {
		BlockBackward(m, l, dres)
	}

	DimsOf(m).EncoderBackward(m.g.wte, m.g.wpe, dres, m.inputs)

	return nil
}

// ClipGradNorm scales the gradients down if their total norm is more than maxNorm, as
// clip_grad_norm_ in PyTorch. It returns the norm before the clip.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
//   - 2026-12-19 10:31: quantized matrices, Q1_0, SWAR decoders, var blocks
func (m *GPT) ClipGradNorm(maxNorm float64) float64 {
	var (
		g      = m.grad
		blocks = (len(g) + NormBlock - 1) / NormBlock
		sums   = make([]float64, blocks)
	)

	// a sum for each fixed block, then the blocks in order: the same result for each
	// thread count
	m.workers.ParallelFor(blocks, func(s, e int) {
		for b := s; b < e; b++ {
			var sum float64
			for _, v := range g[b*NormBlock : min((b+1)*NormBlock, len(g))] {
				sum += float64(v) * float64(v)
			}

			sums[b] = sum
		}
	})

	var sum float64
	for _, v := range sums {
		sum += v
	}

	norm := math.Sqrt(sum)

	coef := maxNorm / (norm + ClipEps)
	if coef < 1 {
		c := float32(coef)

		m.workers.ParallelFor(len(g), func(s, e int) {
			for i := s; i < e; i++ {
				g[i] *= c
			}
		})
	}

	return norm
}

// Update does one AdamW step, as torch.optim.AdamW. The weight decay applies only to
// the matrices. It gives ErrState before the first ZeroGrad (no gradients), ErrQuantized
// for a quantized model.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
//   - 2026-12-19 10:31: quantized matrices, Q1_0, SWAR decoders, var blocks
//   - 2026-12-28 08:30: an error for a wrong use, not a panic
func (m *GPT) Update(opt AdamW) error {
	if err := CheckModel(m); err != nil {
		return err
	}

	if err := CheckTrain(m, "Update"); err != nil {
		return err
	}

	if m.grad == nil {
		return fmt.Errorf("%w: Update needs the gradients: ZeroGrad and Backward first",
			ErrState)
	}

	if m.m == nil {
		m.m = make([]float32, len(m.mem))
		m.v = make([]float32, len(m.mem))
	}

	m.step++

	var args algo.AdamArgs

	args.SetBetas(opt.beta1, opt.beta2, AdamEps, m.step)

	var (
		specs = TensorSpecs()
		off   = 0
	)

	for i, n := range m.sizes {
		wd := 0.0
		if specs[i].decay {
			wd = opt.weightDecay
		}

		args.SetRate(opt.lr, wd)

		end := off + n
		args.SetTensors(m.mem[off:end], m.grad[off:end], m.m[off:end], m.v[off:end])
		m.workers.AdamW(&args)

		off = end
	}

	return nil
}

// CropBlockSize gives a copy of the model with a shorter context: it keeps only the
// first rows of wpe, as crop_block_size in model.py. It gives ErrInput for a blockSize
// less than 1 or more than the block_size of m. The copy has its own goroutines: Close it
// as well as m.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
//   - 2026-12-19 10:31: quantized matrices, Q1_0, SWAR decoders, var blocks
//   - 2026-12-22 21:28: wte in Q8_0 for Q4_0 and Q1_0, and an own Team for CropBlockSize
//   - 2026-12-28 08:30: an error for a wrong use, not a panic
//   - 2026-12-28 10:00: Close
func (m *GPT) CropBlockSize(blockSize int) (*GPT, error) {
	if err := CheckModel(m); err != nil {
		return nil, err
	}

	if blockSize < 1 || blockSize > m.cfg.blockSize {
		return nil, fmt.Errorf(
			"%w: block_size %d: it must be 1 to %d",
			ErrInput,
			blockSize,
			m.cfg.blockSize,
		)
	}

	cfg := m.cfg
	cfg.blockSize = blockSize

	out, err := NewQuantized(cfg, m.quant)
	if err != nil {
		return nil, err
	}

	out.SetThreads(m.workers.threads)
	out.workers.kern, out.workers.intDot = m.workers.kern, m.workers.intDot

	for i := range m.p.tensors {
		copy(out.p.tensors[i], m.p.tensors[i])
	}

	return out, nil
}

// AllocActs makes the activation buffers for a batch size and a maximum sequence length.
//
// No benchmark: makes the buffers (one time for each shape of the batch).
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
//   - 2026-12-19 21:41: a benchmark for each function, convention check
func AllocActs(m *GPT, batch, seqLen int) {
	for _, b := range m.acts.Buffers(ActSizesOf(m, batch, seqLen)) {
		*b.p = make([]float32, b.n)
	}

	m.grads.dres = nil // EnsureGrads makes the gradient buffers again, at the new size
	m.maxB, m.maxT = batch, seqLen
	m.inputs = make([]int32, batch*seqLen)
	m.targets = make([]int32, batch*seqLen)
}

// Prepare checks the shape of a forward pass, makes larger buffers if necessary and keeps
// a copy of the inputs for the backward pass. A longer sequence makes buffers for at
// least twice the earlier length (at most block_size): a sequence that grows by one
// token for each call then makes new buffers only a few times.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
//   - 2026-12-22 21:03: less RAM for sample, and the RAM in the --int8 table
func Prepare(m *GPT, inputs []int32, batch, seqLen int) {
	if seqLen > m.cfg.blockSize {
		panic(fmt.Sprintf("sequence length %d is more than block_size %d: the caller "+
			"checks the shape (CheckShape)", seqLen, m.cfg.blockSize))
	}

	t := m.maxT
	if seqLen > t {
		t = max(seqLen, min(ActGrowth*t, m.cfg.blockSize))
	}

	if batch > m.maxB || t > m.maxT {
		AllocActs(m, max(batch, m.maxB), t)
	}

	m.curB, m.curT = batch, seqLen
	copy(m.inputs, inputs[:batch*seqLen])
}

// DimsOf gives the shape of the current batch.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func DimsOf(m *GPT) Dims {
	return Dims{pool: m.workers, b: m.curB, t: m.curT, c: m.cfg.nEmbd, nh: m.cfg.nHead}
}

// Matmul gives the shape of a matmul with the goroutines of the model.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func Matmul(m *GPT, n, c, oc int) MatmulDims {
	return MatmulDims{pool: m.workers, n: n, c: c, oc: oc}
}

// RowShape gives the shape of a matrix with n rows of c values, with the goroutines of
// the model.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func RowShape(m *GPT, n, c int) Rows {
	return Rows{pool: m.workers, n: n, c: c}
}

// FinalNorm gives the input and the statistics of ln_f for the current batch.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func FinalNorm(m *GPT) NormSaved {
	bt, c, layers := m.curB*m.curT, m.cfg.nEmbd, m.cfg.nLayer

	return NormSaved{
		inp:  RowOf(m.acts.residual3, KeptLayer(m, layers-1), bt*c),
		mean: m.acts.lnfMean[:bt],
		rstd: m.acts.lnfRstd[:bt],
	}
}

// Layer gives the activations of block l for the current batch.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
//   - 2026-12-19 10:31: quantized matrices, Q1_0, SWAR decoders, var blocks
func Layer(m *GPT, l int) LayerActs {
	a, d := &m.acts, DimsOf(m)
	bt, c := d.b*d.t, d.c
	btc := bt * c

	resid := a.encoded[:btc]
	if l > 0 {
		resid = RowOf(a.residual3, KeptLayer(m, l-1), btc)
	}

	var (
		k  = KeptLayer(m, l)
		la = LayerActs{
			ln1:       RowOf(a.ln1, k, btc),
			qkv:       RowOf(a.qkv, k, QkvParts*btc),
			atty:      RowOf(a.atty, k, btc),
			att:       RowOf(a.att, k, d.b*d.nh*d.t*d.t),
			residual2: RowOf(a.residual2, k, btc),
			ln2:       RowOf(a.ln2, k, btc),
			fch:       RowOf(a.fch, k, MlpRatio*btc),
			fchGelu:   RowOf(a.fchGelu, k, MlpRatio*btc),
			residual3: RowOf(a.residual3, k, btc),
			norm1: NormSaved{
				inp:  resid,
				mean: RowOf(a.ln1Mean, k, bt),
				rstd: RowOf(a.ln1Rstd, k, bt),
			},
			norm2: NormSaved{
				inp:  RowOf(a.residual2, k, btc),
				mean: RowOf(a.ln2Mean, k, bt),
				rstd: RowOf(a.ln2Rstd, k, bt),
			},
		}
	)

	return la
}

// BlockForward runs block l:
// residual2 = x + c_proj(attention(c_attn(ln_1(x)))),
// residual3 = residual2 + c_proj(gelu(c_fc(ln_2(residual2)))).
// The attention uses the KV cache in ForwardCached (Attend).
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
//   - 2026-12-19 10:31: quantized matrices, Q1_0, SWAR decoders, var blocks
//   - 2026-12-22 22:23: KV cache for Generate
//   - 2026-12-23 19:48: GELU and the Q8 blocks of c_proj in the parts of c_fc
func BlockForward(m *GPT, l int) {
	d, la, bp := DimsOf(m), Layer(m, l), LayerParams(m, l)
	bt, c := d.b*d.t, d.c

	RowShape(m, bt, c).LayernormForward(la.ln1, la.norm1, bp.ln1)
	Matmul(m, bt, c, QkvParts*c).Forward(la.qkv, la.ln1, bp.attn)
	Attend(m, l, la)
	Matmul(m, bt, c, c).ForwardAdd(la.residual2, la.atty, la.norm1.inp, bp.attnProj)

	RowShape(m, bt, c).LayernormForward(la.ln2, la.norm2, bp.ln2)
	Matmul(m, bt, c, MlpRatio*c).ForwardGelu(la.fch, la.fchGelu, la.ln2, bp.fc)
	Matmul(m, bt, MlpRatio*c, c).ForwardAdd(la.residual3, la.fchGelu, la.residual2, bp.fcProj)
}

// LastLogits calculates the logits of the last position of each row. With one position in
// each row (the next token of a batch) the rows are one after the other: one matrix product
// reads the weights of the output layer one time for all rows.
//
// Benchmark: BenchmarkForward, BenchmarkForwardRows.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
//   - 2026-12-19 10:31: quantized matrices, Q1_0, SWAR decoders, var blocks
//   - 2026-12-19 21:41: a benchmark for each function, convention check
//   - 2027-01-01 16:04: one product for a batch of one position
func LastLogits(m *GPT) {
	c, vocab := m.cfg.nEmbd, m.cfg.vocabSize

	if m.curT == 1 {
		var (
			rows = m.curB
			out  = m.acts.logits[:rows*vocab]
		)

		Matmul(m, rows, c, vocab).Forward(out, m.acts.lnf[:rows*c], LmHead(m))

		return
	}

	for b := range m.curB {
		var (
			row = RowOf(m.acts.lnf, b*m.curT+m.curT-1, c)
			out = RowOf(m.acts.logits, b, vocab)
		)
		Matmul(m, 1, c, vocab).Forward(out, row, LmHead(m))
	}
}

// Loss calculates the logits of all positions and returns the mean loss.
//
// Benchmark: BenchmarkForward.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
//   - 2026-12-19 10:31: quantized matrices, Q1_0, SWAR decoders, var blocks
//   - 2026-12-19 21:41: a benchmark for each function, convention check
func Loss(m *GPT, targets []int32) float32 {
	bt, c, vocab := m.curB*m.curT, m.cfg.nEmbd, m.cfg.vocabSize
	copy(m.targets, targets[:bt])

	var (
		logits = m.acts.logits[:bt*vocab]
		lmHead = LmHead(m)
	)
	Matmul(m, bt, c, vocab).Forward(logits, m.acts.lnf[:bt*c], lmHead)
	RowShape(m, bt, vocab).CrossEntropyForward(m.acts.probs, m.acts.losses, logits, targets)

	var sum float64
	for _, v := range m.acts.losses[:bt] {
		sum += float64(v)
	}

	return float32(sum / float64(bt))
}

// EvalLoss calculates the logits and the losses in parts of rows, as many as the logits
// buffer holds, and returns the mean loss (eval mode).
//
// Benchmark: BenchmarkForward.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
//   - 2026-12-19 10:31: quantized matrices, Q1_0, SWAR decoders, var blocks
//   - 2026-12-19 21:41: a benchmark for each function, convention check
func EvalLoss(m *GPT, targets []int32) float32 {
	bt, c, vocab := m.curB*m.curT, m.cfg.nEmbd, m.cfg.vocabSize

	var (
		lmHead = LmHead(m)
		part   = len(m.acts.logits) / vocab
	)

	for s := 0; s < bt; s += part {
		var (
			n      = min(part, bt-s)
			logits = m.acts.logits[:n*vocab]
		)
		Matmul(m, n, c, vocab).Forward(logits, m.acts.lnf[s*c:(s+n)*c], lmHead)
		RowShape(
			m,
			n,
			vocab,
		).CrossEntropyLoss(m.acts.losses[s:s+n], logits, targets[s:s+n])
	}

	var sum float64
	for _, v := range m.acts.losses[:bt] {
		sum += float64(v)
	}

	return float32(sum / float64(bt))
}

// EnsureGrads makes the parameter gradients and the gradient buffers if they do not exist.
//
// No benchmark: makes the gradient buffers (one time for each model).
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
//   - 2026-12-19 21:41: a benchmark for each function, convention check
//   - 2026-12-28 08:30: ClearGrads (Backward checks the model first)
func EnsureGrads(m *GPT) {
	if m.grad == nil {
		ClearGrads(m)
	}

	if m.grads.dres == nil {
		for _, b := range m.grads.Buffers(m.maxB * m.maxT * m.cfg.nEmbd) {
			*b.p = make([]float32, b.n)
		}
	}
}

// BlockBackward goes back through block l; dres is the gradient of the residual stream.
// It comes in as the gradient of residual3 and goes out as the gradient of the input.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func BlockBackward(m *GPT, l int, dres []float32) {
	d, la := DimsOf(m), Layer(m, l)
	bp, bg := m.p.Block(l, d.c), m.g.Block(l, d.c)
	bt, c, gr := d.b*d.t, d.c, &m.grads

	// residual3 = residual2 + c_proj(gelu(c_fc(ln_2(residual2)))); the products and the
	// GELU write their gradients (no zeroed buffers)
	dfchGelu := gr.dfchGelu[:bt*MlpRatio*c]
	Matmul(m, bt, MlpRatio*c, c).Backward(GradIO{dfchGelu, dres}, bg.fcProj, la.fchGelu,
		bp.fcProj.weight)
	dfch := gr.dfch[:bt*MlpRatio*c]
	m.workers.GeluBackward(dfch, la.fch, dfchGelu)

	dln := gr.dln[:bt*c]
	Matmul(m, bt, c, MlpRatio*c).Backward(GradIO{dln, dfch}, bg.fc, la.ln2, bp.fc.weight)
	RowShape(m, bt, c).LayernormBackward(GradIO{dres, dln}, bg.ln2, bp.ln2, la.norm2)

	// residual2 = x + c_proj(attention(c_attn(ln_1(x))))
	datty := gr.datty[:bt*c]
	Matmul(m, bt, c, c).Backward(GradIO{datty, dres}, bg.attnProj, la.atty,
		bp.attnProj.weight)
	dqkv := gr.dqkv[:bt*QkvParts*c]
	d.AttentionBackward(GradIO{dqkv, datty}, la.qkv, la.att)
	Matmul(m, bt, c, QkvParts*c).Backward(GradIO{dln, dqkv}, bg.attn, la.ln1,
		bp.attn.weight)
	RowShape(m, bt, c).LayernormBackward(GradIO{dres, dln}, bg.ln1, bp.ln1, la.norm1)
}

// NewParams cuts the flat block mem into the tensors.
//
// Benchmark: BenchmarkNew.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
//   - 2026-12-19 21:41: a benchmark for each function, convention check
func NewParams(mem []float32, sizes [NumTensors]int) Params {
	var p Params

	off := 0
	for i, n := range sizes {
		p.tensors[i] = mem[off : off+n : off+n]
		off += n
	}

	t := p.tensors
	p.wte, p.wpe, p.ln1w, p.ln1b = t[0], t[1], t[2], t[3]
	p.qkvw, p.qkvb, p.attprojw, p.attprojb = t[4], t[5], t[6], t[7]
	p.ln2w, p.ln2b, p.fcw, p.fcb = t[8], t[9], t[10], t[11]
	p.fcprojw, p.fcprojb, p.lnfw, p.lnfb = t[12], t[13], t[14], t[15]

	return p
}

// Block gives the weights and biases of block l (c is n_embd).
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
//   - 2026-12-19 10:31: quantized matrices, Q1_0, SWAR decoders, var blocks
func (p *Params) Block(l, c int) BlockParams {
	return BlockParams{
		ln1: NewAffine(LayerSlice(p.ln1w, l, c), LayerSlice(p.ln1b, l, c)),
		attn: NewAffine(
			LayerSlice(p.qkvw, l, QkvParts*c*c),
			LayerSlice(p.qkvb, l, QkvParts*c),
		),
		attnProj: NewAffine(LayerSlice(p.attprojw, l, c*c), LayerSlice(p.attprojb, l, c)),
		ln2:      NewAffine(LayerSlice(p.ln2w, l, c), LayerSlice(p.ln2b, l, c)),
		fc: NewAffine(
			LayerSlice(p.fcw, l, MlpRatio*c*c),
			LayerSlice(p.fcb, l, MlpRatio*c),
		),
		fcProj: NewAffine(
			LayerSlice(p.fcprojw, l, MlpRatio*c*c),
			LayerSlice(p.fcprojb, l, c),
		),
	}
}

// Buffers lists the activation buffers with their sizes.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func (a *Acts) Buffers(s ActSizes) []Buffer {
	return []Buffer{
		{&a.encoded, s.btc},
		{&a.ln1, s.layerBTC},
		{&a.ln1Mean, s.layerBT},
		{&a.ln1Rstd, s.layerBT},
		{&a.qkv, s.qkv},
		{&a.atty, s.layerBTC},
		{&a.att, s.att},
		{&a.residual2, s.layerBTC},
		{&a.ln2, s.layerBTC},
		{&a.ln2Mean, s.layerBT},
		{&a.ln2Rstd, s.layerBT},
		{&a.fch, s.fch},
		{&a.fchGelu, s.fch},
		{&a.residual3, s.layerBTC},
		{&a.lnf, s.btc},
		{&a.lnfMean, s.bt},
		{&a.lnfRstd, s.bt},
		{&a.logits, s.logits},
		{&a.probs, s.probs},
		{&a.losses, s.bt},
	}
}

// Buffers lists the gradient buffers with their sizes; btc is B * T * n_embd.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func (g *GradActs) Buffers(btc int) []Buffer {
	return []Buffer{
		{&g.dres, btc},
		{&g.dln, btc},
		{&g.datty, btc},
		{&g.dqkv, QkvParts * btc},
		{&g.dfch, MlpRatio * btc},
		{&g.dfchGelu, MlpRatio * btc},
	}
}

// SizesOf gives the sizes of the activation buffers for a batch size and a sequence length.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
//   - 2026-12-19 10:31: quantized matrices, Q1_0, SWAR decoders, var blocks
func SizesOf(cfg Config, batch, seqLen int) ActSizes {
	var (
		bt  = batch * seqLen
		btc = bt * cfg.nEmbd
	)

	return ActSizes{
		btc:      btc,
		bt:       bt,
		layerBTC: cfg.nLayer * btc,
		layerBT:  cfg.nLayer * bt,
		qkv:      cfg.nLayer * QkvParts * btc,
		att:      cfg.nLayer * batch * cfg.nHead * seqLen * seqLen,
		fch:      cfg.nLayer * MlpRatio * btc,
		logits:   bt * cfg.vocabSize,
		probs:    bt * cfg.vocabSize,
	}
}

// EvalSizesOf gives the sizes of the activation buffers in eval mode: one block of
// activations for all blocks, logits for max(B, T) rows, and no probabilities.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
//   - 2026-12-19 10:31: quantized matrices, Q1_0, SWAR decoders, var blocks
func EvalSizesOf(cfg Config, batch, seqLen int) ActSizes {
	var (
		s = SizesOf(cfg, batch, seqLen)
		l = cfg.nLayer
	)

	s.layerBTC /= l
	s.layerBT /= l
	s.qkv /= l
	s.att /= l
	s.fch /= l
	s.logits = max(batch, seqLen) * cfg.vocabSize
	s.probs = 0

	return s
}

// ActSizesOf gives the buffer sizes of the mode of the model (train or eval).
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func ActSizesOf(m *GPT, batch, seqLen int) ActSizes {
	if m.eval {
		return EvalSizesOf(m.cfg, batch, seqLen)
	}

	return SizesOf(m.cfg, batch, seqLen)
}

// KeptLayer gives the buffer index of block l: l in train mode, 0 in eval mode (all
// blocks use the same buffers).
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func KeptLayer(m *GPT, l int) int {
	if m.eval {
		return 0
	}

	return l
}

// LayerSlice gives the part of an all-layers tensor that belongs to layer l; an empty
// tensor gives nil.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func LayerSlice(t []float32, l, n int) []float32 {
	if len(t) == 0 {
		return nil
	}

	return RowOf(t, l, n)
}
