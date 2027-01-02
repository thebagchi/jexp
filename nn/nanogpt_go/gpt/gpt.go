package gpt

import (
	"math/rand/v2"

	"github.com/thebagchi/jexp/nn/nanogpt_go/gpt/internal"
	"github.com/thebagchi/jexp/nn/nanogpt_go/simd/algo"
)

// GPT is a model: the parameters, the activations and the optimizer state. It has its own
// goroutines: call Close when you do not need the model.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
//   - 2026-12-28 10:00: Close
type GPT = internal.GPT

// Config is the size of a model, as GPTConfig in model.py.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
type Config = internal.Config

// Info is the training state that a model file keeps next to the weights.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
type Info = internal.Info

// Exec is the number of goroutines and the kernel set of a model.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
type Exec = internal.Exec

// LoadOptions are the settings of LoadWith.
//
// Revisions:
//   - 2026-12-21 21:29: initial creation
type LoadOptions = internal.LoadOptions

// AdamW are the settings of one step of the optimizer, GPT.Update.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
type AdamW = internal.AdamW

// GenerateOptions are the settings of Generate.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
type GenerateOptions = internal.GenerateOptions

// NumTensors is the number of parameter tensors.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
const (
	NumTensors = internal.NumTensors
)

// The errors of Load, Save and Apply; ErrQuantized for an operation that a quantized
// model cannot do (Save, Backward, Update) or a quantized tensor that does not fit;
// ErrInput for a wrong argument (a size, a token id, an option); ErrState for a call in a
// wrong state or order (Backward without a Forward with targets, ForwardCached without
// ResetCache, a model that New or Load did not make); ErrStopped for Generate after the
// stop channel of GenerateOptions.WithStop is closed; ErrToken for Generate when the
// function of GenerateOptions.WithToken fails or panics (it wraps the error of the function),
// and for GenerateSamples also when its done function fails or panics.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
//   - 2026-12-19 10:31: quantized matrices, Q1_0, SWAR decoders, var blocks
//   - 2026-12-28 08:30: ErrInput, ErrState
//   - 2026-12-28 12:00: ErrStopped
//   - 2027-01-01 09:13: ErrToken
//   - 2027-01-01 09:36: ErrToken for GenerateSamples
var (
	ErrModelFile   = internal.ErrModelFile
	ErrHeaderValue = internal.ErrHeaderValue
	ErrKernels     = algo.ErrKernels
	ErrQuantized   = internal.ErrQuantized
	ErrInput       = internal.ErrInput
	ErrState       = internal.ErrState
	ErrStopped     = internal.ErrStopped
	ErrToken       = internal.ErrToken
)

// The indices of the matrix tensors that can be quantized (see TensorName).
//
// Revisions:
//   - 2026-12-19 10:31: initial creation
const (
	TensorWte      = internal.TensorWte
	TensorQkvW     = internal.TensorQkvW
	TensorAttProjW = internal.TensorAttProjW
	TensorFcW      = internal.TensorFcW
	TensorFcProjW  = internal.TensorFcProjW
)

// New makes a model with all parameters set to zero. It gives ErrInput for a size of cfg
// less than 1, or an n_embd that is not a multiple of n_head.
//
// Example:
//
//	model, err := gpt.New(gpt.NewConfig(256, 65).WithLayers(6, 6, 384))
//	if err != nil {
//		return err
//	}
//
//	defer model.Close()
//
//	model.InitWeights(1337)
//	fmt.Println(model.NumParams(), "parameters")
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
//   - 2026-12-28 08:30: an error for a wrong config, not a panic
//   - 2026-12-28 10:00: Close in the example
func New(cfg Config) (*GPT, error) {
	return internal.New(cfg)
}

// Load reads a model file.
//
// Example:
//
//	model, info, err := gpt.Load("out-gpt2/ckpt.bin")
//	if err != nil {
//		return err
//	}
//
//	defer model.Close()
//
//	fmt.Println(info.Dataset(), model.Config().VocabSize())
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
//   - 2026-12-28 10:00: Close in the example
func Load(path string) (*GPT, Info, error) {
	return internal.Load(path)
}

// NewLoadOptions gives the settings of LoadWith to read a file as Load. WithExec sets the
// goroutines and the kernel set; WithoutOptimizer leaves out the AdamW state, which has twice the
// size of the parameters.
//
// Example:
//
//	opt := gpt.NewLoadOptions("out/ckpt.bin").
//		WithExec(gpt.NewExec().WithThreads(4)).
//		WithoutOptimizer()
//
//	model, info, err := gpt.LoadWith(opt)
//	if err != nil {
//		return err
//	}
//
//	defer model.Close()
//
//	fmt.Println(model.Threads(), info.HasOptimizer()) // 4 false
//
// Revisions:
//   - 2026-12-21 21:29: initial creation
//   - 2026-12-28 10:00: Close in the example
func NewLoadOptions(path string) LoadOptions {
	return internal.NewLoadOptions(path)
}

// LoadWith reads a model file with the settings opt. It also applies the goroutines and the
// kernel set of opt to the model.
//
// Example:
//
//	opt := gpt.NewLoadOptions("out/ckpt.bin").WithoutOptimizer()
//
//	model, _, err := gpt.LoadWith(opt)
//	if err != nil {
//		return err
//	}
//
//	defer model.Close()
//
//	model.Eval()
//
// Revisions:
//   - 2026-12-21 21:29: initial creation
//   - 2026-12-28 10:00: Close in the example
func LoadWith(opt LoadOptions) (*GPT, Info, error) {
	return internal.LoadWith(opt)
}

// NewConfig gives the size of a model with the block size and the vocabulary size; the
// other values come from WithLayers and WithBias.
//
// Example:
//
//	cfg := gpt.NewConfig(256, 65).WithLayers(6, 6, 384).WithBias(false)
//	fmt.Println(gpt.ParamCount(cfg))
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func NewConfig(blockSize, vocabSize int) Config {
	return internal.NewConfig(blockSize, vocabSize)
}

// NewInfo gives the content of a model file other than the parameters, with the name of the
// data set. WithProgress sets the iteration and the loss; WithOptimizer also writes the AdamW
// state, so that the training can continue.
//
// Example:
//
//	model, err := gpt.New(gpt.NewConfig(256, 65).WithLayers(6, 6, 384))
//	if err != nil {
//		return err
//	}
//
//	defer model.Close()
//
//	info := gpt.NewInfo("shakespeare_char").
//		WithProgress(5000, 1.47). // iteration, best validation loss
//		WithOptimizer()
//	if err := model.Save("out/ckpt.bin", info); err != nil {
//		return err
//	}
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
//   - 2026-12-28 10:00: Close in the example
func NewInfo(dataset string) Info {
	return internal.NewInfo(dataset)
}

// NewExec gives the run-time settings: one goroutine for each CPU and the best kernel set of
// this CPU, and the KV cache of the kernel set (float16 with the SIMD sets). WithThreads,
// WithKernels, WithIntDot, WithCacheF32 and WithCacheQ8 change them.
//
// Example:
//
//	model, err := gpt.New(gpt.NewConfig(256, 65).WithLayers(6, 6, 384))
//	if err != nil {
//		return err
//	}
//
//	defer model.Close()
//
//	if err := model.Apply(gpt.NewExec().WithThreads(4).WithKernels("go")); err != nil {
//		return err
//	}
//
//	// the KV cache as float32 (one kind at a time: the last call wins)
//	if err := model.Apply(gpt.NewExec().WithCacheQ8(true).WithCacheF32(true)); err != nil {
//		return err
//	}
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
//   - 2026-12-28 10:00: Close in the example
//   - 2027-01-01 19:58: the kind of the KV cache in the doc and the example
func NewExec() Exec {
	return internal.NewExec()
}

// NewAdamW gives the settings of one step of the optimizer, GPT.Update, with a learning rate.
// The other values are the defaults of train.py.
//
// Example:
//
//	model, err := gpt.New(gpt.NewConfig(8, 65).WithLayers(2, 2, 32))
//	if err != nil {
//		return err
//	}
//
//	defer model.Close()
//
//	model.InitWeights(1337)
//
//	inputs, targets := []int32{1, 2, 3, 4}, []int32{2, 3, 4, 5}
//	opt := gpt.NewAdamW(1e-3).WithBetas(0.9, 0.99).WithWeightDecay(0.1)
//
//	for range 10 {
//		if err := model.ZeroGrad(); err != nil {
//			return err
//		}
//
//		loss, err := model.Forward(inputs, targets, 1, len(inputs))
//		if err != nil {
//			return err
//		}
//
//		fmt.Println("loss", loss)
//
//		if err := model.Backward(1 / float32(len(inputs))); err != nil {
//			return err
//		}
//
//		if err := model.Update(opt); err != nil {
//			return err
//		}
//	}
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
//   - 2026-12-28 10:00: Close in the example
func NewAdamW(lr float64) AdamW {
	return internal.NewAdamW(lr)
}

// NewGenerateOptions gives the settings of GPT.Generate with the defaults of sample.py. rng
// selects the tokens: the same seed gives the same text.
//
// Example:
//
//	model, _, err := gpt.Load("out-gpt2/ckpt.bin")
//	if err != nil {
//		return err
//	}
//
//	defer model.Close()
//
//	model.Eval()
//
//	opt := gpt.NewGenerateOptions(rand.New(rand.NewPCG(1, 2))).
//		WithMaxNewTokens(100).
//		WithTopK(200).
//		WithTopP(0.9). // the nucleus after top k; 1 (the default) keeps all tokens
//		WithRepeatPenalty(1.2). // fewer repeats; 1 (the default) changes nothing
//		WithTemperature(0.8).
//		WithStop(ctx.Done()). // Ctrl-C stops before the next token (ErrStopped)
//		WithToken(func(id int32) error { // each new token when it is ready
//			fmt.Print(id, " ")
//			return nil // an error stops Generate (ErrToken)
//		})
//
//	ids, err := model.Generate([]int32{15496, 11}, opt)
//	if err != nil {
//		return err
//	}
//
//	fmt.Println(ids)
//
//	// 3 samples: the prompt runs one time; done gets each sample when it ends
//	samples, err := model.GenerateSamples([]int32{15496, 11}, 3, opt,
//		func(i int, seq []int32) error {
//			fmt.Println(i, seq)
//			return nil
//		})
//
//	// 3 samples in one batch: faster, but other text than one after the other; no
//	// token function in a batch (ErrInput)
//	batch, err := model.GenerateSamples([]int32{15496, 11}, 3,
//		opt.WithToken(nil).WithBatch(3), nil)
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
//   - 2026-12-28 10:00: Close in the example
//   - 2026-12-28 12:00: WithStop in the example
//   - 2027-01-01 08:29: WithTopP in the example
//   - 2027-01-01 08:54: WithRepeatPenalty in the example
//   - 2027-01-01 09:13: WithToken in the example
//   - 2027-01-01 09:36: GenerateSamples in the example
//   - 2027-01-01 16:15: WithBatch in the example
func NewGenerateOptions(rng *rand.Rand) GenerateOptions {
	return internal.NewGenerateOptions(rng)
}

// MemoryBytes estimates the memory for training with a batch of batch x seqLen tokens.
//
// Example:
//
//	cfg := gpt.NewConfig(1024, 50257).WithLayers(12, 12, 768)
//	fmt.Println(gpt.MemoryBytes(cfg, 8, 1024)>>20, "MiB to train")
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func MemoryBytes(cfg Config, batch, seqLen int) int {
	return internal.MemoryBytes(cfg, batch, seqLen)
}

// ParamCount gives the number of parameters of a model of size cfg.
//
// Example:
//
//	cfg := gpt.NewConfig(1024, 50257).WithLayers(12, 12, 768).WithBias(true)
//	fmt.Println(gpt.ParamCount(cfg)) // 124439808
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func ParamCount(cfg Config) int {
	return internal.ParamCount(cfg)
}

// EvalMemoryBytes estimates the memory of a model in eval mode (evaluation and
// sampling) for a batch size and a sequence length.
//
// Example:
//
//	cfg := gpt.NewConfig(1024, 50257).WithLayers(12, 12, 768)
//	fmt.Println(gpt.EvalMemoryBytes(cfg, 1, 1024)>>20, "MiB to write text")
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func EvalMemoryBytes(cfg Config, batch, seqLen int) int {
	return internal.EvalMemoryBytes(cfg, batch, seqLen)
}

// TensorSizes gives the number of floats of each tensor of a model of size cfg.
//
// Example:
//
//	cfg := gpt.NewConfig(256, 65).WithLayers(6, 6, 384)
//	for i, n := range gpt.TensorSizes(cfg) {
//		fmt.Println(gpt.TensorName(i), n)
//	}
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func TensorSizes(cfg Config) [NumTensors]int {
	return internal.TensorSizes(cfg)
}

// TensorName gives the name of tensor i, in the order of the parameter memory; "" for an i
// outside 0..NumTensors-1.
//
// Example:
//
//	for i := range gpt.NumTensors {
//		fmt.Println(i, gpt.TensorName(i))
//	}
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
//   - 2026-12-28 14:00: "" for an i outside the tensors
func TensorName(i int) string {
	return internal.TensorName(i)
}

// KernelNames gives the names of the kernel sets of this CPU and build, best first.
//
// Example:
//
//	fmt.Println(gpt.KernelNames()) // [neon go] on an arm64 CPU
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func KernelNames() []string {
	return internal.KernelNames()
}

// NewQuantized makes a model with the quantized tensors q (nil for a float32 tensor); the
// float32 tensors are zero. A quantized tensor has the shape of QuantShape. The model can
// do the forward pass only.
//
// Example:
//
//	cfg := gpt.NewConfig(256, 65).WithLayers(6, 6, 384)
//	rows, cols, _ := gpt.QuantShape(cfg, gpt.TensorFcW)
//
//	fc, err := algo.Quantize(algo.QKindQ8, make([]float32, rows*cols), rows, cols)
//	if err != nil {
//		return err
//	}
//
//	var q [gpt.NumTensors]*algo.QMatrix
//	q[gpt.TensorFcW] = fc
//
//	model, err := gpt.NewQuantized(cfg, q)
//	if err != nil {
//		return err
//	}
//
//	defer model.Close()
//
//	fmt.Println(model.Quantized()) // true
//
// Revisions:
//   - 2026-12-19 10:31: initial creation
//   - 2026-12-28 10:00: Close in the example
func NewQuantized(cfg Config, q [NumTensors]*algo.QMatrix) (*GPT, error) {
	return internal.NewQuantized(cfg, q)
}

// QuantShape gives the rows and the columns of tensor i as a matrix (all layers one
// after the other), and false if tensor i cannot be quantized.
//
// Example:
//
//	cfg := gpt.NewConfig(1024, 50257).WithLayers(12, 12, 768)
//	rows, cols, ok := gpt.QuantShape(cfg, gpt.TensorQkvW)
//	fmt.Println(rows, cols, ok) // 27648 768 true
//
// Revisions:
//   - 2026-12-19 10:31: initial creation
func QuantShape(cfg Config, i int) (int, int, bool) {
	return internal.QuantShape(cfg, i)
}

// QuantTensors gives the indices of the tensors that can be quantized.
//
// Example:
//
//	for _, i := range gpt.QuantTensors() {
//		fmt.Println(gpt.TensorName(i))
//	}
//
// Revisions:
//   - 2026-12-19 10:31: initial creation
func QuantTensors() []int {
	return internal.QuantTensors()
}

// TensorKind gives the kind of quantized matrix for tensor i in a model quantized with
// kind (GPT.Quantize): wte (the token table, also the lm_head) stays Q8_0 when kind is
// Q4_0 or Q1_0; the other tensors get kind.
//
// Example:
//
//	fmt.Println(gpt.TensorKind(gpt.TensorWte, algo.QKindQ4)) // Q8_0
//	fmt.Println(gpt.TensorKind(gpt.TensorFcW, algo.QKindQ4)) // Q4_0
//
// Revisions:
//   - 2026-12-22 21:28: initial creation
func TensorKind(i int, kind algo.QKind) algo.QKind {
	return internal.TensorKind(i, kind)
}
