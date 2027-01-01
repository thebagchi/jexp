// Package internal is the code of package train.
package internal

import (
	"context"
	"errors"
	"fmt"
	"io"
	"io/fs"
	"math"
	"math/rand/v2"
	"os"
	"path/filepath"
	"strconv"
	"time"

	"github.com/thebagchi/jexp/nn/nanogpt_go/data"
	"github.com/thebagchi/jexp/nn/nanogpt_go/gpt"
	"github.com/thebagchi/jexp/nn/nanogpt_go/internal/progress"
	"github.com/thebagchi/jexp/nn/nanogpt_go/internal/sysmem"
	"github.com/thebagchi/jexp/nn/nanogpt_go/tokenizer"
)

// ModelFile is the name of the model file in out_dir.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
const (
	ModelFile = "ckpt.bin"
)

// The init_from values with a special meaning. Another value is a model file path.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
const (
	InitScratch = "scratch"
	InitResume  = "resume"
)

// Gpt2VocabSize is the vocab_size for a data set without a vocabulary file: 50257
// rounded up to a multiple of 64, as train.py.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
const (
	Gpt2VocabSize = 50304
)

// StartBestVal is the best validation loss before the first evaluation, as train.py.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
const (
	StartBestVal = 1e9
)

// Half is used in the cosine schedule.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
const (
	Half = 0.5
)

// BytesPerMiB is the number of bytes in one MiB.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
const (
	BytesPerMiB = 1 << 20
)

// DirMode is the permission of a new out_dir.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
const (
	DirMode = 0o750
)

// RngStream separates the stream of the batch positions from the weight init.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
const (
	RngStream = 0x9e3779b97f4a7c15
)

// SplitTrain and SplitVal are the indexes of the token files.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
const (
	SplitTrain = 0
	SplitVal   = 1
	NumSplits  = 2
)

// GroupDigits is the number of digits between the commas of a large number.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
const (
	GroupDigits = 3
)

// PerMillion and MsPerSecond change units for the log.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
const (
	PerMillion  = 1e6
	MsPerSecond = 1e3
)

// ErrSetting is the error for settings that do not agree with the model or the data.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
var (
	ErrSetting = errors.New("bad setting")
)

// Trainer is the state of one training run.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
//   - 2026-12-18 17:32: Add the exact evaluation and the encode command
//   - 2026-12-31 17:56: rows of whole documents (bos_bestfit): bos and packer
//   - 2027-01-01 07:21: the Reporter of the progress values (rep)
type Trainer struct {
	s      Options
	m      *gpt.GPT
	splits [NumSplits]*data.Tokens
	rng    *rand.Rand
	// bos is the start token of the documents and packer gives the training batches, with
	// bos_bestfit; else packer is nil
	bos    int32
	packer *data.Packer
	x, y   []int32 // the training batch
	ex, ey []int32 // the evaluation batch
	// tokenBytes is the number of bytes of each token, for eval_exact; nil without the
	// vocabulary file
	tokenBytes []int
	iterNum    int
	bestVal    float64
	out        io.Writer
	rep        *progress.Reporter
	err        error
}

// RunArgs reads the command line arguments of train.py and trains a model.
//
// No benchmark: it reads the command line; the work is in Trainer.Loop.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
//   - 2026-12-19 21:41: a benchmark for each function, convention check
//   - 2026-12-28 12:00: the context (stop at the next step)
//   - 2027-01-01 00:10: the messages to the writer of the log
func RunArgs(ctx context.Context, args []string, ex gpt.Exec) error {
	opt, log, err := Parse(args)

	for _, line := range log {
		if _, err := fmt.Fprintln(opt.log, line); err != nil {
			return fmt.Errorf("train: write the log: %w", err)
		}
	}

	if err != nil {
		return fmt.Errorf("train: %w", err)
	}

	return Run(ctx, opt, ex)
}

// Run trains a model. ex has the goroutines and the kernel set of the model. When ctx ends
// it stops at the next iteration or evaluation batch, without a checkpoint, and gives the
// cause of ctx.
//
// No benchmark: the command; the work is in Trainer.Loop (BenchmarkStep).
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
//   - 2026-12-18 17:32: Add the exact evaluation and the encode command
//   - 2026-12-19 21:41: a benchmark for each function, convention check
//   - 2026-12-28 10:00: Trainer.Close closes the model
//   - 2026-12-28 12:00: the context (stop at the next step)
//   - 2027-01-01 00:10: the writer of the log (WithLog)
//   - 2027-01-01 07:21: the progress values (WithProgress)
func Run(ctx context.Context, opt Options, ex gpt.Exec) error {
	if opt.log == nil {
		return fmt.Errorf("train: %w: no log writer: use NewOptions", ErrValue)
	}

	if err := Validate(&opt); err != nil {
		return fmt.Errorf("train: %w", err)
	}

	t := &Trainer{
		s:          opt,
		m:          nil,
		splits:     [NumSplits]*data.Tokens{},
		rng:        nil,
		bos:        0,
		packer:     nil,
		x:          nil,
		y:          nil,
		ex:         nil,
		ey:         nil,
		tokenBytes: nil,
		iterNum:    0,
		bestVal:    StartBestVal,
		out:        opt.log,
		rep:        progress.NewReporter(opt.prog),
		err:        nil,
	}

	for _, note := range Notes(&opt) {
		t.Printf("note: %s\n", note)
	}

	defer func() {
		_ = t.Close()
	}()

	if err := t.Setup(ex); err != nil {
		return fmt.Errorf("train: %w", err)
	}

	if err := t.Loop(ctx); err != nil {
		return fmt.Errorf("train: %w", err)
	}

	return t.err
}

// Setup opens the data, makes or loads the model and makes the batch buffers. It gives an
// error that wraps sysmem.ErrMemory when the memory estimate of the training (or of
// eval_only) with a margin is more than the memory that is available.
//
// No benchmark: it opens the 2 token files and makes the model one time.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
//   - 2026-12-18 17:32: Add the exact evaluation and the encode command
//   - 2026-12-19 10:31: quantized matrices, Q1_0, SWAR decoders, var blocks
//   - 2026-12-19 21:41: a benchmark for each function, convention check
//   - 2026-12-21 21:29: read the model file in parts, on several cores
//   - 2026-12-29 22:00: stop when the model does not fit in the memory (CheckMemory)
//   - 2026-12-30 09:00: the bytes of the tokens for each evaluation, not only eval_exact
//   - 2026-12-30 13:00: TokensPerIter
//   - 2026-12-31 17:56: rows of whole documents (bos_bestfit, SetupBestFit)
func (t *Trainer) Setup(ex gpt.Exec) error {
	var (
		s      = &t.s
		tokens = TokensPerIter(s)
	)
	t.Printf("tokens per iteration will be: %s\n", Commas(tokens))

	if err := os.MkdirAll(s.outDir, DirMode); err != nil {
		return fmt.Errorf("make out_dir: %w", err)
	}

	for i, name := range []string{"train.bin", "val.bin"} {
		split, err := data.OpenTokens(filepath.Join(s.dataRoot, s.dataset, name))
		if err != nil {
			return fmt.Errorf("data: %w", err)
		}

		t.splits[i] = split
		if split.Len() <= s.blockSize {
			return fmt.Errorf(
				"%w: %s has %d tokens; block_size is %d",
				ErrSetting,
				name,
				split.Len(),
				s.blockSize,
			)
		}
	}

	if err := t.InitModel(ex); err != nil {
		return err
	}

	if err := t.m.Apply(ex); err != nil {
		return fmt.Errorf("exec: %w", err)
	}

	if err := t.LoadTokenBytes(); err != nil {
		return err
	}

	n := s.batchSize * s.blockSize
	t.x, t.y = make([]int32, n), make([]int32, n)
	t.ex, t.ey = make([]int32, n), make([]int32, n)
	seed := SeedOf(s.seed)
	t.rng = rand.New(rand.NewPCG(seed, seed^RngStream))

	if err := t.SetupBestFit(); err != nil {
		return err
	}

	return t.CheckMemory()
}

// SetupBestFit finds the start token for bos_bestfit (StartToken), checks that both splits
// have it, and makes the packer of the training batches at a random place of train.bin.
// Without bos_bestfit it does nothing.
//
// No benchmark: it runs one time; the work is in data.Packer (BenchmarkPack).
//
// Revisions:
//   - 2026-12-31 17:56: initial creation
func (t *Trainer) SetupBestFit() error {
	if !t.s.bosBestfit {
		return nil
	}

	bos, err := t.StartToken()
	if err != nil {
		return err
	}

	for i, split := range t.splits {
		packer, err := split.NewPacker(bos, t.rng.IntN(split.Len()))
		if err != nil {
			return fmt.Errorf("%w: bos_bestfit: %w", ErrSetting, err)
		}

		if i == SplitTrain {
			t.packer = packer
		}
	}

	t.bos = bos
	t.Printf("bos_bestfit: rows of whole documents that start with token %d\n", bos)

	return nil
}

// StartToken gives the start token of the documents for bos_bestfit: DocumentStart of the
// vocabulary file of the data set (VocabFiles), or <|endoftext|> of GPT-2 when no file exists
// and the model has the vocabulary size of GPT-2. It gives ErrSetting for a vocabulary
// without a start token, or vocab/gpt2.bin for a model of another vocabulary.
//
// No benchmark: it reads the vocabulary file one time.
//
// Revisions:
//   - 2026-12-31 17:56: initial creation
//   - 2027-01-01 08:01: the setting vocab (VocabFiles)
func (t *Trainer) StartToken() (int32, error) {
	var (
		path, own = t.VocabFiles()
		n         = t.m.Config().VocabSize()
	)

	v, err := tokenizer.LoadVocab(path)

	switch {
	case errors.Is(err, fs.ErrNotExist) && n == Gpt2VocabSize:
		eot, _ := tokenizer.FindSpecial(tokenizer.FamilyGPT2, tokenizer.RoleDocEnd)
		id, _ := eot.ID()

		return id, nil
	case err != nil:
		return 0, fmt.Errorf("%w: bos_bestfit needs the vocabulary: %w", ErrSetting, err)
	case path != own && (n < v.Size() || n > Gpt2VocabSize):
		return 0, fmt.Errorf("%w: bos_bestfit: the model has %d tokens, not those of %s",
			ErrSetting, n, path)
	}

	bos, ok := v.DocumentStart()
	if !ok {
		return 0, fmt.Errorf("%w: bos_bestfit: %s has no start token", ErrSetting, path)
	}

	return bos, nil
}

// CheckMemory logs the number of parameters and the memory estimate of the training (or of
// eval_only, which puts the model in eval mode), and gives an error that wraps
// sysmem.ErrMemory when the estimate with a margin is more than the available memory. It
// runs after the model is made: the gradients, the AdamW state and the activations come
// at the first step.
//
// Revisions:
//   - 2026-12-29 22:00: initial creation (from Setup), the memory check
//   - 2026-12-30 11:00: n_params in the error, if it gives the size
//   - 2026-12-30 12:00: the setting of the size from SizeName (depth too)
func (t *Trainer) CheckMemory() error {
	var (
		s        = &t.s
		mem, use = gpt.MemoryBytes(t.m.Config(), s.batchSize, s.blockSize), "training"
	)

	if s.evalOnly {
		// eval_only needs no gradients: eval mode keeps one block of activations
		t.m.Eval()
		mem, use = gpt.EvalMemoryBytes(
			t.m.Config(),
			s.batchSize,
			s.blockSize,
		), "evaluation"
	}

	t.Printf("number of parameters: %.2fM\n", float64(t.m.NumParams())/PerMillion)
	t.Printf("memory for %s: %s MiB, %d threads, kernels %s\n", use,
		Commas(mem/BytesPerMiB), t.m.Threads(), t.m.Kernels())

	if err := sysmem.Check(use, int64(mem)); err != nil {
		return fmt.Errorf("%w; a smaller batch_size, block_size or %s needs less", err,
			s.SizeName())
	}

	return nil
}

// InitModel makes the model as init_from says: scratch, resume, or a model file. Then
// it crops the block size if block_size is smaller than the block size of the model.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
//   - 2026-12-21 21:29: read the model file in parts, on several cores
//   - 2026-12-28 08:30: the errors of the model
//   - 2026-12-30 11:00: the size of a new model in NewConfig (n_params)
func (t *Trainer) InitModel(ex gpt.Exec) error {
	s := &t.s

	switch s.initFrom {
	case InitScratch:
		vocab, err := t.VocabSize()
		if err != nil {
			return err
		}

		t.Printf("Initializing a new model from scratch\n")

		t.m, err = gpt.New(t.NewConfig(vocab))
		if err != nil {
			return fmt.Errorf("init_from: %w", err)
		}

		t.m.InitWeights(SeedOf(s.seed))

		return nil
	case InitResume:
		t.Printf("Resuming training from %s\n", s.outDir)
	default:
		t.Printf("Initializing from the model file %s\n", s.initFrom)
	}

	return t.LoadModel(ex)
}

// NewConfig gives the size of a new model for a vocabulary of vocab tokens: n_layer, n_head
// and n_embd; with depth n_layer = n_head = depth and n_embd = HeadSize * depth; with
// n_params the size of SizeFor. With depth or n_params it writes the size to the log and
// to the settings; with depth also the schedule (ScheduleFor) and its calculation.
//
// Revisions:
//   - 2026-12-30 11:00: initial creation (from InitModel), n_params
//   - 2026-12-30 12:00: depth
//   - 2026-12-30 13:00: the schedule of depth
//   - 2026-12-30 14:00: the train tokens for the schedule
func (t *Trainer) NewConfig(vocab int) gpt.Config {
	var (
		s   = &t.s
		cfg = gpt.NewConfig(s.blockSize, vocab).WithBias(s.bias)
	)

	switch {
	case s.nParams > 0:
		cfg, _ = SizeFor(s.nParams, s.blockSize, vocab, s.bias)
	case s.depth > 0:
		cfg = cfg.WithLayers(s.depth, s.depth, HeadSize*s.depth)
	default:
		return cfg.WithLayers(s.nLayer, s.nHead, s.nEmbd)
	}

	s.nLayer, s.nHead, s.nEmbd = cfg.NLayer(), cfg.NHead(), cfg.NEmbd()
	t.Printf("%s: n_layer = %d, n_head = %d, n_embd = %d, %s parameters\n", t.SizeText(),
		s.nLayer, s.nHead, s.nEmbd, Count(gpt.ParamCount(cfg)))

	if s.depth > 0 {
		train := 0
		if split := t.splits[SplitTrain]; split != nil {
			train = split.Len()
		}

		p := ScheduleFor(s, cfg, train)
		p.Apply(s)

		for _, line := range p.Lines() {
			t.Printf("%s: %s\n", t.SizeText(), line)
		}
	}

	return cfg
}

// SizeText gives the setting of the size of a new model with its value, for the log:
// "n_params = 10.00M" or "depth = 4".
//
// Revisions:
//   - 2026-12-30 12:00: initial creation
func (t *Trainer) SizeText() string {
	if t.s.nParams > 0 {
		return KeyParams + " = " + t.s.nParams.String()
	}

	return KeyDepth + " = " + strconv.Itoa(t.s.depth)
}

// LoadModel loads the model of init_from (resume or a model file) with the goroutines of ex.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
//   - 2026-12-19 10:31: quantized matrices, Q1_0, SWAR decoders, var blocks
//   - 2026-12-21 21:29: read the model file in parts, on several cores
//   - 2026-12-28 08:30: the errors of the model
//   - 2026-12-28 10:00: the model in t at once (Trainer.Close closes it); Close the model
//     that CropBlockSize copies
func (t *Trainer) LoadModel(ex gpt.Exec) error {
	var (
		s      = &t.s
		resume = s.initFrom == InitResume
	)

	path := s.initFrom
	if resume {
		path = filepath.Join(s.outDir, ModelFile)
	}

	opt := gpt.NewLoadOptions(path).WithExec(ex)
	if !resume {
		opt = opt.WithoutOptimizer() // a new run: no AdamW state
	}

	m, info, err := gpt.LoadWith(opt)
	if err != nil {
		return fmt.Errorf("init_from: %w", err)
	}

	t.m = m

	if resume {
		t.iterNum, t.bestVal = info.IterNum(), float64(info.BestValLoss())
	}

	// the size of the model comes from the file, as model_args in train.py
	cfg := m.Config()
	s.nLayer, s.nHead, s.nEmbd, s.bias = cfg.NLayer(), cfg.NHead(), cfg.NEmbd(), cfg.Bias()

	switch {
	case s.blockSize > cfg.BlockSize():
		return fmt.Errorf("%w: block_size %d is more than the block size %d of the model",
			ErrSetting, s.blockSize, cfg.BlockSize())
	case s.blockSize < cfg.BlockSize():
		t.Printf("crop the block size from %d to %d\n", cfg.BlockSize(), s.blockSize)
		// CropBlockSize does not copy the AdamW state
		crop, err := m.CropBlockSize(s.blockSize)
		if err != nil {
			return fmt.Errorf("init_from: %w", err)
		}

		t.m = crop

		if err := m.Close(); err != nil {
			return fmt.Errorf("init_from: %w", err)
		}
	}

	return nil
}

// VocabFiles gives the vocabulary file to read and the vocabulary file of the data set: the
// setting vocab for both when it is set; else tokenizer.VocabPath (vocab/<dataset>.bin, or
// vocab/gpt2.bin without it) and vocab/<dataset>.bin.
//
// Revisions:
//   - 2027-01-01 08:01: initial creation
func (t *Trainer) VocabFiles() (string, string) {
	if t.s.vocab != "" {
		return t.s.vocab, t.s.vocab
	}

	return tokenizer.VocabPath("", t.s.dataset), filepath.Join("vocab", t.s.dataset+".bin")
}

// VocabSize gives the size of the vocabulary file of the data set (VocabFiles); without that
// file, the GPT-2 size 50304, as train.py without meta.pkl. A vocab setting of a file that
// cannot be read gives an error.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
//   - 2027-01-01 08:01: the setting vocab (VocabFiles)
func (t *Trainer) VocabSize() (int, error) {
	_, path := t.VocabFiles()

	v, err := tokenizer.LoadVocab(path)
	if err == nil {
		t.Printf("found vocab_size = %d (inside %s)\n", v.Size(), path)

		return v.Size(), nil
	}

	if t.s.vocab != "" {
		return 0, fmt.Errorf("%w: vocab: %w", ErrSetting, err)
	}

	meta := filepath.Join(t.s.dataRoot, t.s.dataset, "meta.pkl")
	if _, statErr := os.Stat(meta); statErr == nil {
		return 0, fmt.Errorf("%w: %s exists, but %s does not; make it with: python "+
			"tools/export.py vocab --dataset %s", ErrSetting, meta, path, t.s.dataset)
	}

	t.Printf("defaulting to vocab_size of GPT-2 to %d (50257 rounded up for efficiency)\n",
		Gpt2VocabSize)

	return Gpt2VocabSize, nil
}

// Loop is the training loop of train.py. When ctx ends it stops before the next iteration
// (or in the evaluation) and gives the cause of ctx.
//
// Benchmark: BenchmarkStep.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
//   - 2026-12-19 10:31: quantized matrices, Q1_0, SWAR decoders, var blocks
//   - 2026-12-19 21:41: a benchmark for each function, convention check
//   - 2026-12-28 08:30: the errors of the model
//   - 2026-12-28 12:00: the context (stop at the next step)
//   - 2026-12-28 13:00: the errors of data.Tokens
//   - 2026-12-31 17:56: rows of whole documents (TrainBatch)
//   - 2027-01-01 07:21: the progress values (Report)
func (t *Trainer) Loop(ctx context.Context) error {
	s := &t.s

	if err := t.TrainBatch(); err != nil {
		return err
	}

	t0 := time.Now()

	for {
		if ctx.Err() != nil {
			return fmt.Errorf("iteration %d: %w", t.iterNum, context.Cause(ctx))
		}

		lr := t.LearningRate(t.iterNum)

		if t.iterNum%s.evalInterval == 0 {
			if err := t.Evaluate(ctx); err != nil {
				return err
			}
		}

		if s.evalOnly {
			return nil
		}

		loss, err := t.Step(lr)
		if err != nil {
			return err
		}

		var (
			t1 = time.Now()
			dt = t1.Sub(t0)
		)

		t0 = t1

		t.LogIter(loss, dt)
		t.iterNum++
		t.Report()

		if t.iterNum > s.maxIters || t.err != nil {
			return t.err
		}
	}
}

// Report sends the progress value of the iterations (StepTrain: t.iterNum of max_iters + 1)
// to t.rep; it keeps the first error in t.err.
//
// No benchmark: one value for each iteration.
//
// Revisions:
//   - 2027-01-01 07:21: initial creation
func (t *Trainer) Report() {
	v := progress.New(progress.StepTrain, progress.UnitIterations, int64(t.iterNum),
		int64(t.s.maxIters)+1)
	if err := t.rep.Send(v); err != nil && t.err == nil {
		t.err = err
	}
}

// LogIter writes the line of an iteration (loss, time, tokens/s), as train.py, at each
// log_interval.
//
// No benchmark: one line of text for each iteration.
//
// Revisions:
//   - 2026-12-28 13:00: initial creation (from Loop)
func (t *Trainer) LogIter(loss float32, dt time.Duration) {
	s := &t.s
	if t.iterNum%s.logInterval != 0 {
		return
	}

	tokens := s.gradientAccumulationSteps * s.batchSize * s.blockSize
	t.Printf(
		"iter %d: loss %.4f, time %.2fms, %s tok/s\n",
		t.iterNum,
		loss,
		dt.Seconds()*MsPerSecond,
		Commas(int(float64(tokens)/dt.Seconds())),
	)
}

// Step does one iteration: forward and backward passes for each micro-step, the
// gradient clip and the AdamW update. It returns the loss of the last micro-step.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
//   - 2026-12-28 08:30: the errors of the model
//   - 2026-12-28 13:00: the errors of data.Tokens
//   - 2026-12-31 17:56: rows of whole documents (TrainBatch)
func (t *Trainer) Step(lr float64) (float32, error) {
	s := &t.s
	b, n := s.batchSize, s.blockSize
	scale := 1 / float32(b*n*s.gradientAccumulationSteps)

	var loss float32

	if err := t.m.ZeroGrad(); err != nil {
		return 0, fmt.Errorf("train: %w", err)
	}

	for range s.gradientAccumulationSteps {
		var err error
		if loss, err = t.m.Forward(t.x, t.y, b, n); err != nil {
			return 0, fmt.Errorf("train: %w", err)
		}

		// the model keeps a copy of the batch, so the next batch can come now
		if err := t.TrainBatch(); err != nil {
			return 0, err
		}

		if err := t.m.Backward(scale); err != nil {
			return 0, fmt.Errorf("train: %w", err)
		}
	}

	if s.gradClip != 0 {
		t.m.ClipGradNorm(s.gradClip)
	}

	err := t.m.Update(gpt.NewAdamW(lr).
		WithBetas(s.beta1, s.beta2).
		WithWeightDecay(s.weightDecay))
	if err != nil {
		return 0, fmt.Errorf("train: %w", err)
	}

	return loss, nil
}

// TrainBatch fills t.x and t.y with the next training batch: rows of whole documents with
// bos_bestfit, else random rows of train.bin, as get_batch in train.py.
//
// Benchmark: BenchmarkPack and BenchmarkBatch of package data.
//
// Revisions:
//   - 2026-12-31 17:56: initial creation (from Loop and Step)
func (t *Trainer) TrainBatch() error {
	var err error
	if t.packer != nil {
		err = t.packer.Batch(t.x, t.y, t.s.blockSize)
	} else {
		err = t.splits[SplitTrain].Batch(t.rng, t.x, t.y, t.s.blockSize)
	}

	if err != nil {
		return fmt.Errorf("batch: %w", err)
	}

	return nil
}

// Evaluate prints the mean loss of eval_iters batches of each split, as estimate_loss in
// train.py, and saves the model if the validation loss is better (or always, if
// always_save_checkpoint is set). When ctx ends it stops at the next batch and gives the
// cause of ctx.
//
// Benchmark: BenchmarkMeanLoss, BenchmarkExactLoss.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
//   - 2026-12-18 17:32: Add the exact evaluation and the encode command
//   - 2026-12-19 21:41: a benchmark for each function, convention check
//   - 2026-12-28 08:30: the errors of the model
//   - 2026-12-28 12:00: the context (stop at the next step)
//   - 2026-12-30 09:00: the bits per byte of the random batches of val.bin
//   - 2026-12-31 17:59: the cut tokens of bos_bestfit (PrintLost)
func (t *Trainer) Evaluate(ctx context.Context) error {
	s := &t.s

	var (
		losses [NumSplits]float64
		evals  [NumSplits]Exact
	)

	for i, split := range t.splits {
		var err error

		if i == SplitVal && s.evalExact {
			evals[i], err = t.ExactLoss(ctx, split)
			losses[i] = evals[i].Mean()
		} else {
			losses[i], err = t.MeanLoss(ctx, split, &evals[i])
		}

		if err != nil {
			return fmt.Errorf("eval: %w", err)
		}
	}

	t.PrintStep(losses, evals[SplitVal])
	t.PrintLost()

	if s.evalExact {
		t.PrintExact(evals[SplitVal])
	}

	if losses[SplitVal] >= t.bestVal && !s.alwaysSaveCheckpoint {
		return nil
	}

	t.bestVal = losses[SplitVal]
	if t.iterNum == 0 {
		return nil
	}

	t.Printf("saving checkpoint to %s\n", s.outDir)

	info := gpt.NewInfo(s.dataset).
		WithProgress(t.iterNum, float32(t.bestVal)).
		WithOptimizer()
	if err := t.m.Save(filepath.Join(s.outDir, ModelFile), info); err != nil {
		return fmt.Errorf("checkpoint: %w", err)
	}

	return nil
}

// PrintLost writes the part of the document tokens of the training that the rows of
// bos_bestfit cut off; without bos_bestfit it writes nothing.
//
// No benchmark: one line of text for each evaluation.
//
// Revisions:
//   - 2026-12-31 17:59: initial creation
func (t *Trainer) PrintLost() {
	if t.packer == nil {
		return
	}

	t.Printf("bos_bestfit: %.1f%% of the document tokens of the training are cut off\n",
		Percent*t.packer.Lost())
}

// PrintStep writes the losses of an evaluation to the log, as train.py, and the bits per byte
// of val when its tokens have bytes (val of random batches; without the vocabulary file
// or with eval_exact, val has no bytes here).
//
// Revisions:
//   - 2026-12-30 09:00: initial creation (from Evaluate), the bits per byte
func (t *Trainer) PrintStep(losses [NumSplits]float64, val Exact) {
	if t.s.evalExact || val.bytes == 0 {
		t.Printf("step %d: train loss %.4f, val loss %.4f\n", t.iterNum,
			losses[SplitTrain], losses[SplitVal])

		return
	}

	t.Printf("step %d: train loss %.4f, val loss %.4f, val %.4f bits per byte\n", t.iterNum,
		losses[SplitTrain], losses[SplitVal], val.BitsPerByte())
}

// MeanLoss gives the mean loss of eval_iters random batches of a split, as estimate_loss in
// train.py, and adds the losses of each token to e (AddLosses), for the bits per byte. The
// mean is the mean of the batch losses, as train.py. When ctx ends it stops before the next
// batch and gives the cause of ctx.
//
// Revisions:
//   - 2026-12-18 17:32: initial creation
//   - 2026-12-28 08:30: the errors of the model
//   - 2026-12-28 12:00: the context (stop at the next step)
//   - 2026-12-28 13:00: the errors of data.Tokens
//   - 2026-12-30 09:00: the losses of each token in e (bits per byte)
//   - 2026-12-31 17:56: rows of whole documents from a random place (bos_bestfit)
func (t *Trainer) MeanLoss(ctx context.Context, split *data.Tokens, e *Exact) (float64, error) {
	var (
		sum    float64
		packer *data.Packer
		err    error
	)

	if t.s.bosBestfit {
		if packer, err = split.NewPacker(t.bos, t.rng.IntN(split.Len())); err != nil {
			return 0, fmt.Errorf("batch: %w", err)
		}
	}

	for range t.s.evalIters {
		if ctx.Err() != nil {
			return 0, fmt.Errorf("mean loss: %w", context.Cause(ctx))
		}

		if err := t.EvalBatch(split, packer); err != nil {
			return 0, err
		}

		loss, err := t.m.Forward(t.ex, t.ey, t.s.batchSize, t.s.blockSize)
		if err != nil {
			return 0, err
		}

		sum += float64(loss)

		t.AddLosses(e)
	}

	return sum / float64(t.s.evalIters), nil
}

// EvalBatch fills t.ex and t.ey with an evaluation batch of split: the next rows of packer,
// or random rows when packer is nil.
//
// Benchmark: BenchmarkPack and BenchmarkBatch of package data.
//
// Revisions:
//   - 2026-12-31 17:56: initial creation (from MeanLoss)
func (t *Trainer) EvalBatch(split *data.Tokens, packer *data.Packer) error {
	var err error
	if packer != nil {
		err = packer.Batch(t.ex, t.ey, t.s.blockSize)
	} else {
		err = split.Batch(t.rng, t.ex, t.ey, t.s.blockSize)
	}

	if err != nil {
		return fmt.Errorf("batch: %w", err)
	}

	return nil
}

// LearningRate gives the learning rate of iteration it, as get_lr in train.py: a linear
// warmup, then a cosine decay down to min_lr.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
//   - 2026-12-19 10:31: quantized matrices, Q1_0, SWAR decoders, var blocks
func (t *Trainer) LearningRate(it int) float64 {
	s := &t.s

	switch {
	case !s.decayLR:
		return s.learningRate
	case it < s.warmupIters:
		return s.learningRate * float64(it+1) / float64(s.warmupIters+1)
	case it > s.lRDecayIters || s.lRDecayIters <= s.warmupIters:
		return s.minLR
	}

	var (
		ratio = float64(it-s.warmupIters) / float64(s.lRDecayIters-s.warmupIters)
		coeff = Half * (1 + math.Cos(math.Pi*ratio))
	)

	return s.minLR + coeff*(s.learningRate-s.minLR)
}

// Printf writes to the output; it keeps the first write error.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func (t *Trainer) Printf(format string, args ...any) {
	if _, err := fmt.Fprintf(t.out, format, args...); err != nil && t.err == nil {
		t.err = fmt.Errorf("write the log: %w", err)
	}
}

// Close closes the token files and the model. It gives the first error of the token
// files.
//
// No benchmark: it closes the 2 token files.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
//   - 2026-12-19 21:41: a benchmark for each function, convention check
//   - 2026-12-28 10:00: Close the model; the error of the token files
func (t *Trainer) Close() error {
	errs := []error{t.m.Close()}

	for _, split := range t.splits {
		if split != nil {
			errs = append(errs, split.Close())
		}
	}

	return errors.Join(errs...)
}

// SeedOf gives the seed as uint64; settings.validate makes sure that it is 0 or more.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func SeedOf(n int) uint64 {
	if n < 0 {
		return 0
	}

	return uint64(n)
}

// Commas writes n with a comma between each group of three digits, as {:,} in Python.
//
// No benchmark: it formats a number for the log.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
//   - 2026-12-19 10:31: quantized matrices, Q1_0, SWAR decoders, var blocks
//   - 2026-12-19 21:41: a benchmark for each function, convention check
func Commas(n int) string {
	var (
		digits = strconv.Itoa(n)
		start  = 0
	)

	if n < 0 {
		start = 1
	}

	out := []byte(digits[:start])

	for i := start; i < len(digits); i++ {
		if i > start && (len(digits)-i)%GroupDigits == 0 {
			out = append(out, ',')
		}

		out = append(out, digits[i])
	}

	return string(out)
}
