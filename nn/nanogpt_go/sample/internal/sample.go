// Package internal is the code of package sample.
//
// No benchmark: the command code of sample; the work is in package gpt (BenchmarkGenerate).
package internal

import (
	"context"
	"errors"
	"flag"
	"fmt"
	"io"
	"math"
	"math/rand/v2"
	"os"
	"path/filepath"
	"strconv"
	"strings"

	"github.com/thebagchi/jexp/nn/nanogpt_go/gguf"
	"github.com/thebagchi/jexp/nn/nanogpt_go/gpt"
	"github.com/thebagchi/jexp/nn/nanogpt_go/internal/progress"
	"github.com/thebagchi/jexp/nn/nanogpt_go/simd/algo"
	"github.com/thebagchi/jexp/nn/nanogpt_go/tokenizer"
)

// Resume is the init_from value that loads <out_dir>/ckpt.bin.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
const (
	Resume = "resume"
)

// ModelFile is the name of the model file in out_dir.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
const (
	ModelFile = "ckpt.bin"
)

// GGUFExt is the extension of a GGUF file: sample reads it with package gguf.
//
// Revisions:
//   - 2026-12-19 00:19: initial creation
const (
	GGUFExt = ".gguf"
)

// QuantF32 is the quant value that makes all weights float32.
//
// Revisions:
//   - 2026-12-19 10:31: initial creation
const (
	QuantF32 = "f32"
)

// FilePrefix starts a start value that is the name of a file with the prompt.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
const (
	FilePrefix = "FILE:"
)

// Separator is the line after each sample, as in sample.py.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
const (
	Separator = "---------------"
)

// Default values of the options, as in sample.py; DefaultTopP 1 keeps all tokens (no top p),
// DefaultPenalty 1 changes no logit (no repeat penalty).
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
//   - 2027-01-01 08:29: top p (DefaultTopP)
//   - 2027-01-01 08:54: the repeat penalty (DefaultPenalty)
const (
	DefaultPrompt      = "\n"
	DefaultSamples     = 10
	DefaultNewTokens   = 500
	DefaultTemperature = 0.8
	DefaultTopK        = 200
	DefaultTopP        = 1.0
	DefaultPenalty     = 1.0
	DefaultSeed        = 1337
)

// ErrOption is the error for an option value that is not correct.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
var (
	ErrOption = errors.New("bad option")
)

// ErrPrompt is the error for a prompt that the model cannot use.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
var (
	ErrPrompt = errors.New("bad prompt")
)

// Options are the options of sample.py. promptIDs, if it is set, is used in place of prompt.
// vocab "" stands for the vocabulary of the data set of the model. ctxSize is the number of
// positions that the model sees (0: block_size), ctxShift the context shift, batch the
// number of samples in one batch.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
//   - 2026-12-19 10:31: quantized matrices, Q1_0, SWAR decoders, var blocks
//   - 2026-12-28 03:00: the size of the context (ctxSize)
//   - 2026-12-28 05:00: the context shift (ctxShift)
//   - 2027-01-01 00:10: the writer of the samples (log)
//   - 2027-01-01 07:21: the progress values (prog)
//   - 2027-01-01 08:29: top p (topP)
//   - 2027-01-01 08:54: the repeat penalty (penalty)
//   - 2027-01-01 16:04: the samples of a batch (batch)
type Options struct {
	model, prompt, vocab           string
	promptIDs                      []int32
	numSamples, maxNewTokens, topK int
	temperature, topP, penalty     float64
	seed                           uint64
	quant                          string
	ctxSize                        int
	ctxShift                       bool
	batch                          int
	log                            io.Writer
	prog                           progress.Func
}

// NewOptions gives the options to write text with a model file, with the samples on standard
// output. All other options have the defaults of sample.py.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
//   - 2026-12-19 10:31: quantized matrices, Q1_0, SWAR decoders, var blocks
//   - 2026-12-28 03:00: the size of the context (ctxSize)
//   - 2026-12-28 05:00: the context shift (ctxShift)
//   - 2027-01-01 00:10: the samples on standard output
//   - 2027-01-01 07:21: no progress values
//   - 2027-01-01 08:29: no top p
//   - 2027-01-01 08:54: no repeat penalty
func NewOptions(model string) Options {
	return Options{
		model:        model,
		prompt:       DefaultPrompt,
		vocab:        "",
		promptIDs:    nil,
		numSamples:   DefaultSamples,
		maxNewTokens: DefaultNewTokens,
		topK:         DefaultTopK,
		temperature:  DefaultTemperature,
		topP:         DefaultTopP,
		penalty:      DefaultPenalty,
		seed:         DefaultSeed,
		quant:        "",
		ctxSize:      0,
		ctxShift:     false,
		batch:        1,
		log:          os.Stdout,
		prog:         nil,
	}
}

// WithProgress gives o with the function of the progress values: StepSample, the samples that
// are done, after each sample; nil for none.
//
// Revisions:
//   - 2027-01-01 07:21: initial creation
func (o Options) WithProgress(f progress.Func) Options {
	o.prog = f

	return o
}

// WithPrompt gives o with the text that the samples start with. The default is a line end.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func (o Options) WithPrompt(text string) Options {
	o.prompt, o.promptIDs = text, nil

	return o
}

// WithPromptIDs gives o with the prompt as token ids.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func (o Options) WithPromptIDs(ids ...int32) Options {
	o.promptIDs = ids

	return o
}

// WithVocab gives o with a vocabulary file. The default is vocab/<dataset>.bin, or
// vocab/gpt2.bin if that file does not exist.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func (o Options) WithVocab(path string) Options {
	o.vocab = path

	return o
}

// WithSamples gives o with the number of samples and the number of new tokens in each sample.
// The default is 10, 500.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func (o Options) WithSamples(numSamples, maxNewTokens int) Options {
	o.numSamples, o.maxNewTokens = numSamples, maxNewTokens

	return o
}

// WithTemperature gives o with the temperature: less than 1 gives more usual text, more than
// 1 gives more random text. It must be more than 0. The default is 0.8.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func (o Options) WithTemperature(temperature float64) Options {
	o.temperature = temperature

	return o
}

// WithTopK gives o set to select each token from the k tokens with the highest probability;
// 0 keeps all tokens. The default is 200.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func (o Options) WithTopK(k int) Options {
	o.topK = k

	return o
}

// WithTopP gives o set to keep, after top k, the smallest set of the most probable tokens
// with a sum of at least p of the probability (nucleus sampling, top_p of transformers).
// p must be more than 0 and at most 1. The default 1 keeps all tokens.
//
// Revisions:
//   - 2027-01-01 08:29: initial creation
func (o Options) WithTopP(p float64) Options {
	o.topP = p

	return o
}

// WithRepeatPenalty gives o with the penalty of repeated tokens, as repetition_penalty of
// transformers: the logit v of each token of the prompt and of the text so far becomes
// v * p if v < 0, else v / p. p > 1 gives fewer repeats. p must be more than 0. The default
// 1 changes nothing.
//
// Revisions:
//   - 2027-01-01 08:54: initial creation
func (o Options) WithRepeatPenalty(p float64) Options {
	o.penalty = p

	return o
}

// WithSeed gives o with the seed of the random numbers. The default is 1337.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func (o Options) WithSeed(seed uint64) Options {
	o.seed = seed

	return o
}

// WithQuant gives o with the weights of the model: "" as in the file, "f32" all float32
// (a quantized GGUF file is decoded), or "q8_0", "q4_0", "q1_0" (the matrices of a float
// model are quantized after the load).
//
// Revisions:
//   - 2026-12-19 10:31: initial creation
func (o Options) WithQuant(quant string) Options {
	o.quant = quant

	return o
}

// WithContext gives o with the number of positions that the model sees, as -c of
// llama.cpp: a smaller context needs less memory for a long prompt, and a longer text
// moves the window after n tokens. It must not be more than the block_size of the model.
// The default 0 is block_size.
//
// Revisions:
//   - 2026-12-28 03:00: initial creation
func (o Options) WithContext(n int) Options {
	o.ctxSize = n

	return o
}

// WithShift gives o with the context shift on or off: when the window is full, the model
// keeps its last half in a new KV cache (as llama.cpp), in place of the full window for
// each new token (the default, as sample.py). It is faster for long texts, but the text is
// not the same.
//
// Revisions:
//   - 2026-12-28 05:00: initial creation
func (o Options) WithShift(on bool) Options {
	o.ctxShift = on

	return o
}

// WithBatch gives o set to write up to n samples as one batch: each step makes the next
// token of all samples of the batch with one pass over the weights (faster for more than one
// sample), and each sample is written when its batch ends. A seed gives other text than one
// sample after the other. n must be 1 or more; the default 1 is one sample after the other,
// with each token when it is ready.
//
// Revisions:
//   - 2027-01-01 16:04: initial creation
func (o Options) WithBatch(n int) Options {
	o.batch = n

	return o
}

// WithLog gives o with the writer of the samples; nil for none.
//
// Revisions:
//   - 2027-01-01 00:10: initial creation
func (o Options) WithLog(w io.Writer) Options {
	if w == nil {
		w = io.Discard
	}

	o.log = w

	return o
}

// RunArgs reads the command line arguments and writes the samples, until ctx ends.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
//   - 2026-12-28 12:00: the context (stop at the next step)
func RunArgs(ctx context.Context, args []string, ex gpt.Exec) error {
	opt, err := ParseOptions(args)
	if err != nil {
		return err
	}

	return Run(ctx, opt, ex)
}

// Run loads the model and the vocabulary, and writes the samples to the writer of WithLog:
// the prompt, then the text of each new token when it is ready (TokenWriter). ex has the
// goroutines and the kernel set of the model. When ctx ends it stops before the next token
// and gives the cause of ctx.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
//   - 2026-12-19 00:19: GGUF export and inference
//   - 2026-12-21 21:09: read and write GGUF files with several cores
//   - 2026-12-28 03:00: the size of the context (ctx_size)
//   - 2026-12-28 05:00: the context shift (ctx_shift)
//   - 2026-12-28 08:30: the errors of the model
//   - 2026-12-28 10:00: Close the model
//   - 2026-12-28 12:00: the context (stop at the next step)
//   - 2027-01-01 00:10: the writer of the samples (WithLog)
//   - 2027-01-01 07:21: the progress values (WithProgress)
//   - 2027-01-01 09:13: each token when it is ready (TokenWriter), GenOptions
//   - 2027-01-01 09:36: the prompt one time for all samples (Samples, GenerateSamples)
func Run(ctx context.Context, opt Options, ex gpt.Exec) error {
	if err := Validate(&opt); err != nil {
		return err
	}

	m, vocab, err := LoadModel(&opt, ex)
	if err != nil {
		return fmt.Errorf("sample: %w", err)
	}

	defer func() {
		_ = m.Close()
	}()

	if err := m.Apply(ex); err != nil {
		return fmt.Errorf("sample: %w", err)
	}

	m.Eval() // sampling needs no gradients

	if block := m.Config().BlockSize(); opt.ctxSize > block {
		return fmt.Errorf("%w: ctx_size %d is more than the block_size %d of the model",
			ErrOption, opt.ctxSize, block)
	}

	prompt, err := Prompt(&opt, vocab, m.Config().VocabSize())
	if err != nil {
		return fmt.Errorf("sample: %w", err)
	}

	var (
		s = Samples{
			tw:     NewTokenWriter(opt.log, vocab),
			rep:    progress.NewReporter(opt.prog),
			prompt: prompt,
			n:      opt.numSamples,
			batch:  opt.batch > 1,
			ended:  0,
		}
		gen = GenOptions(ctx, &opt)
	)

	if !s.batch {
		gen = gen.WithToken(s.tw.Token)
	}

	return s.Write(ctx, m, gen)
}

// GenOptions gives the options of Generate for opt, with a new random source of the seed
// and the stop channel of ctx.
//
// Revisions:
//   - 2027-01-01 09:13: initial creation (from Run)
func GenOptions(ctx context.Context, opt *Options) gpt.GenerateOptions {
	return gpt.NewGenerateOptions(rand.New(rand.NewPCG(opt.seed, opt.seed))).
		WithMaxNewTokens(opt.maxNewTokens).
		WithTopK(opt.topK).
		WithTopP(opt.topP).
		WithRepeatPenalty(opt.penalty).
		WithTemperature(opt.temperature).
		WithContext(opt.ctxSize).
		WithShift(opt.ctxShift).
		WithBatch(opt.batch).
		WithStop(ctx.Done())
}

// LoadModel loads the model and its vocabulary: a GGUF file (extension .gguf) with its
// own vocabulary, or a model file of nanogpt_go with the vocabulary of its data set. The
// option vocab replaces the vocabulary of both. ex has the number of goroutines that read
// the file. A vocabulary with more tokens than the model gives ErrOption (ModelVocab).
//
// Revisions:
//   - 2026-12-19 00:19: initial creation
//   - 2026-12-19 10:31: quantized matrices, Q1_0, SWAR decoders, var blocks
//   - 2026-12-21 21:09: read and write GGUF files with several cores
//   - 2026-12-21 21:29: read the model file in parts, on several cores
//   - 2026-12-28 10:00: Close the model on an error
//   - 2027-01-01 08:01: the check of the size of the vocabulary (ModelVocab)
func LoadModel(opt *Options, ex gpt.Exec) (*gpt.GPT, *tokenizer.Vocab, error) {
	var (
		m       *gpt.GPT
		vocab   *tokenizer.Vocab
		dataset string
		err     error
	)

	load := gguf.NewLoadOptions(opt.model).WithThreads(ex.Threads())

	switch {
	case strings.HasSuffix(opt.model, GGUFExt) && opt.quant != "":
		m, vocab, err = gguf.LoadWith(load.WithFloat())
	case strings.HasSuffix(opt.model, GGUFExt):
		m, vocab, err = gguf.LoadWith(load)
	default:
		var info gpt.Info

		m, info, err = gpt.LoadWith(gpt.NewLoadOptions(opt.model).
			WithExec(ex).
			WithoutOptimizer())
		dataset = info.Dataset()
	}

	if err != nil {
		return nil, nil, err //nolint:wrapcheck // Run adds the command name
	}

	if err := QuantizeModel(m, opt.quant); err != nil {
		return nil, nil, errors.Join(err, m.Close())
	}

	if vocab == nil || opt.vocab != "" {
		vocab, err = ModelVocab(opt, m, dataset)
		if err != nil {
			return nil, nil, errors.Join(err, m.Close())
		}
	}

	return m, vocab, nil
}

// ModelVocab loads the vocabulary of the model m: the option vocab, or the vocabulary of the
// data set (tokenizer.VocabPath). A vocabulary with more tokens than m gives ErrOption: it is
// not the one of the training (train --vocab), for example vocab/gpt2.bin.
//
// Revisions:
//   - 2027-01-01 08:01: initial creation
func ModelVocab(opt *Options, m *gpt.GPT, dataset string) (*tokenizer.Vocab, error) {
	path := tokenizer.VocabPath(opt.vocab, dataset)

	vocab, err := tokenizer.LoadVocab(path)
	if err != nil {
		return nil, err //nolint:wrapcheck // it names the file: "load the vocabulary: ..."
	}

	if n := m.Config().VocabSize(); vocab.Size() > n {
		return nil, fmt.Errorf("%w: %s has %d tokens, the model %d: give the vocabulary "+
			"file of the training with --vocab", ErrOption, path, vocab.Size(), n)
	}

	return vocab, nil
}

// Validate checks the ranges of the options.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
//   - 2026-12-19 10:31: quantized matrices, Q1_0, SWAR decoders, var blocks
//   - 2026-12-28 03:00: the size of the context (ctx_size)
//   - 2027-01-01 00:10: the writer of the samples
//   - 2027-01-01 08:29: top p
//   - 2027-01-01 08:54: the repeat penalty
//   - 2027-01-01 16:04: the batch
func Validate(opt *Options) error {
	switch {
	case opt.log == nil:
		return fmt.Errorf("%w: no writer: make the options with NewOptions", ErrOption)
	case opt.batch < 1:
		return fmt.Errorf("%w: batch must be 1 or more", ErrOption)
	case opt.numSamples < 0 || opt.maxNewTokens < 0 || opt.topK < 0 || opt.ctxSize < 0:
		return fmt.Errorf("%w: num_samples, max_new_tokens, top_k, ctx_size must be >= 0",
			ErrOption)
	}

	if err := CheckDraw(opt); err != nil {
		return err
	}

	return CheckQuant(opt.quant)
}

// CheckDraw gives ErrOption for a temperature that is not more than 0, a top p that is not
// in (0, 1], or a repeat penalty that is not a float32 more than 0 (Validate).
//
// Revisions:
//   - 2027-01-01 08:54: initial creation (from Validate)
func CheckDraw(opt *Options) error {
	switch {
	case !(opt.temperature > 0):
		return fmt.Errorf("%w: temperature must be more than 0", ErrOption)
	case !(opt.topP > 0 && opt.topP <= 1):
		return fmt.Errorf("%w: top_p must be more than 0 and at most 1", ErrOption)
	case !(float32(opt.penalty) > 0 && opt.penalty <= math.MaxFloat32):
		return fmt.Errorf("%w: repetition_penalty must be more than 0 (a float32)",
			ErrOption)
	}

	return nil
}

// CheckQuant gives ErrOption for a quant value that is not "", f32, q8_0, q4_0 or q1_0
// (Validate).
//
// Revisions:
//   - 2027-01-01 08:29: initial creation (from Validate)
func CheckQuant(quant string) error {
	if quant == "" || quant == QuantF32 {
		return nil
	}

	if _, err := algo.ParseQKind(quant); err != nil {
		return fmt.Errorf("%w: quant %q (f32, q8_0, q4_0 or q1_0)", ErrOption, quant)
	}

	return nil
}

// QuantizeModel quantizes the matrices of m for a quant value of a kind ("q8_0", "q4_0",
// "q1_0"); "" and "f32" change nothing.
//
// Revisions:
//   - 2026-12-19 10:31: initial creation
func QuantizeModel(m *gpt.GPT, quant string) error {
	if quant == "" || quant == QuantF32 {
		return nil
	}

	kind, err := algo.ParseQKind(quant)
	if err != nil {
		return fmt.Errorf("quant: %w", err)
	}

	if err := m.Quantize(kind); err != nil {
		return fmt.Errorf("quantize the model: %w", err)
	}

	return nil
}

// ParseOptions reads the options of the command line.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
//   - 2026-12-19 00:19: GGUF export and inference
//   - 2026-12-19 10:31: quantized matrices, Q1_0, SWAR decoders, var blocks
//   - 2026-12-28 03:00: the size of the context (ctx_size)
//   - 2026-12-28 05:00: the flags in one var block, the context shift (ctx_shift)
//   - 2027-01-01 08:29: top p (top_p)
//   - 2027-01-01 08:54: the repeat penalty (repetition_penalty)
func ParseOptions(args []string) (Options, error) {
	fs := flag.NewFlagSet("sample", flag.ContinueOnError)

	// The flags: the model and the prompt, then the samples, then the context.
	var (
		outDir      = fs.String("out_dir", "out", "folder of ckpt.bin (init_from=resume)")
		initFrom    = fs.String("init_from", Resume, "resume, a model file or a GGUF file")
		vocab       = fs.String("vocab", "", "vocabulary (default vocab/<dataset>.bin)")
		quant       = fs.String("quant", "", "f32, q8_0, q4_0, q1_0 (default: as in file)")
		start       = fs.String("start", DefaultPrompt, "prompt text, or FILE:<path>")
		startIDs    = fs.String("start_ids", "", "prompt token ids, for example 15496,11")
		numSamples  = fs.Int("num_samples", DefaultSamples, "number of samples")
		newTokens   = fs.Int("max_new_tokens", DefaultNewTokens, "tokens in each sample")
		temperature = fs.Float64("temperature", DefaultTemperature, "more than 0")
		topK        = fs.Int("top_k", DefaultTopK, "keep the top_k tokens; 0 keeps all")
		topP        = fs.Float64("top_p", DefaultTopP, "keep top_p probability (1: all)")
		penalty     = fs.Float64("repetition_penalty", DefaultPenalty, ">1: fewer repeats")
		seed        = fs.Uint64("seed", DefaultSeed, "seed of the random numbers")
		ctxSize     = fs.Int("ctx_size", 0, "positions the model sees (0: block_size)")
		ctxShift    = fs.Bool("ctx_shift", false, "keep the last half of a full window")
		batch       = fs.Int("batch", 1, "samples in one batch (other text for a seed)")
	)

	if err := fs.Parse(args); err != nil {
		return NewOptions(""), fmt.Errorf("sample: %w", err)
	}

	model := *initFrom
	if model == Resume {
		model = filepath.Join(*outDir, ModelFile)
	}

	opt := NewOptions(model).
		WithVocab(*vocab).
		WithQuant(*quant).
		WithSamples(*numSamples, *newTokens).
		WithTemperature(*temperature).
		WithTopK(*topK).
		WithTopP(*topP).
		WithRepeatPenalty(*penalty).
		WithSeed(*seed).
		WithContext(*ctxSize).
		WithShift(*ctxShift).
		WithBatch(*batch)

	if fs.NArg() > 0 {
		return opt, fmt.Errorf("%w: unexpected argument %q", ErrOption, fs.Arg(0))
	}

	var err error
	if *startIDs != "" {
		opt.promptIDs, err = ParseIDs(*startIDs)
	} else {
		opt.prompt, err = ReadPrompt(*start)
	}

	if err != nil {
		return opt, fmt.Errorf("sample: %w", err)
	}

	return opt, nil
}

// Prompt gives the token ids of the prompt. Each id must be less than vocabSize.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func Prompt(opt *Options, vocab *tokenizer.Vocab, vocabSize int) ([]int32, error) {
	ids := opt.promptIDs

	if ids == nil {
		var err error
		if ids, err = vocab.Encode(opt.prompt); err != nil {
			return nil, fmt.Errorf("encode the prompt: %w", err)
		}
	}

	if len(ids) == 0 {
		return nil, fmt.Errorf("%w: the prompt has no tokens", ErrPrompt)
	}

	for _, id := range ids {
		if id < 0 || int(id) >= vocabSize {
			return nil, fmt.Errorf("%w: token id %d is not in 0..%d", ErrPrompt, id,
				vocabSize-1)
		}
	}

	return ids, nil
}

// ReadPrompt gives the prompt of the option start: the text, or the content of a file if it
// starts with FILE:.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func ReadPrompt(start string) (string, error) {
	name, ok := strings.CutPrefix(start, FilePrefix)
	if !ok {
		return start, nil
	}

	raw, err := os.ReadFile(name)
	if err != nil {
		return "", fmt.Errorf("read the prompt: %w", err)
	}

	return string(raw), nil
}

// ParseIDs reads a list of token ids separated by commas.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
//   - 2026-12-19 10:31: quantized matrices, Q1_0, SWAR decoders, var blocks
func ParseIDs(list string) ([]int32, error) {
	var (
		fields = strings.Split(list, ",")
		ids    = make([]int32, 0, len(fields))
	)

	for _, f := range fields {
		n, err := strconv.ParseInt(strings.TrimSpace(f), 10, 32)
		if err != nil {
			return nil, fmt.Errorf("%w: start_ids: %w", ErrPrompt, err)
		}

		ids = append(ids, int32(n))
	}

	return ids, nil
}

// Samples writes the n samples of Run with tw: the prompt, the new tokens, and after each
// sample a new line, the separator line and a progress value to rep. In a batch (batch) the
// whole text of each sample goes at the end of the batch; ended counts the samples of End.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation (WriteSamples)
//   - 2026-12-28 08:30: the errors of the model
//   - 2027-01-01 07:21: the progress values (rep)
//   - 2027-01-01 09:13: next writes the sample (each token when it is ready)
//   - 2027-01-01 09:36: a type for GenerateSamples (the prompt one time)
//   - 2027-01-01 16:04: the samples of a batch (batch, ended)
type Samples struct {
	tw     *TokenWriter
	rep    *progress.Reporter
	prompt []int32
	n      int
	batch  bool
	ended  int
}

// Write writes the samples of m with gen (its WithToken is s.tw.Token, not in a batch):
// GenerateSamples runs the prompt one time, and End ends each sample. When ctx ends it gives
// the cause of ctx. The text of the samples that stopped is written too (Rest).
//
// Revisions:
//   - 2027-01-01 09:36: initial creation (from Run)
//   - 2027-01-01 16:04: a batch (the text at the end, Rest)
func (s *Samples) Write(ctx context.Context, m *gpt.GPT, gen gpt.GenerateOptions) error {
	var (
		err  error
		seqs [][]int32
	)

	if s.n > 0 && !s.batch {
		err = s.tw.Tokens(s.prompt)
	}

	if err == nil {
		seqs, err = m.GenerateSamples(s.prompt, s.n, gen, s.End)
	}

	if end := s.Rest(seqs); err == nil {
		err = end
	}

	switch {
	case errors.Is(err, gpt.ErrStopped):
		return fmt.Errorf("sample: %w", context.Cause(ctx))
	case err != nil:
		return fmt.Errorf("sample: %w", err)
	}

	return nil
}

// End is the function of GenerateSamples after sample i: it writes the text of the sample in
// a batch, else the bytes that wait, then a new line and the separator line, sends the
// progress value, and writes the prompt of the next sample (not in a batch).
//
// Revisions:
//   - 2027-01-01 09:36: initial creation (from WriteSamples)
//   - 2027-01-01 16:04: a batch (the whole text of seq)
func (s *Samples) End(i int, seq []int32) error {
	s.ended = i + 1

	if s.batch {
		if err := s.tw.Tokens(seq); err != nil {
			return err
		}
	}

	if err := s.tw.Flush(); err != nil {
		return err
	}

	if _, err := fmt.Fprintf(s.tw.w, "\n%s\n", Separator); err != nil {
		return fmt.Errorf("write: %w", err)
	}

	v := progress.New(progress.StepSample, progress.UnitSamples, int64(i+1), int64(s.n))
	if err := s.rep.Send(v); err != nil {
		return fmt.Errorf("progress: %w", err)
	}

	if i+1 < s.n && !s.batch {
		return s.tw.Tokens(s.prompt)
	}

	return nil
}

// Rest writes what End did not write when GenerateSamples stops: the bytes that wait, and in
// a batch the text of each sample of seqs after the ended samples, each with a new line and
// the separator line.
//
// Revisions:
//   - 2027-01-01 16:04: initial creation
func (s *Samples) Rest(seqs [][]int32) error {
	if !s.batch || s.ended >= len(seqs) {
		return s.tw.Flush()
	}

	for _, seq := range seqs[s.ended:] {
		if err := s.tw.Tokens(seq); err != nil {
			return err
		}

		if err := s.tw.Flush(); err != nil {
			return err
		}

		if _, err := fmt.Fprintf(s.tw.w, "\n%s\n", Separator); err != nil {
			return fmt.Errorf("write: %w", err)
		}
	}

	return nil
}
