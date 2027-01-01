// Package internal is the code of package check.
//
// No benchmark: a tool that compares the model with PyTorch; package gpt has the benchmarks of the
// work.
package internal

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"math"
	"os"
	"slices"

	"github.com/thebagchi/jexp/nn/nanogpt_go/gpt"
	"github.com/thebagchi/jexp/nn/nanogpt_go/internal/progress"
)

// CheckFormat and CheckVersion are the values of "format" and "version" in a reference
// file.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
const (
	CheckFormat  = "nanogpt_go check"
	CheckVersion = 2
)

// TolForward is the tolerance of the logits and of the AdamW losses.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
const (
	TolForward = 1e-5
)

// TolLoss is the tolerance of the loss of one forward pass.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
const (
	TolLoss = 1e-6
)

// TolGrad is the tolerance of the gradients and of the gradient norms.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
const (
	TolGrad = 1e-4
)

// ResultOK and ResultFail are the words at the end of each result line.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
const (
	ResultOK   = "ok"
	ResultFail = "FAIL"
)

// ErrUsage is the error when no file is given.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
var (
	ErrUsage = errors.New("usage: nanogpt_go check <file> [<file> ...]")
)

// ErrFormat is the error for a file that is not a reference file.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
var (
	ErrFormat = errors.New("not a check file")
)

// ErrFailed is the error when one or more comparisons fail.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
var (
	ErrFailed = errors.New("comparisons FAILED")
)

// Data is the content of a reference file: the model size, the batch, the settings of
// AdamW, the start values, and the results of PyTorch.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
type Data struct {
	cfg    gpt.Config
	b, t   int
	adamw  AdamW
	params []float32
	x, y   []int32
	logits []float32
	loss   float32
	grads  []float32
	losses []float32
	norms  []float32
}

// AdamW are the settings of the AdamW steps.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
type AdamW struct {
	learningRate, weightDecay, beta1, beta2, gradClip float64
}

// Fields are the values of the JSON object of a reference file, by name. err is the first
// error of Read.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
type Fields struct {
	values map[string]json.RawMessage
	err    error
}

// Checker counts the failed comparisons and prints one line for each comparison to out.
// ex has the goroutines and the kernel set of the model.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
type Checker struct {
	out    io.Writer
	err    error
	failed int
	ex     gpt.Exec
}

// Options are the settings of the command: the reference files, the writer of the result
// lines and the function of the progress values.
//
// Revisions:
//   - 2027-01-01 00:10: initial creation
//   - 2027-01-01 07:21: the progress values (prog)
type Options struct {
	files []string
	log   io.Writer
	prog  progress.Func
}

// NewOptions gives the options to compare the Go model with the reference files, with the
// result lines on standard output, and no progress values.
//
// Revisions:
//   - 2027-01-01 00:10: initial creation
//   - 2027-01-01 07:21: no progress values
func NewOptions(files ...string) Options {
	return Options{files: slices.Clone(files), log: os.Stdout, prog: nil}
}

// WithProgress gives o with the function of the progress values: StepCheck, the files that
// are done, after each file; nil for none.
//
// Revisions:
//   - 2027-01-01 07:21: initial creation
func (o Options) WithProgress(f progress.Func) Options {
	o.prog = f

	return o
}

// WithLog gives o with the writer of the result lines; nil for none.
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

// RunArgs compares the Go model with each reference file of the command line (files), with
// the result lines on standard output (Run).
//
// Revisions:
//   - 2027-01-01 00:10: initial creation (the Run of the command line)
func RunArgs(ctx context.Context, files []string, ex gpt.Exec) error {
	return Run(ctx, NewOptions(files...), ex)
}

// Run compares the Go model with each reference file. ex has the goroutines and the kernel
// set of the model. When ctx ends it stops before the next file and gives the cause of ctx.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
//   - 2026-12-28 12:00: the context (stop at the next step)
//   - 2027-01-01 00:10: the options (the files and the writer of the result lines)
//   - 2027-01-01 07:21: the progress values
func Run(ctx context.Context, opt Options, ex gpt.Exec) error {
	switch {
	case len(opt.files) == 0:
		return ErrUsage
	case opt.log == nil:
		return fmt.Errorf("check: %w: no writer: use NewOptions", ErrUsage)
	}

	var (
		c   = &Checker{out: opt.log, err: nil, failed: 0, ex: ex}
		rep = progress.NewReporter(opt.prog)
	)

	for i, path := range opt.files {
		if ctx.Err() != nil {
			return fmt.Errorf("check: before %s: %w", path, context.Cause(ctx))
		}

		if err := c.RunFile(path); err != nil {
			return err
		}

		v := progress.New(progress.StepCheck, progress.UnitFiles, int64(i+1),
			int64(len(opt.files)))
		if err := rep.Send(v); err != nil {
			return fmt.Errorf("check: %w", err)
		}
	}

	if c.failed > 0 {
		return fmt.Errorf("check: %d %w", c.failed, ErrFailed)
	}

	c.Printf("check: all comparisons passed\n")

	return c.err
}

// Printf writes formatted text to c.out; it keeps the first write error in c.err.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func (c *Checker) Printf(format string, args ...any) {
	if _, err := fmt.Fprintf(c.out, format, args...); err != nil && c.err == nil {
		c.err = fmt.Errorf("write the result: %w", err)
	}
}

// Compare prints one result line; the test passes if the difference is at most
// tol * (1 + the largest reference value).
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func (c *Checker) Compare(name string, got, want []float32, tol float64) {
	maxDiff, maxRef := Diff(got, want)
	result := ResultOK

	if maxDiff > tol*(1+maxRef) {
		result = ResultFail
		c.failed++
	}

	c.Printf("  %-22s %10d  max|ref| %10.4g  max diff %10.3g  %s\n",
		name, len(want), maxRef, maxDiff, result)
}

// Read puts the value with the name key into dst, unless an earlier Read failed.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func (f *Fields) Read(key string, dst any) {
	if f.err != nil {
		return
	}

	value, ok := f.values[key]
	if !ok {
		f.err = fmt.Errorf("%w: no %q", ErrFormat, key)

		return
	}

	if err := json.Unmarshal(value, dst); err != nil {
		f.err = fmt.Errorf("%w: %q: %w", ErrFormat, key, err)
	}
}

// ReadFile reads a reference file.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func ReadFile(path string) (*Data, error) {
	raw, err := os.ReadFile(path)
	if err != nil {
		return nil, fmt.Errorf("read the reference file: %w", err)
	}

	d, err := ParseData(raw)
	if err != nil {
		return nil, fmt.Errorf("%s: %w", path, err)
	}

	return d, nil
}

// ParseData reads the JSON text of a reference file.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func ParseData(raw []byte) (*Data, error) {
	f := &Fields{values: nil, err: nil}
	if err := json.Unmarshal(raw, &f.values); err != nil {
		return nil, fmt.Errorf("%w: %w", ErrFormat, err)
	}

	var (
		format  string
		version int
	)

	f.Read("format", &format)
	f.Read("version", &version)

	if f.err == nil && (format != CheckFormat || version != CheckVersion) {
		return nil, fmt.Errorf("%w: format %q, version %d", ErrFormat, format, version)
	}

	d := new(Data)
	d.ReadSettings(f)
	d.ReadArrays(f)

	if f.err != nil {
		return nil, f.err
	}

	return d, d.CheckSizes()
}

// ReadSettings reads the size of the model and of the batch, and the settings of AdamW.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func (d *Data) ReadSettings(f *Fields) {
	var (
		blockSize, vocabSize, nLayer, nHead, nEmbd int
		bias                                       bool
	)

	f.Read("block_size", &blockSize)
	f.Read("vocab_size", &vocabSize)
	f.Read("n_layer", &nLayer)
	f.Read("n_head", &nHead)
	f.Read("n_embd", &nEmbd)
	f.Read("bias", &bias)
	f.Read("batch_size", &d.b)
	f.Read("seq_len", &d.t)
	f.Read("learning_rate", &d.adamw.learningRate)
	f.Read("weight_decay", &d.adamw.weightDecay)
	f.Read("beta1", &d.adamw.beta1)
	f.Read("beta2", &d.adamw.beta2)
	f.Read("grad_clip", &d.adamw.gradClip)

	d.cfg = gpt.NewConfig(blockSize, vocabSize).
		WithLayers(nLayer, nHead, nEmbd).
		WithBias(bias)
}

// ReadArrays reads the tokens, the start values and the results of PyTorch.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func (d *Data) ReadArrays(f *Fields) {
	f.Read("x", &d.x)
	f.Read("y", &d.y)
	f.Read("logits", &d.logits)
	f.Read("loss", &d.loss)
	f.Read("adamw_losses", &d.losses)
	f.Read("adamw_norms", &d.norms)

	d.params = f.ReadTensors("params", d.cfg)
	d.grads = f.ReadTensors("grads", d.cfg)
}

// ReadTensors reads an object with one list for each tensor, and gives all tensors in one
// slice, in the order of the parameter memory.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func (f *Fields) ReadTensors(key string, cfg gpt.Config) []float32 {
	var (
		tensors map[string][]float32
		all     []float32
	)

	f.Read(key, &tensors)

	if f.err != nil {
		return nil
	}

	for i, n := range gpt.TensorSizes(cfg) {
		name := gpt.TensorName(i)
		if len(tensors[name]) != n {
			f.err = fmt.Errorf("%w: %s: %q has %d values, not %d",
				ErrFormat, key, name, len(tensors[name]), n)

			return nil
		}

		all = append(all, tensors[name]...)
	}

	return all
}

// CheckSizes gives an error when a list does not have the size of the batch or of the
// AdamW steps.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func (d *Data) CheckSizes() error {
	bt := d.b * d.t

	if len(d.x) != bt || len(d.y) != bt || len(d.logits) != bt*d.cfg.VocabSize() {
		return fmt.Errorf("%w: the batch size does not fit x, y or logits", ErrFormat)
	}

	if len(d.losses) != len(d.norms) {
		return fmt.Errorf("%w: %d AdamW losses, but %d norms",
			ErrFormat, len(d.losses), len(d.norms))
	}

	return nil
}

// RunFile runs all comparisons for one reference file; it adds the failures to c.failed.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
//   - 2026-12-28 08:30: the errors of the model
//   - 2026-12-28 10:00: Close the model
func (c *Checker) RunFile(path string) error {
	d, err := ReadFile(path)
	if err != nil {
		return err
	}

	cfg := d.cfg

	m, err := gpt.New(cfg)
	if err != nil {
		return fmt.Errorf("check: %w", err)
	}

	defer func() {
		_ = m.Close()
	}()

	if err := m.Apply(c.ex); err != nil {
		return fmt.Errorf("check: %w", err)
	}

	c.Printf("%s\n", path)
	c.Printf("  config: block_size %d, vocab_size %d, n_layer %d, n_head %d, n_embd %d, "+
		"bias %v; B %d, T %d\n", cfg.BlockSize(), cfg.VocabSize(), cfg.NLayer(),
		cfg.NHead(),
		cfg.NEmbd(), cfg.Bias(), d.b, d.t)
	c.Printf("  %d threads, kernels %s\n", m.Threads(), m.Kernels())

	copy(m.Params(), d.params)

	if err := c.CheckForwardBackward(m, d); err != nil {
		return fmt.Errorf("check: %w", err)
	}

	if err := c.CheckAdamW(m, d); err != nil {
		return fmt.Errorf("check: %w", err)
	}

	return nil
}

// CheckForwardBackward compares the logits, the loss and the gradients of one pass.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
//   - 2026-12-28 08:30: the errors of the model
func (c *Checker) CheckForwardBackward(m *gpt.GPT, d *Data) error {
	b, t, vocab := d.b, d.t, d.cfg.VocabSize()

	// forward pass with targets: all logits and the loss
	loss, err := m.Forward(d.x, d.y, b, t)
	if err != nil {
		return err
	}

	c.Compare("logits", m.Logits()[:b*t*vocab], d.logits, TolForward)
	c.Compare("loss", []float32{loss}, []float32{d.loss}, TolLoss)

	// backward pass: the gradient of the mean loss for each tensor
	if err := m.ZeroGrad(); err != nil {
		return err
	}

	if err := m.Backward(1 / float32(b*t)); err != nil {
		return err
	}

	off := 0

	for i, n := range gpt.TensorSizes(m.Config()) {
		if n > 0 {
			name := "grad " + gpt.TensorName(i)
			c.Compare(name, m.Grads()[off:off+n], d.grads[off:off+n], TolGrad)
		}

		off += n
	}

	// forward pass without targets: only the logits of the last position of each row
	if _, err := m.Forward(d.x, nil, b, t); err != nil {
		return err
	}

	last := make([]float32, 0, b*vocab)
	for row := range b {
		last = append(last, d.logits[(row*t+t-1)*vocab:(row*t+t)*vocab]...)
	}

	c.Compare("logits (last position)", m.Logits()[:b*vocab], last, TolForward)

	return nil
}

// CheckAdamW runs the AdamW steps with gradient clip from the same start values, and
// compares the losses and the gradient norms.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
//   - 2026-12-19 10:31: quantized matrices, Q1_0, SWAR decoders, var blocks
//   - 2026-12-28 08:30: the errors of the model
func (c *Checker) CheckAdamW(m *gpt.GPT, d *Data) error {
	var (
		h     = d.adamw
		adamW = gpt.NewAdamW(h.learningRate).
			WithBetas(h.beta1, h.beta2).
			WithWeightDecay(h.weightDecay)
		losses = make([]float32, len(d.losses))
		norms  = make([]float32, len(d.norms))
	)

	copy(m.Params(), d.params)

	for s := range losses {
		loss, norm, err := AdamStep(m, d, adamW)
		if err != nil {
			return err
		}

		losses[s], norms[s] = loss, float32(norm)
	}

	c.Compare("AdamW step losses", losses, d.losses, TolForward)
	c.Compare("AdamW grad norms", norms, d.norms, TolGrad)
	c.Printf("  step  loss Go     loss PyTorch  norm Go    norm PyTorch\n")

	for s := range losses {
		c.Printf("  %4d  %.6f    %.6f      %.6f   %.6f\n",
			s, losses[s], d.losses[s], norms[s], d.norms[s])
	}

	return nil
}

// AdamStep runs one AdamW step of CheckAdamW on the batch of d, with the gradient clip of
// d, and gives the loss and the gradient norm before the clip.
//
// Revisions:
//   - 2026-12-28 08:30: initial creation (from CheckAdamW)
func AdamStep(m *gpt.GPT, d *Data, adamW gpt.AdamW) (float32, float64, error) {
	if err := m.ZeroGrad(); err != nil {
		return 0, 0, err
	}

	loss, err := m.Forward(d.x, d.y, d.b, d.t)
	if err != nil {
		return 0, 0, err
	}

	if err := m.Backward(1 / float32(d.b*d.t)); err != nil {
		return 0, 0, err
	}

	norm := m.ClipGradNorm(d.adamw.gradClip)

	return loss, norm, m.Update(adamW)
}

// Diff gives the largest absolute difference and the largest absolute reference value.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func Diff(got, want []float32) (float64, float64) {
	var maxDiff, maxRef float64

	for i := range want {
		maxDiff = max(maxDiff, math.Abs(float64(got[i])-float64(want[i])))
		maxRef = max(maxRef, math.Abs(float64(want[i])))
	}

	return maxDiff, maxRef
}
