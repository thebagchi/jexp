// Package internal is the code of package bench.
//
// No benchmark: the bench command measures the speed of the model itself; package gpt has the
// benchmarks of the work.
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
	"runtime"
	"runtime/pprof"
	"slices"
	"strconv"
	"strings"
	"time"

	"github.com/thebagchi/jexp/nn/nanogpt_go/gpt"
	"github.com/thebagchi/jexp/nn/nanogpt_go/internal/progress"
)

// Defaults: the CPU example of the nanoGPT README.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
const (
	DefLayers    = 4
	DefHeads     = 4
	DefEmbd      = 128
	DefBlockSize = 64
	DefBatchSize = 12
	DefVocabSize = 65
	DefIters     = 20
	DefWarmup    = 3
	DefSeed      = 1337
)

// FlopsPerParam is the number of FLOPs per parameter and per token for the forward and
// the backward pass; FlopsAttention is the factor of the attention FLOPs, as
// estimate_mfu in model.py: 6*N + 12*L*C*T for each token.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
const (
	FlopsPerParam  = 6
	FlopsAttention = 12
)

// Units for the report.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
const (
	MsPerSecond = 1e3
	PerGiga     = 1e9
	PerMillion  = 1e6
	BytesPerMiB = 1 << 20
)

// AdamW settings of the benchmark (the values do not change the speed).
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
const (
	BenchLR    = 1e-3
	BenchBeta1 = 0.9
	BenchBeta2 = 0.99
	BenchWD    = 0.1
)

// ErrOption is the error for an option value that is not correct.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
var (
	ErrOption = errors.New("bad option")
)

// Options are the size of the model and the settings of the measurement. Without threads or
// kernels, the measurement uses the values of gpt.Exec.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
//   - 2027-01-01 00:10: the writer of the table (log)
//   - 2027-01-01 07:21: the progress values (prog)
type Options struct {
	cfg           gpt.Config
	batch         int
	iters, warmup int
	threads       []int
	kernels       []string
	profile       string
	log           io.Writer
	prog          progress.Func
}

// Times are the durations of the parts of the iterations.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
type Times struct {
	forward, backward, update, iter []time.Duration
}

// NewOptions gives the options to measure a model of the size cfg with a batch size, with the
// table on standard output.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
//   - 2027-01-01 00:10: the table on standard output
//   - 2027-01-01 07:21: no progress values
func NewOptions(cfg gpt.Config, batchSize int) Options {
	return Options{
		cfg:     cfg,
		batch:   batchSize,
		iters:   DefIters,
		warmup:  DefWarmup,
		threads: nil,
		kernels: nil,
		profile: "",
		log:     os.Stdout,
		prog:    nil,
	}
}

// WithIters gives o with the number of measured iterations and the number of iterations
// before the measurement. The default is 20, 3.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func (o Options) WithIters(iters, warmup int) Options {
	o.iters, o.warmup = iters, warmup

	return o
}

// WithThreads gives o with a measurement for each thread count.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func (o Options) WithThreads(counts ...int) Options {
	o.threads = counts

	return o
}

// WithKernels gives o with a measurement for each kernel set, for example "neon", "go".
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func (o Options) WithKernels(names ...string) Options {
	o.kernels = names

	return o
}

// WithLog gives o with the writer of the table; nil for none.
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

// WithProgress gives o with the function of the progress values: StepBench, the
// measurements (kernel sets times thread counts) that are done, after each one; nil for none.
//
// Revisions:
//   - 2027-01-01 07:21: initial creation
func (o Options) WithProgress(f progress.Func) Options {
	o.prog = f

	return o
}

// WithProfile gives o with a file for the CPU profile (go tool pprof).
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func (o Options) WithProfile(path string) Options {
	o.profile = path

	return o
}

// RunArgs reads the command line arguments and measures the speed until ctx ends.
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

// Run writes one result line for each kernel set and thread count to the writer of the log
// (WithLog), until ctx ends.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
//   - 2026-12-28 08:30: the errors of the model
//   - 2026-12-28 10:00: Close the model
//   - 2026-12-28 12:00: the context (stop at the next step)
//   - 2027-01-01 00:10: the writer of the log (WithLog)
//   - 2027-01-01 07:21: the progress values (WithProgress); MeasureWith
func Run(ctx context.Context, opt Options, ex gpt.Exec) error {
	if err := Validate(&opt); err != nil {
		return err
	}

	m, err := gpt.New(opt.cfg)
	if err != nil {
		return fmt.Errorf("bench: %w", err)
	}

	defer func() {
		_ = m.Close()
	}()

	m.InitWeights(DefSeed)

	var (
		out    = &Writer{w: opt.log, err: nil}
		rep    = progress.NewReporter(opt.prog)
		names  = KernelNames(&opt, ex)
		counts = ThreadCounts(&opt, ex)
		total  = int64(len(names) * len(counts))
	)

	out.Header(m, opt)

	if opt.profile != "" {
		stop, err := StartProfile(opt.profile)
		if err != nil {
			return err
		}

		defer stop()
	}

	for i, name := range names {
		for k, n := range counts {
			times, err := MeasureWith(ctx, m, opt, ex.WithThreads(n).WithKernels(name))
			if err != nil {
				return fmt.Errorf("bench: %w", err)
			}

			out.Result(m, opt, times)

			if err := SendDone(rep, int64(i*len(counts)+k+1), total); err != nil {
				return fmt.Errorf("bench: %w", err)
			}
		}
	}

	return out.err
}

// SendDone sends the progress value of done of total measurements (StepBench) to rep.
//
// Revisions:
//   - 2027-01-01 07:21: initial creation
func SendDone(rep *progress.Reporter, done, total int64) error {
	v := progress.New(progress.StepBench, progress.UnitMeasurements, done, total)
	if err := rep.Send(v); err != nil {
		return fmt.Errorf("progress: %w", err)
	}

	return nil
}

// MeasureWith applies ex (the threads and the kernel set) to m and measures the iterations
// of opt (Measure).
//
// Revisions:
//   - 2027-01-01 07:21: initial creation (from Run)
func MeasureWith(ctx context.Context, m *gpt.GPT, opt Options, ex gpt.Exec) (Times, error) {
	if err := m.Apply(ex); err != nil {
		var zero Times

		return zero, fmt.Errorf("apply: %w", err)
	}

	return Measure(ctx, m, opt)
}

// Validate checks the ranges of the options.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
//   - 2027-01-01 00:10: the writer of the log
func Validate(opt *Options) error {
	c := opt.cfg

	switch {
	case opt.log == nil:
		return fmt.Errorf("%w: no log writer: make the options with NewOptions", ErrOption)
	case min(c.NLayer(), c.NHead(), c.NEmbd(), c.BlockSize(), c.VocabSize()) < 1,
		min(opt.batch, opt.iters) < 1:
		return fmt.Errorf("%w: the sizes and iters must be 1 or more", ErrOption)
	case c.NEmbd()%c.NHead() != 0:
		return fmt.Errorf("%w: n_embd is not a multiple of n_head", ErrOption)
	case opt.warmup < 0:
		return fmt.Errorf("%w: warmup must be 0 or more", ErrOption)
	}

	for _, n := range opt.threads {
		if n < 1 {
			return fmt.Errorf("%w: thread count %d", ErrOption, n)
		}
	}

	return nil
}

// ParseOptions reads the options of the command line.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
//   - 2026-12-19 10:31: quantized matrices, Q1_0, SWAR decoders, var blocks
func ParseOptions(args []string) (Options, error) {
	fs := flag.NewFlagSet("bench", flag.ContinueOnError)

	// The flags: the size of the model, then the measurement.
	var (
		nLayer      = fs.Int("n_layer", DefLayers, "number of layers")
		nHead       = fs.Int("n_head", DefHeads, "number of heads")
		nEmbd       = fs.Int("n_embd", DefEmbd, "width")
		blockSize   = fs.Int("block_size", DefBlockSize, "sequence length")
		vocabSize   = fs.Int("vocab_size", DefVocabSize, "vocabulary size")
		bias        = fs.Bool("bias", false, "bias in the linear layers and layernorms")
		batch       = fs.Int("batch_size", DefBatchSize, "batch size")
		iters       = fs.Int("iters", DefIters, "measured iterations")
		warmup      = fs.Int("warmup", DefWarmup, "iterations before the measurement")
		sweep       = fs.String("sweep", "", "thread counts, for example 1,2,4,6")
		profile     = fs.String("cpuprofile", "", "write a CPU profile (go tool pprof)")
		kernelSweep = fs.String("kernel_sweep", "", "kernel sets, for example neon,go")
	)

	if err := fs.Parse(args); err != nil {
		return Options{}, fmt.Errorf("bench: %w", err)
	}

	if fs.NArg() > 0 {
		return Options{}, fmt.Errorf("%w: unexpected argument %q", ErrOption, fs.Arg(0))
	}

	var (
		cfg = gpt.NewConfig(*blockSize, *vocabSize).
			WithLayers(*nLayer, *nHead, *nEmbd).
			WithBias(*bias)
		opt = NewOptions(cfg, *batch).WithIters(*iters, *warmup).WithProfile(*profile)
	)

	if *kernelSweep != "" {
		opt.kernels = strings.Split(*kernelSweep, ",")
	}

	if *sweep != "" {
		counts, err := ParseCounts(*sweep)
		if err != nil {
			return opt, err
		}

		opt.threads = counts
	}

	return opt, nil
}

// ParseCounts reads a list of thread counts separated by commas.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
//   - 2026-12-19 10:31: quantized matrices, Q1_0, SWAR decoders, var blocks
func ParseCounts(list string) ([]int, error) {
	var (
		fields = strings.Split(list, ",")
		counts = make([]int, 0, len(fields))
	)

	for _, f := range fields {
		n, err := strconv.Atoi(strings.TrimSpace(f))
		if err != nil {
			return nil, fmt.Errorf("%w: sweep value %q", ErrOption, f)
		}

		counts = append(counts, n)
	}

	return counts, nil
}

// KernelNames gives the kernel sets to measure: those of the options, else the one of ex (""
// is the best set of this CPU).
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func KernelNames(opt *Options, ex gpt.Exec) []string {
	if len(opt.kernels) > 0 {
		return opt.kernels
	}

	return []string{ex.Kernels()}
}

// ThreadCounts gives the thread counts to measure: those of the options, else the one of ex,
// else the default of the model (one for each CPU).
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func ThreadCounts(opt *Options, ex gpt.Exec) []int {
	switch {
	case len(opt.threads) > 0:
		return opt.threads
	case ex.Threads() > 0:
		return []int{ex.Threads()}
	}

	return []int{runtime.NumCPU()}
}

// Measure runs warmup + iters training iterations and gives the times of the measured
// iterations. When ctx ends it stops after the iteration and gives the cause of ctx.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
//   - 2026-12-28 08:30: the errors of the model
//   - 2026-12-28 12:00: the context (stop at the next step)
func Measure(ctx context.Context, m *gpt.GPT, opt Options) (Times, error) {
	b, t := opt.batch, opt.cfg.BlockSize()
	rng := rand.New(rand.NewPCG(DefSeed, DefSeed))
	x, y := make([]int32, b*t), make([]int32, b*t)

	vocab := ToInt32(opt.cfg.VocabSize())

	for i := range x {
		x[i], y[i] = rng.Int32N(vocab), rng.Int32N(vocab)
	}

	adamW := gpt.NewAdamW(BenchLR).
		WithBetas(BenchBeta1, BenchBeta2).
		WithWeightDecay(BenchWD)

	var r Times

	for it := range opt.warmup + opt.iters {
		if ctx.Err() != nil {
			return r, fmt.Errorf("iteration %d: %w", it, context.Cause(ctx))
		}

		t0 := time.Now()

		ts, err := Step(m, opt, [2][]int32{x, y}, adamW)
		if err != nil {
			return r, err
		}

		if it >= opt.warmup {
			r.forward = append(r.forward, ts[0].Sub(t0))
			r.backward = append(r.backward, ts[1].Sub(ts[0]))
			r.update = append(r.update, ts[2].Sub(ts[1]))
			r.iter = append(r.iter, ts[2].Sub(t0))
		}
	}

	return r, nil
}

// Step runs one training iteration on the inputs xy[0] and the targets xy[1] (batch rows
// of block_size tokens), and gives the times at the end of the forward pass, of the
// backward pass and of the update.
//
// Revisions:
//   - 2026-12-28 08:30: initial creation (from Measure)
func Step(m *gpt.GPT, opt Options, xy [2][]int32, adamW gpt.AdamW) ([3]time.Time, error) {
	var (
		ts   [3]time.Time
		b, t = opt.batch, opt.cfg.BlockSize()
	)

	if _, err := m.Forward(xy[0], xy[1], b, t); err != nil {
		return ts, err
	}

	ts[0] = time.Now()

	if err := m.ZeroGrad(); err != nil {
		return ts, err
	}

	if err := m.Backward(1 / float32(b*t)); err != nil {
		return ts, err
	}

	m.ClipGradNorm(1)

	ts[1] = time.Now()

	if err := m.Update(adamW); err != nil {
		return ts, err
	}

	ts[2] = time.Now()

	return ts, nil
}

// StartProfile starts the CPU profile; the returned function stops it.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func StartProfile(path string) (func(), error) {
	f, err := os.Create(path)
	if err != nil {
		return nil, fmt.Errorf("bench: cpuprofile: %w", err)
	}

	if err := pprof.StartCPUProfile(f); err != nil {
		_ = f.Close()

		return nil, fmt.Errorf("bench: cpuprofile: %w", err)
	}

	return func() {
		pprof.StopCPUProfile()

		_ = f.Close()
	}, nil
}

// Writer writes the report; it keeps the first write error.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
type Writer struct {
	w   io.Writer
	err error
}

// Printf writes to the output.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func (w *Writer) Printf(format string, args ...any) {
	if _, err := fmt.Fprintf(w.w, format, args...); err != nil && w.err == nil {
		w.err = fmt.Errorf("bench: write: %w", err)
	}
}

// Header writes the model size and the column names.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
//   - 2026-12-19 10:31: quantized matrices, Q1_0, SWAR decoders, var blocks
func (w *Writer) Header(m *gpt.GPT, opt Options) {
	var (
		c   = opt.cfg
		mem = gpt.MemoryBytes(c, opt.batch, c.BlockSize()) / BytesPerMiB
	)
	w.Printf("model: n_layer %d, n_head %d, n_embd %d, block_size %d, vocab_size %d, "+
		"bias %t; batch_size %d\n", c.NLayer(), c.NHead(), c.NEmbd(), c.BlockSize(),
		c.VocabSize(),
		c.Bias(), opt.batch)
	w.Printf("%.2fM parameters, %d MiB for training; %d iterations after %d warmup "+
		"(median times)\n", float64(m.NumParams())/PerMillion, mem, opt.iters, opt.warmup)
	w.Printf("%7s %7s %10s %10s %10s %10s %10s %9s\n", "kernels", "threads", "forward",
		"backward", "update", "iter ms", "tok/s", "GFLOP/s")
}

// Result writes the line of one thread count.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
//   - 2026-12-19 10:31: quantized matrices, Q1_0, SWAR decoders, var blocks
func (w *Writer) Result(m *gpt.GPT, opt Options, r Times) {
	var (
		c      = opt.cfg
		tokens = float64(opt.batch * c.BlockSize())
		n      = float64(m.NumParams())
		flops  = tokens * (FlopsPerParam*n +
			FlopsAttention*float64(c.NLayer()*c.NEmbd()*c.BlockSize()))
		iter = Median(r.iter).Seconds()
	)

	w.Printf(
		"%7s %7d %10.2f %10.2f %10.2f %10.2f %10.0f %9.2f\n",
		m.Kernels(),
		m.Threads(),
		Ms(Median(r.forward)),
		Ms(Median(r.backward)),
		Ms(Median(r.update)),
		iter*MsPerSecond,
		tokens/iter,
		flops/iter/PerGiga,
	)
}

// Median gives the median of the durations.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func Median(d []time.Duration) time.Duration {
	s := slices.Clone(d)
	slices.Sort(s)

	return s[len(s)/2]
}

// Ms gives a duration in milliseconds.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func Ms(d time.Duration) float64 {
	return d.Seconds() * MsPerSecond
}

// ToInt32 gives n as int32; a value out of the int32 range gives the nearest limit.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func ToInt32(n int) int32 {
	if n > math.MaxInt32 {
		return math.MaxInt32
	}

	if n < math.MinInt32 {
		return math.MinInt32
	}

	return int32(n)
}
