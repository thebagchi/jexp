package gpt_test

import (
	"math"
	"math/rand/v2"
	"os"
	"runtime"
	"slices"
	"strconv"
	"strings"
	"testing"
	"time"

	"github.com/thebagchi/jexp/nn/nanogpt_go/gguf"
	"github.com/thebagchi/jexp/nn/nanogpt_go/gpt"
	"github.com/thebagchi/jexp/nn/nanogpt_go/internal/must"
)

// The tests of a whole model need a GGUF file, thus they run only when NANOGPT_MODEL
// names one (go test -run TestModel -v ./gpt). The other variables:
//
//	NANOGPT_TEXT     the text for the loss and the prompt (TestModelTokens)
//	NANOGPT_KERNELS  the kernel sets, comma separated (default: the default set)
//	NANOGPT_INT8     1 for the integer dot products (--int8)
//	NANOGPT_CACHE    f32, q8, q4 or q1: the KV cache (default: the cache of the kernel set)
//	NANOGPT_TOPK     the top k of the samples (default 1: greedy)
//	NANOGPT_TEMP     the temperature (default 1)
//	NANOGPT_THREADS  the threads (default 1)
//	NANOGPT_SECONDS  the time of TestModelSpeed (default 10), of each speed of
//	                 TestModelReadme (default 4), of each part of TestModelContext (4)
//	NANOGPT_PROMPT   the tokens of the prompt of TestModelContext, of the text of
//	                 TestModelCacheLoss (default 880), of TestModelShiftLoss (2048)
//	NANOGPT_NEW      the new tokens of TestModelMemory (default 1000)
//	NANOGPT_CTX      the context of TestModelShiftLoss (default 256)
//
// Revisions:
//   - 2026-12-25 17:30: initial creation
//   - 2026-12-26 04:00: TestModelReadme
//   - 2026-12-26 05:00: TestModelContext, TestModelCacheLoss
//   - 2026-12-27 06:00: NANOGPT_CACHE
//   - 2026-12-28 00:30: NANOGPT_NEW, TestModelMemory
//   - 2026-12-28 07:00: NANOGPT_CTX, TestModelShiftLoss
const (
	EnvModel   = "NANOGPT_MODEL"
	EnvText    = "NANOGPT_TEXT"
	EnvKernels = "NANOGPT_KERNELS"
	EnvInt8    = "NANOGPT_INT8"
	EnvTopK    = "NANOGPT_TOPK"
	EnvTemp    = "NANOGPT_TEMP"
	EnvThreads = "NANOGPT_THREADS"
	EnvSeconds = "NANOGPT_SECONDS"
	EnvPrompt  = "NANOGPT_PROMPT"
	EnvCache   = "NANOGPT_CACHE"
	EnvNew     = "NANOGPT_NEW"
	EnvCtx     = "NANOGPT_CTX"
)

// The sizes of the model tests: the windows of the loss and their length, the tokens of
// the prompt, the new tokens of TestModelTokens, and of each Generate of TestModelSpeed;
// for TestModelReadme the windows of the loss, the tokens of the prompt 16 and of the
// short write, and the start positions of the runs (0..ReadmeStarts-1); the tokens and the
// context of TestModelShiftLoss, and the part of the window that the shift keeps (1/2, as
// the doc comment of WithShift says).
//
// Revisions:
//   - 2026-12-25 17:30: initial creation
//   - 2026-12-26 04:00: the sizes of TestModelReadme
//   - 2026-12-28 07:00: the sizes of TestModelShiftLoss
const (
	LossWindows   = 24
	LossLength    = 16
	PromptLen     = 8
	TokensNew     = 24
	SpeedTokens   = 128
	ReadmeWindows = 400
	ReadmePrompt  = 16
	ReadmeWrite   = 16
	ReadmeStarts  = 64
	ShiftTokens   = 2048
	ShiftContext  = 256
	ShiftPart     = 2
)

// EnvInt gives the integer in the environment variable name, or def.
//
// Revisions:
//   - 2026-12-25 17:30: initial creation
func EnvInt(t *testing.T, name string, def int) int {
	t.Helper()

	s := os.Getenv(name)
	if s == "" {
		return def
	}

	v, err := strconv.Atoi(s)
	if err != nil {
		t.Fatalf("%s: %v", name, err)
	}

	return v
}

// LoadEnvModel loads the model of NANOGPT_MODEL for inference, or skips the test.
//
// Revisions:
//   - 2026-12-25 17:30: initial creation
func LoadEnvModel(t *testing.T) (*gpt.GPT, []int32) {
	t.Helper()

	path := os.Getenv(EnvModel)
	if path == "" {
		t.Skip(EnvModel + " is not set")
	}

	m, voc, err := gguf.Load(path)
	if err != nil {
		t.Fatal(err)
	}

	must.Close(t, m)

	m.Eval()

	var ids []int32

	if name := os.Getenv(EnvText); name != "" {
		text, err := os.ReadFile(name) //nolint:gosec // a file that the user names
		if err != nil {
			t.Fatal(err)
		}

		if ids, err = voc.Encode(string(text)); err != nil {
			t.Fatal(err)
		}
	}

	return m, ids
}

// ModelRun is the test and the model of the measurements of the model tests: a method
// stops the test at an error of the model.
//
// Revisions:
//   - 2026-12-28 08:30: initial creation
type ModelRun struct {
	tb testing.TB
	m  *gpt.GPT
}

// EnvExec applies the threads, the kernel set kn ("" for the default), NANOGPT_INT8 and
// NANOGPT_CACHE (f32, q8, q4 or q1; else the cache of the kernel set) to the model.
//
// Revisions:
//   - 2026-12-25 17:30: initial creation
//   - 2026-12-27 06:00: NANOGPT_CACHE
//   - 2027-01-01 19:58: NANOGPT_CACHE=f32
//   - 2027-01-01 21:13: NANOGPT_CACHE=q4 and q1
func EnvExec(t *testing.T, m *gpt.GPT, kn string) {
	t.Helper()

	var (
		cache = os.Getenv(EnvCache)
		e     = gpt.NewExec().WithThreads(EnvInt(t, EnvThreads, 1)).
			WithIntDot(os.Getenv(EnvInt8) == "1").WithCacheQ8(cache == "q8").
			WithCacheF32(cache == "f32").WithCacheQ4(cache == "q4").
			WithCacheQ1(cache == "q1")
	)

	if kn != "" {
		e = e.WithKernels(kn)
	}

	if err := m.Apply(e); err != nil {
		t.Fatal(err)
	}
}

// TestModelTokens logs, for each kernel set of NANOGPT_KERNELS, the mean loss of
// LossWindows windows of NANOGPT_TEXT and TokensNew tokens after a prompt of PromptLen
// tokens (greedy, or top k and temperature): the same tokens in each set show that a new
// kernel does not change the model.
//
// Revisions:
//   - 2026-12-25 17:30: initial creation
//
//nolint:paralleltest // the model is large, one test at a time
func TestModelTokens(t *testing.T) {
	m, ids := LoadEnvModel(t)
	if len(ids) < LossWindows*LossLength+1 {
		t.Fatalf("%s: %d tokens, need %d", EnvText, len(ids), LossWindows*LossLength+1)
	}

	temp, err := strconv.ParseFloat(os.Getenv(EnvTemp), 64)
	if err != nil {
		temp = 1
	}

	for kn := range strings.SplitSeq(os.Getenv(EnvKernels), ",") {
		EnvExec(t, m, kn)

		sum := 0.0

		for k := range LossWindows {
			var (
				x = ids[k*LossLength : (k+1)*LossLength]
				y = ids[k*LossLength+1 : (k+1)*LossLength+1]
			)

			sum += float64(must.Get(m.Forward(x, y, 1, LossLength)).Of(t))
		}

		var (
			rng = rand.New(rand.NewPCG(1, 2))
			opt = gpt.NewGenerateOptions(rng).WithMaxNewTokens(TokensNew).
				WithTopK(EnvInt(t, EnvTopK, 1)).WithTemperature(temp)
			out = must.Get(m.Generate(ids[:PromptLen], opt)).Of(t)
		)

		t.Logf("RESULT %s loss %.9f tokens %v", kn, sum/LossWindows,
			out[len(out)-TokensNew:])
	}
}

// TestModelSpeed logs the tokens per second of the generation: SpeedTokens new tokens
// after the end-of-text token, again and again for NANOGPT_SECONDS, after one run that is
// not counted.
//
// Revisions:
//   - 2026-12-25 17:30: initial creation
//
//nolint:paralleltest // other tests change the time
func TestModelSpeed(t *testing.T) {
	m, _ := LoadEnvModel(t)
	EnvExec(t, m, os.Getenv(EnvKernels))

	var (
		rng  = rand.New(rand.NewPCG(1, 2))
		opt  = gpt.NewGenerateOptions(rng).WithMaxNewTokens(SpeedTokens)
		secs = time.Duration(EnvInt(t, EnvSeconds, 10)) * time.Second
		eot  = []int32{50256}
	)

	must.Get(m.Generate(eot, opt)).Of(t)

	start, n := time.Now(), 0
	for time.Since(start) < secs {
		must.Get(m.Generate(eot, opt)).Of(t)

		n++
	}

	t.Logf("RESULT threads %d: %.1f tokens/s", EnvInt(t, EnvThreads, 1),
		float64(n*SpeedTokens)/time.Since(start).Seconds())
}

// ForwardSpeed gives the tokens per second of forward passes over n tokens of ids (the
// windows start at 0..ReadmeStarts-1), for at least d and 2 passes, after one pass that is
// not counted.
//
// No benchmark: the measurement of TestModelReadme.
//
// Revisions:
//   - 2026-12-26 04:00: initial creation (the README method)
//   - 2026-12-28 08:30: a method of ModelRun (the errors of the model)
func (r ModelRun) ForwardSpeed(ids []int32, n int, d time.Duration) float64 {
	r.tb.Helper()

	m := r.m
	must.Get(m.Forward(ids[:n], nil, 1, n)).Of(r.tb)

	start, k := time.Now(), 0
	for k < 2 || time.Since(start) < d {
		at := k % ReadmeStarts
		must.Get(m.Forward(ids[at:at+n], nil, 1, n)).Of(r.tb)

		k++
	}

	return float64(k*n) / time.Since(start).Seconds()
}

// WriteSpeed gives the tokens per second of Generate of n new tokens (top k 200,
// temperature 0.8, the selection included) after a prompt of one token of ids, for at
// least d and 2 runs, after one run that is not counted.
//
// No benchmark: the measurement of TestModelReadme.
//
// Revisions:
//   - 2026-12-26 04:00: initial creation (the README method)
//   - 2026-12-28 08:30: a method of ModelRun (the errors of the model)
func (r ModelRun) WriteSpeed(ids []int32, n int, d time.Duration) float64 {
	r.tb.Helper()

	var (
		m   = r.m
		opt = gpt.NewGenerateOptions(rand.New(rand.NewPCG(1, 2))).WithMaxNewTokens(n)
	)

	must.Get(m.Generate(ids[:1], opt)).Of(r.tb)

	start, k := time.Now(), 0
	for k < 2 || time.Since(start) < d {
		at := k % ReadmeStarts
		must.Get(m.Generate(ids[at:at+1], opt)).Of(r.tb)

		k++
	}

	return float64(k*n) / time.Since(start).Seconds()
}

// TestModelReadme logs the values of the GGUF tables of the README (section 7) for
// NANOGPT_MODEL with NANOGPT_THREADS and NANOGPT_INT8: one token and a prompt of 16
// tokens (ForwardSpeed), the mean loss of ReadmeWindows windows of 16 tokens of
// NANOGPT_TEXT (testdata/readme.txt), and writing 16 and 128 tokens (WriteSpeed).
//
// Revisions:
//   - 2026-12-26 04:00: initial creation (the README method, before only in a scratch file)
//   - 2026-12-28 08:30: the helpers in ModelRun (the errors of the model)
//
//nolint:paralleltest // other tests change the time
func TestModelReadme(t *testing.T) {
	m, ids := LoadEnvModel(t)
	EnvExec(t, m, os.Getenv(EnvKernels))

	run := ModelRun{tb: t, m: m}

	if len(ids) < ReadmeWindows*LossLength+1 {
		t.Fatalf("%s: %d tokens, need %d", EnvText, len(ids), ReadmeWindows*LossLength+1)
	}

	var (
		d   = time.Duration(EnvInt(t, EnvSeconds, 4)) * time.Second
		sum float64
	)

	for k := range ReadmeWindows {
		var (
			x = ids[k*LossLength : (k+1)*LossLength]
			y = ids[k*LossLength+1 : (k+1)*LossLength+1]
		)

		sum += float64(must.Get(m.Forward(x, y, 1, LossLength)).Of(t))
	}

	var (
		one    = run.ForwardSpeed(ids, 1, d)
		prompt = run.ForwardSpeed(ids, ReadmePrompt, d)
		short  = run.WriteSpeed(ids, ReadmeWrite, d)
		long   = run.WriteSpeed(ids, SpeedTokens, d)
	)

	t.Logf("RESULT one %.0f prompt16 %.0f loss %.3f write16 %.0f write128 %.0f",
		one, prompt, sum/ReadmeWindows, short, long)
}

// GenerateTime gives the mean time of Generate of n new tokens after prompt, for at least
// d and 2 runs, after one run that is not counted.
//
// No benchmark: the measurement of TestModelContext.
//
// Revisions:
//   - 2026-12-26 05:00: initial creation
//   - 2026-12-28 08:30: a method of ModelRun (the errors of the model)
func (r ModelRun) GenerateTime(prompt []int32, n int, d time.Duration) time.Duration {
	r.tb.Helper()

	var (
		m   = r.m
		opt = gpt.NewGenerateOptions(rand.New(rand.NewPCG(1, 2))).WithMaxNewTokens(n)
	)

	must.Get(m.Generate(prompt, opt)).Of(r.tb)

	start, k := time.Now(), 0
	for k < 2 || time.Since(start) < d {
		must.Get(m.Generate(prompt, opt)).Of(r.tb)

		k++
	}

	return time.Since(start) / time.Duration(k)
}

// TestModelContext logs the tokens per second of writing SpeedTokens tokens after a prompt
// of NANOGPT_PROMPT tokens of NANOGPT_TEXT, without the time of the prompt: the time of
// Generate of SpeedTokens + 1 new tokens minus the time of 1 new token (the prompt and the
// first token). The attention of each new token reads the keys and the values of all
// earlier positions, so this shows the cost of a long context.
//
// Revisions:
//   - 2026-12-26 05:00: initial creation
//   - 2026-12-28 08:30: the helpers in ModelRun (the errors of the model)
//
//nolint:paralleltest // other tests change the time
func TestModelContext(t *testing.T) {
	m, ids := LoadEnvModel(t)
	EnvExec(t, m, os.Getenv(EnvKernels))

	run := ModelRun{tb: t, m: m}

	n := EnvInt(t, EnvPrompt, 880)
	if len(ids) < n {
		t.Fatalf("%s: %d tokens, need %d", EnvText, len(ids), n)
	}

	var (
		d     = time.Duration(EnvInt(t, EnvSeconds, 4)) * time.Second
		first = run.GenerateTime(ids[:n], 1, d)
		all   = run.GenerateTime(ids[:n], SpeedTokens+1, d)
	)

	t.Logf("RESULT prompt %d: first token %.1f ms, write %d %.1f tokens/s", n,
		first.Seconds()*1e3, SpeedTokens, SpeedTokens/(all-first).Seconds())
}

// CachedLoss gives the mean cross-entropy loss of y[i] after x[:i+1] for each i, with one
// ForwardCached call for each token of x: the loss of the KV cache path of Generate.
//
// No benchmark: the measurement of TestModelCacheLoss.
//
// Revisions:
//   - 2026-12-26 05:00: initial creation
//   - 2026-12-28 07:00: the loss of each token in TokenLoss
//   - 2026-12-28 08:30: a method of ModelRun (the errors of the model)
func (r ModelRun) CachedLoss(x, y []int32) float64 {
	r.tb.Helper()

	var (
		m     = r.m
		vocab = m.Config().VocabSize()
		sum   = 0.0
	)

	must.OK(r.tb, m.ResetCache(len(x)))

	for i := range x {
		must.OK(r.tb, m.ForwardCached(x[i:i+1]))
		sum += TokenLoss(m.Logits()[:vocab], y[i])
	}

	return sum / float64(len(x))
}

// TokenLoss gives the cross-entropy loss of the token target for the logits: the log of
// the sum of exp(logits) less the logit of target, in float64.
//
// No benchmark: the measurement of the loss tests.
//
// Revisions:
//   - 2026-12-28 07:00: initial creation (from CachedLoss)
func TokenLoss(logits []float32, target int32) float64 {
	var (
		top  = float64(slices.Max(logits))
		exps = 0.0
	)

	for _, v := range logits {
		exps += math.Exp(float64(v) - top)
	}

	return top + math.Log(exps) - float64(logits[target])
}

// ContextLosses gives the cross-entropy loss of ids[i+1] after ids[:i+1] for each i, with
// a context of c positions, as Generate. While the window is not full, the tokens go
// through the KV cache. Then each token runs the full window of the last c tokens (shift
// false, Generate without WithShift), or the window keeps its last half (at least one
// token) as a new prompt in a new cache (shift true, WithShift).
//
// No benchmark: the measurement of TestModelShiftLoss.
//
// Revisions:
//   - 2026-12-28 07:00: initial creation
//   - 2026-12-28 08:30: a method of ModelRun (the errors of the model)
func (r ModelRun) ContextLosses(ids []int32, c int, shift bool) []float64 {
	r.tb.Helper()

	var (
		m      = r.m
		vocab  = m.Config().VocabSize()
		x, y   = ids[:len(ids)-1], ids[1:]
		losses = make([]float64, len(x))
		base   = 0
	)

	must.OK(r.tb, m.ResetCache(c))

	for i := range x {
		switch {
		case i+1-base <= c:
			must.OK(r.tb, m.ForwardCached(x[i:i+1]))
		case shift:
			base = i + 1 - max(1, c/ShiftPart)
			must.OK(r.tb, m.ResetCache(c))
			must.OK(r.tb, m.ForwardCached(x[base:i+1]))
		default:
			must.Get(m.Forward(x[i+1-c:i+1], nil, 1, c)).Of(r.tb)
		}

		losses[i] = TokenLoss(m.Logits()[:vocab], y[i])
	}

	return losses
}

// MeanLoss gives the mean of the losses.
//
// No benchmark: the measurement of TestModelShiftLoss.
//
// Revisions:
//   - 2026-12-28 07:00: initial creation
func MeanLoss(losses []float64) float64 {
	sum := 0.0
	for _, v := range losses {
		sum += v
	}

	return sum / float64(len(losses))
}

// TestModelShiftLoss logs the mean loss of the first NANOGPT_PROMPT tokens of NANOGPT_TEXT
// with the context NANOGPT_CTX, with a full window for each token after the first window
// (as Generate) and with the context shift (WithShift): all tokens, and the tokens after
// the first window, where the two differ. The difference is the cost of the shift in the
// quality.
//
// Revisions:
//   - 2026-12-28 07:00: initial creation
//   - 2026-12-28 08:30: the helpers in ModelRun (the errors of the model)
//
//nolint:paralleltest // the model of the environment
func TestModelShiftLoss(t *testing.T) {
	m, ids := LoadEnvModel(t)
	EnvExec(t, m, os.Getenv(EnvKernels))

	run := ModelRun{tb: t, m: m}

	var (
		n = EnvInt(t, EnvPrompt, ShiftTokens)
		c = EnvInt(t, EnvCtx, ShiftContext)
	)

	if len(ids) < n+1 || c < 1 || c >= n || c > m.Config().BlockSize() {
		t.Fatalf("%s: %d tokens, need %d; context %d", EnvText, len(ids), n+1, c)
	}

	var (
		window = run.ContextLosses(ids[:n+1], c, false)
		shift  = run.ContextLosses(ids[:n+1], c, true)
		after  = MeanLoss(shift[c:]) - MeanLoss(window[c:])
	)

	t.Logf("RESULT ctx %d, %d tokens: loss %.4f, shift %.4f; after %d tokens %.4f, "+
		"shift %.4f, difference %+.4f", c, n, MeanLoss(window), MeanLoss(shift), c,
		MeanLoss(window[c:]), MeanLoss(shift[c:]), after)
}

// TestModelCacheLoss logs the mean loss of the first NANOGPT_PROMPT tokens of NANOGPT_TEXT
// in one Forward (no cache) and with one token at a time through the KV cache, and the
// difference: the cost of the float16 cache in the quality.
//
// Revisions:
//   - 2026-12-26 05:00: initial creation
//   - 2026-12-28 08:30: the helpers in ModelRun (the errors of the model)
//
//nolint:paralleltest // the model of the environment
func TestModelCacheLoss(t *testing.T) {
	m, ids := LoadEnvModel(t)
	EnvExec(t, m, os.Getenv(EnvKernels))

	run := ModelRun{tb: t, m: m}

	n := EnvInt(t, EnvPrompt, 880)
	if len(ids) < n+1 {
		t.Fatalf("%s: %d tokens, need %d", EnvText, len(ids), n+1)
	}

	var (
		x, y   = ids[:n], ids[1 : n+1]
		full   = float64(must.Get(m.Forward(x, y, 1, n)).Of(t))
		cached = run.CachedLoss(x, y)
	)

	t.Logf("RESULT %d tokens: loss %.6f, cached %.6f, difference %+.2e", n, full, cached,
		cached-full)
}

// ProcMemory gives the resident memory (VmRSS) and its largest value (VmHWM) of the
// process in MB, from /proc/self/status; 0 and 0 if the file does not exist (not Linux).
//
// No benchmark: the measurement of TestModelMemory.
//
// Revisions:
//   - 2026-12-28 00:30: initial creation
func ProcMemory() (int, int) {
	b, err := os.ReadFile("/proc/self/status")
	if err != nil {
		return 0, 0
	}

	var rss, hwm int

	for line := range strings.Lines(string(b)) {
		f := strings.Fields(line)
		if len(f) < 2 {
			continue
		}

		kb, err := strconv.Atoi(f[1])
		if err != nil {
			continue
		}

		switch f[0] {
		case "VmRSS:":
			rss = kb / 1024
		case "VmHWM:":
			hwm = kb / 1024
		}
	}

	return rss, hwm
}

// TestModelMemory logs the memory of Generate of NANOGPT_NEW tokens after a prompt of one
// token (top k 200, temperature 0.8, as sample). The first Generate makes the KV cache and
// gives the resident memory of the process (as sample). The second one reuses the cache and
// gives the bytes and the allocations of the Go heap for each new token. Each new token
// should make no garbage: else the heap grows until the next garbage collection, and the
// resident memory with it.
//
// Revisions:
//   - 2026-12-28 00:30: initial creation
//
//nolint:paralleltest // the memory of the process
func TestModelMemory(t *testing.T) {
	m, _ := LoadEnvModel(t)
	EnvExec(t, m, os.Getenv(EnvKernels))

	var (
		n          = EnvInt(t, EnvNew, 1000)
		rng        = rand.New(rand.NewPCG(1, 2))
		opt        = gpt.NewGenerateOptions(rng).WithMaxNewTokens(n)
		rss0, hwm0 = ProcMemory()
	)

	must.Get(m.Generate([]int32{0}, opt)).Of(t)

	rss1, hwm1 := ProcMemory()

	var before, after runtime.MemStats

	runtime.GC()
	runtime.ReadMemStats(&before)

	must.Get(m.Generate([]int32{0}, opt)).Of(t)

	runtime.ReadMemStats(&after)

	var (
		bytes  = float64(after.TotalAlloc-before.TotalAlloc) / float64(n)
		allocs = float64(after.Mallocs-before.Mallocs) / float64(n)
	)

	t.Logf("RESULT %d tokens: RSS %d -> %d MB, HWM %d -> %d MB; again: %.0f bytes and %.1f "+
		"allocations for each token, heap in use %d -> %d MB, %d GCs", n, rss0, rss1, hwm0,
		hwm1, bytes, allocs, before.HeapInuse>>20, after.HeapInuse>>20,
		after.NumGC-before.NumGC)
}
