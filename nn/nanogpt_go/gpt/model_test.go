package gpt_test

import (
	"math/rand/v2"
	"os"
	"strconv"
	"strings"
	"testing"
	"time"

	"github.com/thebagchi/jexp/nn/nanogpt_go/gguf"
	"github.com/thebagchi/jexp/nn/nanogpt_go/gpt"
)

// The tests of a whole model need a GGUF file, thus they run only when NANOGPT_MODEL
// names one (go test -run TestModel -v ./gpt). The other variables:
//
//	NANOGPT_TEXT     the text for the loss and the prompt (TestModelTokens)
//	NANOGPT_KERNELS  the kernel sets, comma separated (default: the default set)
//	NANOGPT_INT8     1 for the integer dot products (--int8)
//	NANOGPT_TOPK     the top k of the samples (default 1: greedy)
//	NANOGPT_TEMP     the temperature (default 1)
//	NANOGPT_THREADS  the threads (default 1)
//	NANOGPT_SECONDS  the time of TestModelSpeed (default 10), of each speed of
//	                 TestModelReadme (default 4)
//
// Revisions:
//   - 2026-12-25 17:30: initial creation
//   - 2026-12-26 04:00: TestModelReadme
const (
	EnvModel   = "NANOGPT_MODEL"
	EnvText    = "NANOGPT_TEXT"
	EnvKernels = "NANOGPT_KERNELS"
	EnvInt8    = "NANOGPT_INT8"
	EnvTopK    = "NANOGPT_TOPK"
	EnvTemp    = "NANOGPT_TEMP"
	EnvThreads = "NANOGPT_THREADS"
	EnvSeconds = "NANOGPT_SECONDS"
)

// The sizes of the model tests: the windows of the loss and their length, the tokens of
// the prompt, the new tokens of TestModelTokens, and of each Generate of TestModelSpeed;
// for TestModelReadme the windows of the loss, the tokens of the prompt 16 and of the
// short write, and the start positions of the runs (0..ReadmeStarts-1).
//
// Revisions:
//   - 2026-12-25 17:30: initial creation
//   - 2026-12-26 04:00: the sizes of TestModelReadme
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

// EnvExec applies the threads, the kernel set kn ("" for the default) and NANOGPT_INT8 to
// the model.
//
// Revisions:
//   - 2026-12-25 17:30: initial creation
func EnvExec(t *testing.T, m *gpt.GPT, kn string) {
	t.Helper()

	e := gpt.NewExec().WithThreads(EnvInt(t, EnvThreads, 1)).
		WithIntDot(os.Getenv(EnvInt8) == "1")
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

			sum += float64(m.Forward(x, y, 1, LossLength))
		}

		var (
			rng = rand.New(rand.NewPCG(1, 2))
			opt = gpt.NewGenerateOptions(rng).WithMaxNewTokens(TokensNew).
				WithTopK(EnvInt(t, EnvTopK, 1)).WithTemperature(temp)
			out = m.Generate(ids[:PromptLen], opt)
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

	m.Generate(eot, opt)

	start, n := time.Now(), 0
	for time.Since(start) < secs {
		m.Generate(eot, opt)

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
func ForwardSpeed(m *gpt.GPT, ids []int32, n int, d time.Duration) float64 {
	m.Forward(ids[:n], nil, 1, n)

	start, k := time.Now(), 0
	for k < 2 || time.Since(start) < d {
		at := k % ReadmeStarts
		m.Forward(ids[at:at+n], nil, 1, n)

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
func WriteSpeed(m *gpt.GPT, ids []int32, n int, d time.Duration) float64 {
	opt := gpt.NewGenerateOptions(rand.New(rand.NewPCG(1, 2))).WithMaxNewTokens(n)
	m.Generate(ids[:1], opt)

	start, k := time.Now(), 0
	for k < 2 || time.Since(start) < d {
		at := k % ReadmeStarts
		m.Generate(ids[at:at+1], opt)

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
//
//nolint:paralleltest // other tests change the time
func TestModelReadme(t *testing.T) {
	m, ids := LoadEnvModel(t)
	EnvExec(t, m, os.Getenv(EnvKernels))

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

		sum += float64(m.Forward(x, y, 1, LossLength))
	}

	var (
		one    = ForwardSpeed(m, ids, 1, d)
		prompt = ForwardSpeed(m, ids, ReadmePrompt, d)
		short  = WriteSpeed(m, ids, ReadmeWrite, d)
		long   = WriteSpeed(m, ids, SpeedTokens, d)
	)

	t.Logf("RESULT one %.0f prompt16 %.0f loss %.3f write16 %.0f write128 %.0f",
		one, prompt, sum/ReadmeWindows, short, long)
}
