package internal

import (
	"math"
	"math/rand/v2"
	"path/filepath"
	"runtime"
	"strconv"
	"testing"

	"github.com/thebagchi/jexp/nn/nanogpt_go/internal/must"
	"github.com/thebagchi/jexp/nn/nanogpt_go/simd/algo"
)

// The shape of GPT-2 124M for the benchmarks of the layers: one row of BenchT tokens,
// BenchC channels, BenchNH heads and a vocabulary of BenchV tokens.
//
// Revisions:
//   - 2026-12-19 21:41: initial creation
const (
	BenchT  = 1024
	BenchC  = 768
	BenchNH = 12
	BenchV  = 50257
)

// BenchLayers is the number of layers of GPT-2 124M.
//
// Revisions:
//   - 2026-12-19 21:41: initial creation
const (
	BenchLayers = 12
)

// BenchInfo gives the checkpoint information of BenchmarkSave and BenchmarkLoad: with the
// moments of AdamW.
//
// Revisions:
//   - 2026-12-19 21:41: initial creation
func BenchInfo() Info {
	return NewInfo("bench").WithOptimizer()
}

// BenchLR is the learning rate of BenchmarkUpdate, BenchClip the gradient norm of
// BenchmarkClipGradNorm, BenchNew the tokens of BenchmarkGenerate and BenchTopK its top k;
// BenchTopP is the top p of BenchmarkSampleTopP; BenchPenalty is the repeat penalty and
// BenchSeen the number of tokens so far of BenchmarkRepeatPenalty (a full GPT-2 window).
//
// Revisions:
//   - 2026-12-19 21:41: initial creation
//   - 2027-01-01 08:17: BenchTopP
//   - 2027-01-01 08:54: BenchPenalty, BenchSeen
const (
	BenchLR      = 3e-4
	BenchClip    = 1.0
	BenchNew     = 16
	BenchTopK    = 200
	BenchTopP    = 0.9
	BenchPenalty = 1.2
	BenchSeen    = 1024
)

// BenchModel is a model of the benchmarks and the shape of its batch.
//
// Revisions:
//   - 2026-12-19 21:41: initial creation
type BenchModel struct {
	name          string
	cfg           Config
	batch, seqLen int
}

// BenchModels gives the models of the benchmarks: the OpenWebText model of
// tools/compare_tokenizers.py (batch 12 x 64 tokens) and GPT-2 124M (1 x 1024 tokens).
// With -short it gives only the OpenWebText model: GPT-2 124M needs about 5.3 GB, too much
// for a machine with 8 GB and no swap.
//
// Revisions:
//   - 2026-12-19 21:41: initial creation
//   - 2026-12-20 19:00: benchcheck tool and benchmark baselines
func BenchModels() []BenchModel {
	models := []BenchModel{
		{
			name:   "owt",
			cfg:    NewConfig(64, 1000).WithLayers(4, 4, 128),
			batch:  12,
			seqLen: 64,
		},
		{
			name: "gpt2",
			cfg: NewConfig(BenchT, BenchV).
				WithLayers(BenchLayers, BenchNH, BenchC).WithBias(true),
			batch:  1,
			seqLen: BenchT,
		},
	}

	if testing.Short() {
		return models[:1]
	}

	return models
}

// Tokens gives random inputs and targets for the batch of bm.
//
// Revisions:
//   - 2026-12-19 21:41: initial creation
func (bm BenchModel) Tokens() ([]int32, []int32) {
	var (
		rng = rand.New(rand.NewPCG(1, 2))
		n   = bm.batch * bm.seqLen
		x   = make([]int32, n)
		y   = make([]int32, n)
		v   = bm.Vocab()
	)

	for i := range n {
		x[i], y[i] = rng.Int32N(v), rng.Int32N(v)
	}

	return x, y
}

// Vocab gives the size of the vocabulary of bm as an int32.
//
// Revisions:
//   - 2026-12-19 21:41: initial creation
func (bm BenchModel) Vocab() int32 {
	return int32(bm.cfg.vocabSize) //nolint:gosec // less than 2^31 tokens
}

// Model makes the model of bm with random weights.
//
// Revisions:
//   - 2026-12-19 21:41: initial creation
//   - 2026-12-28 08:30: tb for the errors of the model
func (bm BenchModel) Model(tb testing.TB) *GPT {
	tb.Helper()

	m := must.Get(New(bm.cfg)).Of(tb)
	must.Close(tb, m)
	m.InitWeights(1)

	return m
}

// Trained makes the model of bm after one forward and backward pass: the gradients and
// the moments of AdamW have values.
//
// Revisions:
//   - 2026-12-19 21:41: initial creation
//   - 2026-12-28 08:30: tb for the errors of the model
func (bm BenchModel) Trained(tb testing.TB) *GPT {
	tb.Helper()

	var (
		m    = bm.Model(tb)
		x, y = bm.Tokens()
	)

	must.Get(m.Forward(x, y, bm.batch, bm.seqLen)).Of(tb)
	must.OK(tb, m.ZeroGrad())
	must.OK(tb, m.Backward(1))
	must.OK(tb, m.Update(NewAdamW(BenchLR)))

	return m
}

// ReportTokens adds the metric tokens/s: n tokens for each loop.
//
// Revisions:
//   - 2026-12-19 21:41: initial creation
func ReportTokens(b *testing.B, n int) {
	b.Helper()
	b.ReportMetric(float64(n*b.N)/b.Elapsed().Seconds(), "tokens/s")
}

// BenchmarkNew measures New and InitWeights of each model.
//
// Revisions:
//   - 2026-12-19 21:41: initial creation
func BenchmarkNew(b *testing.B) {
	for _, bm := range BenchModels() {
		b.Run(bm.name, func(b *testing.B) {
			b.SetBytes(int64(ParamCount(bm.cfg) * BytesPerFloat))

			for b.Loop() {
				m := must.Get(New(bm.cfg)).Of(b)
				m.InitWeights(1)
				must.OK(b, m.Close())
			}
		})
	}
}

// BenchmarkForward measures Forward of each model: train mode with targets (Loss), eval
// mode with targets (EvalLoss), and eval mode without targets (LastLogits).
//
// Revisions:
//   - 2026-12-19 21:41: initial creation
func BenchmarkForward(b *testing.B) {
	for _, bm := range BenchModels() {
		var (
			m    = bm.Model(b)
			x, y = bm.Tokens()
			n    = bm.batch * bm.seqLen
		)

		b.Run(bm.name+"/train", func(b *testing.B) {
			for b.Loop() {
				must.Get(m.Forward(x, y, bm.batch, bm.seqLen)).Of(b)
			}

			ReportTokens(b, n)
		})

		m.Eval()

		b.Run(bm.name+"/eval", func(b *testing.B) {
			for b.Loop() {
				must.Get(m.Forward(x, y, bm.batch, bm.seqLen)).Of(b)
			}

			ReportTokens(b, n)
		})

		b.Run(bm.name+"/logits", func(b *testing.B) {
			for b.Loop() {
				must.Get(m.Forward(x, nil, bm.batch, bm.seqLen)).Of(b)
			}

			ReportTokens(b, n)
		})
	}
}

// BenchmarkBackward measures a training step without the update: Forward, ZeroGrad and
// Backward (Backward needs the activations of a Forward). Backward alone is this time
// less the time of BenchmarkForward train.
//
// Revisions:
//   - 2026-12-19 21:41: initial creation
func BenchmarkBackward(b *testing.B) {
	for _, bm := range BenchModels() {
		b.Run(bm.name, func(b *testing.B) {
			var (
				m    = bm.Model(b)
				x, y = bm.Tokens()
			)

			for b.Loop() {
				must.Get(m.Forward(x, y, bm.batch, bm.seqLen)).Of(b)
				must.OK(b, m.ZeroGrad())
				must.OK(b, m.Backward(1))
			}

			ReportTokens(b, bm.batch*bm.seqLen)
		})
	}
}

// BenchmarkUpdate measures the AdamW step of all parameters of each model.
//
// Revisions:
//   - 2026-12-19 21:41: initial creation
func BenchmarkUpdate(b *testing.B) {
	for _, bm := range BenchModels() {
		b.Run(bm.name, func(b *testing.B) {
			m := bm.Trained(b)

			b.SetBytes(int64(ParamCount(bm.cfg) * BytesPerFloat))

			for b.Loop() {
				must.OK(b, m.Update(NewAdamW(BenchLR)))
			}
		})
	}
}

// BenchmarkClipGradNorm measures the norm and the clip of the gradients of each model.
//
// Revisions:
//   - 2026-12-19 21:41: initial creation
func BenchmarkClipGradNorm(b *testing.B) {
	for _, bm := range BenchModels() {
		b.Run(bm.name, func(b *testing.B) {
			m := bm.Trained(b)

			b.SetBytes(int64(ParamCount(bm.cfg) * BytesPerFloat))

			for b.Loop() {
				m.ClipGradNorm(BenchClip)
			}
		})
	}
}

// BenchmarkGenerate measures Generate of BenchNew tokens after a prompt of one token, top
// k BenchTopK, for each model.
//
// Revisions:
//   - 2026-12-19 21:41: initial creation
func BenchmarkGenerate(b *testing.B) {
	for _, bm := range BenchModels() {
		b.Run(bm.name, func(b *testing.B) {
			m := bm.Model(b)
			m.Eval()

			for b.Loop() {
				opt := NewGenerateOptions(rand.New(rand.NewPCG(1, 2))).
					WithMaxNewTokens(BenchNew).WithTopK(BenchTopK)
				must.Get(m.Generate([]int32{0}, opt)).Of(b)
			}

			ReportTokens(b, BenchNew)
		})
	}
}

// BenchSamples is the number of samples of BenchmarkGenerateSamples.
//
// Revisions:
//   - 2027-01-01 09:36: initial creation
const (
	BenchSamples = 3
)

// BenchmarkGenerateSamples measures BenchSamples samples of BenchNew tokens after a prompt of
// half the block (top k BenchTopK), for each model: GenerateSamples (the prompt one time), the
// same number of Generate calls (the prompt for each sample), and GenerateSamples with all
// samples in one batch (WithBatch).
//
// Revisions:
//   - 2027-01-01 09:36: initial creation
//   - 2027-01-01 16:04: the batch
func BenchmarkGenerateSamples(b *testing.B) {
	for _, bm := range BenchModels() {
		m := bm.Model(b)
		m.Eval()

		var (
			prompt = make([]int32, bm.seqLen/2)
			opts   = func() GenerateOptions {
				return NewGenerateOptions(rand.New(rand.NewPCG(1, 2))).
					WithMaxNewTokens(BenchNew).WithTopK(BenchTopK)
			}
		)

		for i := range prompt {
			prompt[i] = int32(i) % bm.Vocab()
		}

		b.Run(bm.name+"/samples", func(b *testing.B) {
			for b.Loop() {
				_, err := m.GenerateSamples(prompt, BenchSamples, opts(), nil)
				must.OK(b, err)
			}

			ReportTokens(b, BenchSamples*BenchNew)
		})

		b.Run(bm.name+"/batch", func(b *testing.B) {
			for b.Loop() {
				opt := opts().WithBatch(BenchSamples)
				_, err := m.GenerateSamples(prompt, BenchSamples, opt, nil)
				must.OK(b, err)
			}

			ReportTokens(b, BenchSamples*BenchNew)
		})

		b.Run(bm.name+"/calls", func(b *testing.B) {
			for b.Loop() {
				opt := opts()
				for range BenchSamples {
					must.Get(m.Generate(prompt, opt)).Of(b)
				}
			}

			ReportTokens(b, BenchSamples*BenchNew)
		})
	}
}

// RowsQuant is a weight format of BenchmarkForwardRows: the kind of the matrices (0 for
// float32) and the integer dot products (--int8).
//
// Revisions:
//   - 2027-01-01 11:58: initial creation
type RowsQuant struct {
	name   string
	kind   algo.QKind
	intDot bool
}

// RowsQuants gives the weight formats of BenchmarkForwardRows.
//
// Revisions:
//   - 2027-01-01 11:58: initial creation
func RowsQuants() []RowsQuant {
	return []RowsQuant{
		{name: "f32", kind: 0, intDot: false},
		{name: "q8", kind: algo.QKindQ8, intDot: false},
		{name: "q8-int8", kind: algo.QKindQ8, intDot: true},
		{name: "q4", kind: algo.QKindQ4, intDot: false},
		{name: "q4-int8", kind: algo.QKindQ4, intDot: true},
	}
}

// BenchCachedMax is the largest number of positions in the cache before the new rows of
// BenchmarkForwardRows (half the block for a smaller block).
//
// Revisions:
//   - 2027-01-01 11:58: initial creation
const (
	BenchCachedMax = 64
)

// BenchmarkForwardRows measures ForwardCached of 1, 2, 3, 4 and 8 new rows after the
// positions of BenchCachedMax tokens in the cache, for each model and weight format: the
// cost of one pass over the weights for several rows, as the next token of several samples
// in a batch. The cache goes back to the same positions before each pass.
//
// Revisions:
//   - 2027-01-01 11:58: initial creation
func BenchmarkForwardRows(b *testing.B) {
	for _, bm := range BenchModels() {
		for _, q := range RowsQuants() {
			b.Run(bm.name+"/"+q.name, func(b *testing.B) {
				m := RowsModel(b, bm, q)

				var (
					cached = min(BenchCachedMax, bm.seqLen/2)
					tokens = make([]int32, cached+8)
				)

				for i := range tokens {
					tokens[i] = int32(i) % bm.Vocab()
				}

				must.OK(b, m.ResetCache(len(tokens)))
				must.OK(b, m.ForwardCached(tokens[:cached]))

				for _, rows := range []int{1, 2, 3, 4, 8} {
					b.Run(strconv.Itoa(rows), func(b *testing.B) {
						next := tokens[cached : cached+rows]

						for b.Loop() {
							m.kv.n = cached
							must.OK(b, m.ForwardCached(next))
						}

						ReportTokens(b, rows)
					})
				}
			})
		}
	}
}

// RowsModel gives the model of bm in the weight format q, in eval mode.
//
// Revisions:
//   - 2027-01-01 11:58: initial creation
func RowsModel(b *testing.B, bm BenchModel, q RowsQuant) *GPT {
	b.Helper()

	m := bm.Model(b)

	if q.kind != 0 {
		must.OK(b, m.Quantize(q.kind))
	}

	must.OK(b, m.Apply(NewExec().WithIntDot(q.intDot)))
	m.Eval()

	return m
}

// BenchmarkSampleToken measures SampleToken (top k, temperature 0.8) for the logits of
// the GPT-2 vocabulary.
//
// Revisions:
//   - 2026-12-19 21:41: initial creation
//   - 2026-12-22 21:03: less RAM for sample, and the RAM in the --int8 table
//   - 2026-12-23 18:51: select the next token on the float32 logits
func BenchmarkSampleToken(b *testing.B) {
	var (
		rng     = rand.New(rand.NewPCG(1, 2))
		logits  = make([]float32, BenchV)
		opt     = NewGenerateOptions(rng).WithTopK(BenchTopK)
		sampler = NewSampler(BenchTopK, BenchV, algo.AllKernels()[0])
	)

	for i := range logits {
		logits[i] = float32(rng.NormFloat64())
	}

	b.SetBytes(int64(BenchV * BytesPerFloat))

	for b.Loop() {
		_ = sampler.SampleToken(logits, opt)
	}
}

// BenchmarkSampleAll measures SampleToken with top k 0 (all tokens kept, temperature 0.8;
// float32, DrawAll) for the logits of the GPT-2 vocabulary.
//
// Revisions:
//   - 2026-12-24 07:15: initial creation
//   - 2026-12-24 12:30: top k 0 in float32 (DrawAll), WithExactDraw for float64
func BenchmarkSampleAll(b *testing.B) {
	var (
		rng     = rand.New(rand.NewPCG(1, 2))
		logits  = make([]float32, BenchV)
		opt     = NewGenerateOptions(rng).WithTopK(0)
		sampler = NewSampler(0, BenchV, algo.AllKernels()[0])
	)

	for i := range logits {
		logits[i] = float32(rng.NormFloat64())
	}

	b.SetBytes(int64(BenchV * BytesPerFloat))

	for b.Loop() {
		_ = sampler.SampleToken(logits, opt)
	}
}

// BenchmarkSampleAllExact measures SampleToken with top k 0 and WithExactDraw (float64,
// DrawAllExact) for the logits of the GPT-2 vocabulary.
//
// Revisions:
//   - 2026-12-24 12:30: initial creation
func BenchmarkSampleAllExact(b *testing.B) {
	var (
		rng     = rand.New(rand.NewPCG(1, 2))
		logits  = make([]float32, BenchV)
		opt     = NewGenerateOptions(rng).WithTopK(0).WithExactDraw(true)
		sampler = NewSampler(0, BenchV, algo.AllKernels()[0])
	)

	for i := range logits {
		logits[i] = float32(rng.NormFloat64())
	}

	b.SetBytes(int64(BenchV * BytesPerFloat))

	for b.Loop() {
		_ = sampler.SampleToken(logits, opt)
	}
}

// BenchmarkSampleTopP measures SampleToken with top p 0.9 (KeepNucleus) after top k 200,
// top k 0 (DrawAll) and top k 0 with WithExactDraw (DrawAllExact), for the logits of the
// GPT-2 vocabulary; BenchmarkSampleToken, BenchmarkSampleAll and BenchmarkSampleAllExact are
// the same without top p.
//
// Revisions:
//   - 2027-01-01 08:17: initial creation
func BenchmarkSampleTopP(b *testing.B) {
	for _, c := range []struct {
		name  string
		k     int
		exact bool
	}{{"k200", BenchTopK, false}, {"all", 0, false}, {"exact", 0, true}} {
		b.Run(c.name, func(b *testing.B) {
			var (
				rng    = rand.New(rand.NewPCG(1, 2))
				logits = make([]float32, BenchV)
				opt    = NewGenerateOptions(rng).WithTopK(c.k).
					WithExactDraw(c.exact).WithTopP(BenchTopP)
				sampler = NewSampler(c.k, BenchV, algo.AllKernels()[0])
			)

			for i := range logits {
				logits[i] = float32(rng.NormFloat64())
			}

			b.SetBytes(int64(BenchV * BytesPerFloat))

			for b.Loop() {
				_ = sampler.SampleToken(logits, opt)
			}
		})
	}
}

// BenchmarkRepeatPenalty measures the repeat penalty of one token of Generate: Add of the new
// token and Apply, for BenchSeen random tokens so far of the GPT-2 vocabulary (at most
// BenchSeen different ones). Each loop has two Apply, with BenchPenalty and 1 /
// BenchPenalty, so the logits do not go to 0 (slow subnormal values) or to -Inf.
//
// Revisions:
//   - 2027-01-01 08:54: initial creation
func BenchmarkRepeatPenalty(b *testing.B) {
	var (
		rng    = rand.New(rand.NewPCG(1, 2))
		logits = make([]float32, BenchV)
		seen   = make([]int32, BenchSeen)
		up     = NewRepeats(BenchV, BenchPenalty)
		down   = NewRepeats(BenchV, 1/BenchPenalty)
	)

	for i := range logits {
		logits[i] = float32(rng.NormFloat64())
	}

	for i := range seen {
		seen[i] = rng.Int32N(BenchV)
	}

	up.Add(seen)
	down.Add(seen)

	for i := 0; b.Loop(); i++ {
		id := seen[i%BenchSeen : i%BenchSeen+1]

		up.Add(id)
		up.Apply(logits)
		down.Add(id)
		down.Apply(logits)
	}
}

// BenchmarkCropBlockSize measures CropBlockSize to half the block size, for each model.
//
// Revisions:
//   - 2026-12-19 21:41: initial creation
func BenchmarkCropBlockSize(b *testing.B) {
	for _, bm := range BenchModels() {
		b.Run(bm.name, func(b *testing.B) {
			m := bm.Model(b)

			b.SetBytes(int64(ParamCount(bm.cfg) * BytesPerFloat))

			for b.Loop() {
				c := must.Get(m.CropBlockSize(bm.cfg.blockSize / 2)).Of(b)
				must.OK(b, c.Close())
			}
		})
	}
}

// BenchmarkNewQuantized measures NewQuantized of each model with Q8_0 matrices (the
// quantized matrices are made one time).
//
// Revisions:
//   - 2026-12-19 21:41: initial creation
func BenchmarkNewQuantized(b *testing.B) {
	for _, bm := range BenchModels() {
		b.Run(bm.name, func(b *testing.B) {
			var (
				m = bm.Model(b)
				q [NumTensors]*algo.QMatrix
			)

			if err := m.Quantize(algo.QKindQ8); err != nil {
				b.Fatal(err)
			}

			for _, i := range QuantTensors() {
				q[i] = m.QuantTensor(i)
			}

			b.SetBytes(int64(QuantBytes(m)))

			for b.Loop() {
				out := must.Get(NewQuantized(bm.cfg, q)).Of(b)
				must.OK(b, out.Close())
			}
		})
	}
}

// BenchmarkSave measures Save of each model with the moments of AdamW, to a file in a
// temporary directory.
//
// Revisions:
//   - 2026-12-19 21:41: initial creation
func BenchmarkSave(b *testing.B) {
	for _, bm := range BenchModels() {
		b.Run(bm.name, func(b *testing.B) {
			var (
				m    = bm.Trained(b)
				path = filepath.Join(b.TempDir(), "ckpt.bin")
			)

			b.SetBytes(int64(ParamCopies * ParamCount(bm.cfg) * BytesPerFloat))

			for b.Loop() {
				if err := m.Save(path, BenchInfo()); err != nil {
					b.Fatal(err)
				}
			}
		})
	}
}

// BenchmarkLoad measures Load of the file of BenchmarkSave for each model.
//
// Revisions:
//   - 2026-12-19 21:41: initial creation
func BenchmarkLoad(b *testing.B) {
	for _, bm := range BenchModels() {
		b.Run(bm.name, func(b *testing.B) {
			path := filepath.Join(b.TempDir(), "ckpt.bin")
			if err := bm.Trained(b).Save(path, BenchInfo()); err != nil {
				b.Fatal(err)
			}

			runtime.GC()
			b.SetBytes(int64(ParamCopies * ParamCount(bm.cfg) * BytesPerFloat))

			for b.Loop() {
				m, _, err := Load(path)
				if err != nil {
					b.Fatal(err)
				}

				must.OK(b, m.Close())
			}
		})
	}
}

// BenchPool gives the Pool of the layer benchmarks: all CPUs and the best kernel set,
// as a model uses.
//
// Revisions:
//   - 2026-12-19 21:41: initial creation
func BenchPool(b *testing.B) Pool {
	b.Helper()

	p := NewPool(runtime.NumCPU(), algo.AllKernels()[0])
	b.Cleanup(p.team.Stop)

	return p
}

// BenchRandom gives n random floats.
//
// Revisions:
//   - 2026-12-19 21:41: initial creation
func BenchRandom(n int) []float32 {
	return RandomSlice(rand.New(rand.NewPCG(3, 4)), n)
}

// BenchHalves gives n random float16 values (the bits).
//
// Revisions:
//   - 2026-12-26 05:00: initial creation
func BenchHalves(n int) []uint16 {
	h := make([]uint16, n)
	for i, v := range BenchRandom(n) {
		h[i] = algo.FloatHalf(v)
	}

	return h
}

// BenchDims gives the shape of one GPT-2 row of BenchT tokens.
//
// Revisions:
//   - 2026-12-19 21:41: initial creation
func BenchDims(b *testing.B) Dims {
	b.Helper()

	return Dims{pool: BenchPool(b), b: 1, t: BenchT, c: BenchC, nh: BenchNH}
}

// BenchmarkEncoderForward measures the token and position embedding of one GPT-2 row.
//
// Revisions:
//   - 2026-12-19 21:41: initial creation
//   - 2026-12-22 22:23: KV cache for Generate
func BenchmarkEncoderForward(b *testing.B) {
	var (
		d = BenchDims(b)
		e = Embedding{
			wte:   BenchRandom(BenchV * BenchC),
			wpe:   BenchRandom(BenchT * BenchC),
			q:     nil,
			start: 0,
		}
		inp = make([]int32, BenchT)
		out = make([]float32, BenchT*BenchC)
	)

	for i := range inp {
		inp[i] = int32(i * 37 % BenchV)
	}

	b.SetBytes(int64(len(out) * BytesPerFloat))

	for b.Loop() {
		d.EncoderForward(out, e, inp)
	}
}

// BenchmarkEncoderBackward measures the gradients of the embeddings of one GPT-2 row.
//
// Revisions:
//   - 2026-12-19 21:41: initial creation
func BenchmarkEncoderBackward(b *testing.B) {
	var (
		d    = BenchDims(b)
		dwte = make([]float32, BenchV*BenchC)
		dwpe = make([]float32, BenchT*BenchC)
		dout = BenchRandom(BenchT * BenchC)
		inp  = make([]int32, BenchT)
	)

	for i := range inp {
		inp[i] = int32(i * 37 % BenchV)
	}

	b.SetBytes(int64(len(dout) * BytesPerFloat))

	for b.Loop() {
		d.EncoderBackward(dwte, dwpe, dout, inp)
	}
}

// BenchNorm is the layernorm of the benchmarks: the shape, the saved input and
// statistics, the parameters and their gradients.
//
// Revisions:
//   - 2026-12-19 21:41: initial creation
type BenchNorm struct {
	r     Rows
	sv    NormSaved
	p, dp Affine
	out   []float32
	dinp  []float32
	dout  []float32
}

// NewBenchNorm gives the layernorm of one GPT-2 row of BenchT tokens, after one forward
// pass.
//
// Revisions:
//   - 2026-12-19 21:41: initial creation
func NewBenchNorm(b *testing.B) BenchNorm {
	b.Helper()

	n := BenchNorm{
		r: Rows{pool: BenchPool(b), n: BenchT, c: BenchC},
		sv: NormSaved{
			inp:  BenchRandom(BenchT * BenchC),
			mean: make([]float32, BenchT),
			rstd: make([]float32, BenchT),
		},
		p:    NewAffine(BenchRandom(BenchC), BenchRandom(BenchC)),
		dp:   NewAffine(make([]float32, BenchC), make([]float32, BenchC)),
		out:  make([]float32, BenchT*BenchC),
		dinp: make([]float32, BenchT*BenchC),
		dout: BenchRandom(BenchT * BenchC),
	}

	n.r.LayernormForward(n.out, n.sv, n.p)

	return n
}

// BenchmarkLayernormForward measures the layernorm of one GPT-2 row.
//
// Revisions:
//   - 2026-12-19 21:41: initial creation
func BenchmarkLayernormForward(b *testing.B) {
	n := NewBenchNorm(b)

	b.SetBytes(int64(len(n.out) * BytesPerFloat))

	for b.Loop() {
		n.r.LayernormForward(n.out, n.sv, n.p)
	}
}

// BenchmarkLayernormBackward measures the layernorm gradients of one GPT-2 row.
//
// Revisions:
//   - 2026-12-19 21:41: initial creation
func BenchmarkLayernormBackward(b *testing.B) {
	n := NewBenchNorm(b)

	b.SetBytes(int64(len(n.out) * BytesPerFloat))

	for b.Loop() {
		n.r.LayernormBackward(GradIO{dinp: n.dinp, dout: n.dout}, n.dp, n.p, n.sv)
	}
}

// BenchMatmul is a matmul of GPT-2: its name, the inputs c and the outputs oc.
//
// Revisions:
//   - 2026-12-19 21:41: initial creation
type BenchMatmul struct {
	name  string
	c, oc int
}

// BenchMatmuls gives the matmuls of a GPT-2 block and the lm_head.
//
// Revisions:
//   - 2026-12-19 21:41: initial creation
func BenchMatmuls() []BenchMatmul {
	return []BenchMatmul{
		{name: "qkv", c: BenchC, oc: QkvParts * BenchC},
		{name: "proj", c: BenchC, oc: BenchC},
		{name: "fc", c: BenchC, oc: MlpRatio * BenchC},
		{name: "fcproj", c: MlpRatio * BenchC, oc: BenchC},
		{name: "lmhead", c: BenchC, oc: BenchV},
	}
}

// BenchmarkMatmulForward measures Forward of each GPT-2 matmul for one row of BenchT
// tokens (the blocked product) and for one token (dot4, as for the last logits), and
// ForwardAdd (with the residual) for BenchT tokens. The bytes are the bytes of the
// weights.
//
// Revisions:
//   - 2026-12-19 21:41: initial creation
func BenchmarkMatmulForward(b *testing.B) {
	p := BenchPool(b)

	for _, mm := range BenchMatmuls() {
		var (
			w   = NewAffine(BenchRandom(mm.oc*mm.c), BenchRandom(mm.oc))
			inp = BenchRandom(BenchT * mm.c)
			res = BenchRandom(BenchT * mm.oc)
			out = make([]float32, BenchT*mm.oc)
		)

		for _, n := range []int{1, BenchT} {
			d := MatmulDims{pool: p, n: n, c: mm.c, oc: mm.oc}

			b.Run(mm.name+"/"+strconv.Itoa(n), func(b *testing.B) {
				b.SetBytes(int64(len(w.weight) * BytesPerFloat))

				for b.Loop() {
					d.Forward(out, inp, w)
				}
			})
		}

		d := MatmulDims{pool: p, n: BenchT, c: mm.c, oc: mm.oc}

		b.Run(mm.name+"/add", func(b *testing.B) {
			b.SetBytes(int64(len(w.weight) * BytesPerFloat))

			for b.Loop() {
				d.ForwardAdd(out, inp, res, w)
			}
		})
	}
}

// BenchmarkMatmulBackward measures Backward (the input gradient, the weight gradient and
// the bias gradient) of each GPT-2 matmul for one row of BenchT tokens.
//
// Revisions:
//   - 2026-12-19 21:41: initial creation
func BenchmarkMatmulBackward(b *testing.B) {
	p := BenchPool(b)

	for _, mm := range BenchMatmuls() {
		var (
			d    = MatmulDims{pool: p, n: BenchT, c: mm.c, oc: mm.oc}
			w    = BenchRandom(mm.oc * mm.c)
			dp   = NewAffine(make([]float32, mm.oc*mm.c), make([]float32, mm.oc))
			inp  = BenchRandom(BenchT * mm.c)
			dout = BenchRandom(BenchT * mm.oc)
			dinp = make([]float32, BenchT*mm.c)
		)

		b.Run(mm.name, func(b *testing.B) {
			b.SetBytes(int64(len(w) * BytesPerFloat))

			for b.Loop() {
				d.Backward(GradIO{dinp: dinp, dout: dout}, dp, inp, w)
			}
		})
	}
}

// BenchmarkGemm measures Gemm of a GPT-2 product (BenchT x BenchC times BenchC x BenchC)
// for each layout of A: rows in memory order (aK 1, as the forward pass), columns in
// memory order (aRow 1, as the weight gradient) and any strides (A in every second float
// of a larger matrix: no model code uses it now, but Gemm can).
//
// Revisions:
//   - 2026-12-19 21:41: initial creation
func BenchmarkGemm(b *testing.B) {
	var (
		p   = BenchPool(b)
		a   = BenchRandom(2 * BenchT * BenchC)
		pb  = BenchRandom(BenchC * BenchC)
		c   = make([]float32, BenchT*BenchC)
		bts = int64((BenchT*BenchC + len(pb)) * BytesPerFloat)
	)

	for _, layout := range []struct {
		name     string
		row, col int
	}{
		{name: "rows", row: BenchC, col: 1},
		{name: "columns", row: 1, col: BenchT},
		{name: "strided", row: 2 * BenchC, col: 2},
	} {
		job := GemmJob{
			c: c, cStride: BenchC, a: a, aRow: layout.row, aK: layout.col,
			b: pb, bK: BenchC, bJ: 1, rows: BenchT, cols: BenchC, k: BenchC,
			init: GemmInit{res: nil, bias: nil, set: true}, bq: nil,
		}

		b.Run(layout.name, func(b *testing.B) {
			b.SetBytes(bts)

			for b.Loop() {
				p.Gemm(&job)
			}
		})
	}
}

// BenchAttention is the attention of one GPT-2 row: the shape, q k v, the softmax
// weights, the output and the gradients.
//
// Revisions:
//   - 2026-12-19 21:41: initial creation
type BenchAttention struct {
	d         Dims
	qkv, att  []float32
	out, dqkv []float32
	dout      []float32
}

// NewBenchAttention gives the attention of one GPT-2 row after one forward pass.
//
// Revisions:
//   - 2026-12-19 21:41: initial creation
func NewBenchAttention(b *testing.B) BenchAttention {
	b.Helper()

	a := BenchAttention{
		d:    BenchDims(b),
		qkv:  BenchRandom(BenchT * QkvParts * BenchC),
		att:  make([]float32, BenchNH*BenchT*BenchT),
		out:  make([]float32, BenchT*BenchC),
		dqkv: make([]float32, BenchT*QkvParts*BenchC),
		dout: BenchRandom(BenchT * BenchC),
	}

	a.d.AttentionForward(a.out, a.att, a.qkv)

	return a
}

// BenchmarkAttentionForward measures the causal attention of one GPT-2 row (12 heads of
// 64); the bytes are the bytes of q, k and v.
//
// Revisions:
//   - 2026-12-19 21:41: initial creation
func BenchmarkAttentionForward(b *testing.B) {
	a := NewBenchAttention(b)

	b.SetBytes(int64(len(a.qkv) * BytesPerFloat))

	for b.Loop() {
		a.d.AttentionForward(a.out, a.att, a.qkv)
	}
}

// BenchmarkCachedAttention measures Store and the attention of one new GPT-2 row with the
// KV cache at the last position (BenchT-1 positions before it), with float32 rows (f32)
// and float16 rows (f16); the bytes are the bytes of the keys and the values.
//
// Revisions:
//   - 2026-12-22 22:23: initial creation
//   - 2026-12-26 05:00: float16 keys and values
//   - 2027-01-01 16:04: the rows of a batch in CachedAttention
func BenchmarkCachedAttention(b *testing.B) {
	var (
		d   = BenchDims(b)
		qkv = BenchRandom(QkvParts * BenchC)
		out = make([]float32, BenchC)
		n   = BenchT * BenchC
		r32 = CacheRows{
			k:     BenchRandom(n),
			v:     BenchRandom(n),
			kh:    nil,
			vh:    nil,
			q:     nil,
			start: BenchT - 1,
		}
		r16 = CacheRows{
			k:     nil,
			v:     nil,
			kh:    BenchHalves(n),
			vh:    BenchHalves(n),
			q:     nil,
			start: BenchT - 1,
		}
	)

	d.t = 1

	for _, c := range []struct {
		name  string
		r     CacheRows
		bytes int
	}{{"f32", r32, BytesPerFloat}, {"f16", r16, HalfBytes}} {
		b.Run(c.name, func(b *testing.B) {
			b.SetBytes(int64(2 * n * c.bytes))

			rs := []CacheRows{c.r}

			for b.Loop() {
				c.r.Store(d.pool.kern, qkv, d.t, d.c)
				d.CachedAttention(out, qkv, rs)
			}
		})
	}
}

// BenchCacheRows gives the float32 KV cache rows of one GPT-2 layer at the last position
// (BenchT-1 positions before it). tb is for the same type as BenchQ8Rows.
//
// Revisions:
//   - 2026-12-27 00:30: initial creation
//   - 2026-12-28 16:00: tb (the type of BenchQ8Rows)
func BenchCacheRows(tb testing.TB) CacheRows {
	tb.Helper()

	n := BenchT * BenchC

	return CacheRows{
		k:     BenchRandom(n),
		v:     BenchRandom(n),
		kh:    nil,
		vh:    nil,
		q:     nil,
		start: BenchT - 1,
	}
}

// BenchHalfRows is BenchCacheRows with float16 rows.
//
// Revisions:
//   - 2026-12-27 00:30: initial creation
//   - 2026-12-28 16:00: tb (the type of BenchQ8Rows)
func BenchHalfRows(tb testing.TB) CacheRows {
	tb.Helper()

	n := BenchT * BenchC

	return CacheRows{
		k:     nil,
		v:     nil,
		kh:    BenchHalves(n),
		vh:    BenchHalves(n),
		q:     nil,
		start: BenchT - 1,
	}
}

// BenchQ8Rows is BenchCacheRows with Q8 rows (BenchCacheQRows).
//
// Revisions:
//   - 2026-12-27 06:00: initial creation
//   - 2026-12-28 16:00: tb for the error of SetRows
//   - 2027-01-01 21:03: BenchCacheQRows
func BenchQ8Rows(tb testing.TB) CacheRows {
	tb.Helper()

	return BenchCacheQRows(algo.QKindQ8)(tb)
}

// BenchCacheQRows gives the function of BenchCacheRows with rows of the kind (the random
// values of BenchRandom as blocks).
//
// Revisions:
//   - 2027-01-01 21:03: initial creation (from BenchQ8Rows)
func BenchCacheQRows(kind algo.QKind) func(testing.TB) CacheRows {
	return func(tb testing.TB) CacheRows {
		tb.Helper()

		var (
			n  = BenchT * BenchC
			hs = BenchC / BenchNH
			q  = CacheQRows{
				kq:     make([]byte, algo.QRowBytes(kind, n)),
				vq:     make([]byte, algo.QRowBytes(kind, n)),
				ks:     make([]float32, n/algo.QRowBlock(kind)),
				vs:     make([]float32, n/algo.QRowBlock(kind)),
				sums:   make([]int32, hs/algo.QBlock8),
				keys:   algo.QRows{},
				values: algo.QRows{},
				size:   BenchT,
				hs:     hs,
				kind:   kind,
			}
			x    = BenchRandom(BenchC)
			kern = algo.AllKernels()[0]
		)

		must.OK(tb, SetRows(&q))

		for j := range BenchT {
			q.Store(kern, x, x, j)
		}

		return CacheRows{k: nil, v: nil, kh: nil, vh: nil, q: &q, start: BenchT - 1}
	}
}

// BitsPerByte is the number of bits of a byte, for the bytes of BenchmarkCachedLayers.
//
// Revisions:
//   - 2027-01-01 21:03: initial creation
const (
	BitsPerByte = 8
)

// BenchmarkCachedLayers is BenchmarkCachedAttention over the KV caches of all BenchLayers
// layers, one after the other, as in the model: the 3.5 MB (q1), 12 MB (q4), 21 MB (q8),
// 38 MB (f16) or 75 MB (f32) of keys and values do not stay in the caches of the CPU, thus
// the rows come from the memory. The bytes of a benchmark leave out the scales.
//
// Revisions:
//   - 2026-12-27 00:30: initial creation
//   - 2026-12-27 06:00: Q8 rows (q8)
//   - 2026-12-28 16:00: tb for the Q8 rows
//   - 2027-01-01 16:04: the rows of a batch in CachedAttention
//   - 2027-01-01 21:03: Q4 and Q1 rows (q4, q1); the bits of a value
func BenchmarkCachedLayers(b *testing.B) {
	var (
		d   = BenchDims(b)
		qkv = BenchRandom(QkvParts * BenchC)
		out = make([]float32, BenchC)
	)

	d.t = 1

	for _, c := range []struct {
		name string
		rows func(testing.TB) CacheRows
		bits int
	}{
		{"f32", BenchCacheRows, BytesPerFloat * BitsPerByte},
		{"f16", BenchHalfRows, HalfBytes * BitsPerByte},
		{"q8", BenchQ8Rows, BitsPerByte},
		{"q4", BenchCacheQRows(algo.QKindQ4), BitsPerByte / 2},
		{"q1", BenchCacheQRows(algo.QKindQ1), 1},
	} {
		b.Run(c.name, func(b *testing.B) {
			layers := make([]CacheRows, BenchLayers)
			for l := range layers {
				layers[l] = c.rows(b)
			}

			b.SetBytes(int64(2 * BenchLayers * BenchT * BenchC * c.bits / BitsPerByte))

			for b.Loop() {
				for l, r := range layers {
					r.Store(d.pool.kern, qkv, d.t, d.c)
					d.CachedAttention(out, qkv, layers[l:l+1])
				}
			}
		})
	}
}

// BenchmarkAttentionBackward measures the attention gradients of one GPT-2 row.
//
// Revisions:
//   - 2026-12-19 21:41: initial creation
func BenchmarkAttentionBackward(b *testing.B) {
	a := NewBenchAttention(b)

	b.SetBytes(int64(len(a.qkv) * BytesPerFloat))

	for b.Loop() {
		a.d.AttentionBackward(GradIO{dinp: a.dqkv, dout: a.dout}, a.qkv, a.att)
	}
}

// BenchmarkCrossEntropy measures the softmax and the loss of the logits of one GPT-2 row
// (BenchT rows of the vocabulary): forward (with the probabilities), loss (eval mode,
// no probabilities) and backward.
//
// Revisions:
//   - 2026-12-19 21:41: initial creation
func BenchmarkCrossEntropy(b *testing.B) {
	var (
		r       = Rows{pool: BenchPool(b), n: BenchT, c: BenchV}
		logits  = BenchRandom(BenchT * BenchV)
		probs   = make([]float32, len(logits))
		dlogits = make([]float32, len(logits))
		losses  = make([]float32, BenchT)
		targets = make([]int32, BenchT)
		bytes   = int64(len(logits) * BytesPerFloat)
	)

	for i := range targets {
		targets[i] = int32(i * 37 % BenchV)
	}

	b.Run("forward", func(b *testing.B) {
		b.SetBytes(bytes)

		for b.Loop() {
			r.CrossEntropyForward(probs, losses, logits, targets)
		}
	})

	b.Run("loss", func(b *testing.B) {
		b.SetBytes(bytes)

		for b.Loop() {
			r.CrossEntropyLoss(losses, logits, targets)
		}
	})

	b.Run("backward", func(b *testing.B) {
		b.SetBytes(bytes)

		for b.Loop() {
			r.CrossEntropyBackward(dlogits, probs, targets, 1/float32(BenchT))
		}
	})
}

// BenchmarkTeam measures Team.Run of all CPUs on a range of BenchT items with a small
// job for each part: the cost to start the goroutines and to wait for them.
//
// Revisions:
//   - 2026-12-19 21:41: initial creation
func BenchmarkTeam(b *testing.B) {
	var (
		team = NewTeam(runtime.NumCPU() - 1)
		sums = make([]float64, BenchT)
	)

	b.Cleanup(team.Stop)

	for b.Loop() {
		team.Run(BenchT, BenchT/runtime.NumCPU()/ChunksPerThread+1, func(s, e int) {
			for i := s; i < e; i++ {
				sums[i] += math.Sqrt(float64(i))
			}
		})
	}
}

// BenchmarkTeamGuided is BenchmarkTeam with the guided parts of ParallelForGuided
// (Team.RunGuided): large parts first, then smaller ones.
//
// Revisions:
//   - 2026-12-24 07:15: initial creation
func BenchmarkTeamGuided(b *testing.B) {
	var (
		team    = NewTeam(runtime.NumCPU() - 1)
		sums    = make([]float64, BenchT)
		threads = runtime.NumCPU()
		chunk   = BenchT/(threads*GuidedMin) + 1
	)

	b.Cleanup(team.Stop)

	for b.Loop() {
		team.RunGuided(BenchT, chunk, threads*GuidedSplit, func(s, e int) {
			for i := s; i < e; i++ {
				sums[i] += math.Sqrt(float64(i))
			}
		})
	}
}
