package internal

import (
	"fmt"
	"math"
	"math/rand/v2"
	"testing"

	"github.com/thebagchi/jexp/nn/nanogpt_go/internal/must"
)

// The sizes of the reference test: a small model with biases, a batch of RefBatch rows of
// RefSeq positions, RefSteps AdamW steps and RefGrads gradients for the finite differences.
//
// Revisions:
//   - 2026-12-31 23:31: initial creation
const (
	RefSeq   = 8
	RefBatch = 3
	RefVocab = 37
	RefSteps = 3
	RefGrads = 48
)

// RefLossTol is the largest relative difference between the float32 loss and the float64
// reference loss; RefGradTol and RefGradAbs are the relative and absolute tolerances of a
// gradient against the central difference of the reference loss with the step RefStep.
// RefSpread is the standard deviation of the random values that RefSetup adds to the
// parameters: large activations, so that the exact GELU differs from the tanh form.
//
// Revisions:
//   - 2026-12-31 23:31: initial creation
const (
	RefLossTol = 1e-6
	RefGradTol = 1e-3
	RefGradAbs = 1e-6
	RefStep    = 1e-4
	RefSpread  = 0.3
)

// RefModel is a float64 copy of the parameters of a model, for RefLoss: the same tensors as
// Params, in the layout of llm.c (a matrix is out x in, the bias tensors are empty without
// biases).
//
// Revisions:
//   - 2026-12-31 23:31: initial creation
type RefModel struct {
	cfg     Config
	tensors [NumTensors][]float64
}

// NewRefModel copies the parameters of m as float64 values.
//
// No benchmark: a test reference.
//
// Revisions:
//   - 2026-12-31 23:31: initial creation
func NewRefModel(m *GPT) RefModel {
	r := RefModel{cfg: m.cfg, tensors: [NumTensors][]float64{}}

	for i, x := range m.p.tensors {
		r.tensors[i] = make([]float64, len(x))
		for j, v := range x {
			r.tensors[i][j] = float64(v)
		}
	}

	return r
}

// RefPart gives part l of a tensor with n values for each part (a layer), or nil for an
// empty tensor (no bias).
//
// No benchmark: a test reference.
//
// Revisions:
//   - 2026-12-31 23:31: initial creation
func (r RefModel) RefPart(tensor, l, n int) []float64 {
	x := r.tensors[tensor]
	if len(x) == 0 {
		return nil
	}

	return x[l*n : (l+1)*n]
}

// RefLinear gives x W^T + b for a matrix W of len(b) or len(W)/len(x) rows; b may be nil.
//
// No benchmark: a test reference.
//
// Revisions:
//   - 2026-12-31 23:31: initial creation
func RefLinear(x, w, b []float64) []float64 {
	out := make([]float64, len(w)/len(x))

	for o := range out {
		sum := 0.0
		if b != nil {
			sum = b[o]
		}

		for i, v := range x {
			sum += v * w[o*len(x)+i]
		}

		out[o] = sum
	}

	return out
}

// RefNorm gives the layer norm of x with the weights w and the biases b (nil for none), with
// the biased variance and LnEps, as nn.LayerNorm.
//
// No benchmark: a test reference.
//
// Revisions:
//   - 2026-12-31 23:31: initial creation
func RefNorm(x, w, b []float64) []float64 {
	var (
		n    = float64(len(x))
		mean = 0.0
		vari = 0.0
		out  = make([]float64, len(x))
	)

	for _, v := range x {
		mean += v / n
	}

	for _, v := range x {
		vari += (v - mean) * (v - mean) / n
	}

	rstd := 1 / math.Sqrt(vari+LnEps)

	for i, v := range x {
		out[i] = (v - mean) * rstd * w[i]
		if b != nil {
			out[i] += b[i]
		}
	}

	return out
}

// RefAttention gives the causal attention of the rows qkv (q, k, v of each position side by
// side; head h at h*hs in each) for n heads, as F.scaled_dot_product_attention with
// is_causal.
//
// No benchmark: a test reference.
//
// Revisions:
//   - 2026-12-31 23:31: initial creation
func RefAttention(qkv [][]float64, heads int) [][]float64 {
	var (
		c   = len(qkv[0]) / QkvParts
		hs  = c / heads
		out = make([][]float64, len(qkv))
	)

	for t := range qkv {
		out[t] = make([]float64, c)

		for h := range heads {
			var (
				q      = qkv[t][h*hs : (h+1)*hs]
				scores = make([]float64, t+1)
				sum    = 0.0
			)

			for s := range scores {
				k := qkv[s][c+h*hs : c+(h+1)*hs]
				for i := range hs {
					scores[s] += q[i] * k[i] / math.Sqrt(float64(hs))
				}
			}

			top := scores[0]
			for _, x := range scores {
				top = max(top, x)
			}

			for s := range scores {
				scores[s] = math.Exp(scores[s] - top)
				sum += scores[s]
			}

			for s, a := range scores {
				v := qkv[s][2*c+h*hs : 2*c+(h+1)*hs]
				for i := range hs {
					out[t][h*hs+i] += a / sum * v[i]
				}
			}
		}
	}

	return out
}

// RefGelu is the exact GELU, as nn.GELU().
//
// No benchmark: a test reference.
//
// Revisions:
//   - 2026-12-31 23:31: initial creation
func RefGelu(x float64) float64 {
	return x / 2 * (1 + math.Erf(x/math.Sqrt2))
}

// RefBlock adds block l to the residual rows x of one sequence, as Block in model.py.
//
// No benchmark: a test reference.
//
// Revisions:
//   - 2026-12-31 23:31: initial creation
func (r RefModel) RefBlock(x [][]float64, l int) {
	var (
		c   = r.cfg.nEmbd
		qkv = make([][]float64, len(x))
	)

	for t := range x {
		h := RefNorm(x[t], r.RefPart(2, l, c), r.RefPart(3, l, c))
		qkv[t] = RefLinear(h, r.RefPart(4, l, QkvParts*c*c), r.RefPart(5, l, QkvParts*c))
	}

	for t, y := range RefAttention(qkv, r.cfg.nHead) {
		proj := RefLinear(y, r.RefPart(6, l, c*c), r.RefPart(7, l, c))
		for i := range c {
			x[t][i] += proj[i]
		}
	}

	for t := range x {
		h := RefNorm(x[t], r.RefPart(8, l, c), r.RefPart(9, l, c))

		fc := RefLinear(h, r.RefPart(10, l, MlpRatio*c*c), r.RefPart(11, l, MlpRatio*c))
		for i := range fc {
			fc[i] = RefGelu(fc[i])
		}

		proj := RefLinear(fc, r.RefPart(12, l, MlpRatio*c*c), r.RefPart(13, l, c))
		for i := range c {
			x[t][i] += proj[i]
		}
	}
}

// RefRowLoss gives the sum of the cross-entropy losses of one sequence: the embeddings, the
// blocks, ln_f and the logits with the tied wte, as GPT.forward in model.py.
//
// No benchmark: a test reference.
//
// Revisions:
//   - 2026-12-31 23:31: initial creation
func (r RefModel) RefRowLoss(inputs, targets []int32) float64 {
	var (
		c    = r.cfg.nEmbd
		x    = make([][]float64, len(inputs))
		loss = 0.0
	)

	for t, id := range inputs {
		x[t] = make([]float64, c)
		for i := range c {
			x[t][i] = r.tensors[0][int(id)*c+i] + r.tensors[1][t*c+i]
		}
	}

	for l := range r.cfg.nLayer {
		r.RefBlock(x, l)
	}

	for t := range x {
		var (
			h      = RefNorm(x[t], r.tensors[14], r.RefPart(15, 0, c))
			logits = RefLinear(h, r.tensors[0], nil)
			top    = logits[0]
			sum    = 0.0
		)

		for _, z := range logits {
			top = max(top, z)
		}

		for _, z := range logits {
			sum += math.Exp(z - top)
		}

		loss += top + math.Log(sum) - logits[targets[t]]
	}

	return loss
}

// RefLoss gives the mean cross-entropy loss of a batch of rows of seqLen positions.
//
// No benchmark: a test reference.
//
// Revisions:
//   - 2026-12-31 23:31: initial creation
func (r RefModel) RefLoss(inputs, targets []int32, seqLen int) float64 {
	sum := 0.0

	for s := 0; s < len(inputs); s += seqLen {
		sum += r.RefRowLoss(inputs[s:s+seqLen], targets[s:s+seqLen])
	}

	return sum / float64(len(inputs))
}

// RefSetup gives a small model with biases (random values, also in the biases and the
// layer norms), and a batch of random tokens.
//
// No benchmark: a test helper.
//
// Revisions:
//   - 2026-12-31 23:31: initial creation
func RefSetup(t *testing.T) (*GPT, []int32, []int32) {
	t.Helper()

	var (
		cfg = NewConfig(RefSeq, RefVocab).WithLayers(2, 2, 16).WithBias(true)
		m   = must.Get(New(cfg)).Of(t)
		rng = rand.New(rand.NewPCG(11, 12))
		n   = RefBatch * RefSeq
		ids = make([]int32, n+1)
	)

	must.Close(t, m)
	m.InitWeights(13)

	for i := range m.Params() {
		m.Params()[i] += float32(rng.NormFloat64() * RefSpread)
	}

	for i := range ids {
		ids[i] = int32(rng.IntN(RefVocab)) //nolint:gosec // a small id
	}

	return m, ids[:n], ids[1:]
}

// TestRefLoss compares the loss of the model with the float64 reference RefLoss for each
// kernel set, in train and in eval mode, before and after each of RefSteps AdamW steps: the
// forward pass is the one of model.py, and the steps move the parameters.
//
// Revisions:
//   - 2026-12-31 23:31: initial creation
func TestRefLoss(t *testing.T) {
	t.Parallel()

	for _, k := range KernelNames() {
		m, inputs, targets := RefSetup(t)

		if err := m.Apply(NewExec().WithKernels(k)); err != nil {
			t.Fatal(err)
		}

		for step := range RefSteps + 1 {
			var (
				name = fmt.Sprintf("%s step %d", k, step)
				want = NewRefModel(m).RefLoss(inputs, targets, RefSeq)
			)

			m.Eval()
			CheckRefLoss(t, name+" eval", must.Get(m.Forward(inputs, targets, RefBatch,
				RefSeq)).Of(t), want)

			m.Train()
			CheckRefLoss(t, name+" train", RefTrainStep(t, m, inputs, targets), want)
		}
	}
}

// RefTrainStep does one training step (ZeroGrad, Forward, Backward, Update) and gives the
// loss of the Forward call.
//
// No benchmark: a test helper.
//
// Revisions:
//   - 2026-12-31 23:31: initial creation
func RefTrainStep(t *testing.T, m *GPT, inputs, targets []int32) float32 {
	t.Helper()

	if err := m.ZeroGrad(); err != nil {
		t.Fatal(err)
	}

	loss := must.Get(m.Forward(inputs, targets, RefBatch, RefSeq)).Of(t)

	if err := m.Backward(1 / float32(len(inputs))); err != nil {
		t.Fatal(err)
	}

	if err := m.Update(NewAdamW(1e-2)); err != nil {
		t.Fatal(err)
	}

	return loss
}

// CheckRefLoss compares a float32 loss with the reference loss, with RefLossTol.
//
// No benchmark: a test helper.
//
// Revisions:
//   - 2026-12-31 23:31: initial creation
func CheckRefLoss(t *testing.T, name string, got float32, want float64) {
	t.Helper()

	if diff := math.Abs(float64(got)-want) / want; diff > RefLossTol {
		t.Errorf("%s: loss %.7f, reference %.7f (relative %.1e)", name, got, want, diff)
	}
}

// TestRefGrads compares RefGrads gradients of Backward (spread over all tensors) with the
// central differences of the float64 reference loss, for each kernel set.
//
// Revisions:
//   - 2026-12-31 23:31: initial creation
func TestRefGrads(t *testing.T) {
	t.Parallel()

	for _, k := range KernelNames() {
		m, inputs, targets := RefSetup(t)

		if err := m.Apply(NewExec().WithKernels(k)); err != nil {
			t.Fatal(err)
		}

		if err := m.ZeroGrad(); err != nil {
			t.Fatal(err)
		}

		must.Get(m.Forward(inputs, targets, RefBatch, RefSeq)).Of(t)

		if err := m.Backward(1 / float32(len(inputs))); err != nil {
			t.Fatal(err)
		}

		var (
			ref   = NewRefModel(m)
			grads = m.Grads()
			n     = len(grads)
		)

		for j := range RefGrads {
			i := j * (n / RefGrads)
			if want := RefDiff(ref, i, inputs, targets); !RefClose(grads[i], want) {
				t.Errorf("%s: grad %d is %.6g, reference %.6g",
					k, i, grads[i], want)
			}
		}
	}
}

// RefDiff gives the central difference of the reference loss for the flat parameter i.
//
// No benchmark: a test reference.
//
// Revisions:
//   - 2026-12-31 23:31: initial creation
func RefDiff(ref RefModel, i int, inputs, targets []int32) float64 {
	tensor := 0
	for i >= len(ref.tensors[tensor]) {
		i -= len(ref.tensors[tensor])
		tensor++
	}

	var (
		x    = ref.tensors[tensor]
		keep = x[i]
	)

	x[i] = keep + RefStep
	up := ref.RefLoss(inputs, targets, RefSeq)
	x[i] = keep - RefStep
	down := ref.RefLoss(inputs, targets, RefSeq)
	x[i] = keep

	return (up - down) / (2 * RefStep)
}

// RefClose reports whether a float32 gradient is the reference within RefGradTol (relative)
// or RefGradAbs (absolute).
//
// No benchmark: a test helper.
//
// Revisions:
//   - 2026-12-31 23:31: initial creation
func RefClose(got float32, want float64) bool {
	diff := math.Abs(float64(got) - want)

	return diff <= RefGradAbs || diff <= RefGradTol*math.Abs(want)
}
