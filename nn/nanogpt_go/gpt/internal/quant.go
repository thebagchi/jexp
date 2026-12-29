package internal

// Quantized models: the five matrix tensors (wte, which is also the lm_head, and the
// c_attn, attn c_proj, c_fc and mlp c_proj weights of all layers) can be quantized
// matrices (algo.QMatrix, Q8_0, Q4_0 or Q1_0) in place of float32; Quantize keeps wte in
// Q8_0 for Q4_0 and Q1_0 (TensorKind). The other tensors stay float32. A quantized tensor
// has the size 0 in the flat memory; the forward pass uses the quantized kernels (Dot4Q
// for few rows, decode in PackB for the blocked product, decode of the wte rows in the
// encoder). The activations stay float32, except in the products of few rows when
// Exec.WithIntDot is on. A quantized model can only do the forward pass: no Backward, no
// AdamW and no Save.

import (
	"errors"
	"fmt"

	"github.com/thebagchi/jexp/nn/nanogpt_go/simd/algo"
)

// The indices of the matrix tensors (TensorSpecs) that can be quantized.
//
// Revisions:
//   - 2026-12-19 10:31: initial creation
const (
	TensorWte      = 0
	TensorQkvW     = 4
	TensorAttProjW = 6
	TensorFcW      = 10
	TensorFcProjW  = 12
)

// ErrQuantized is the error for an operation that a quantized model cannot do, or for a
// quantized tensor that does not fit the model.
//
// Revisions:
//   - 2026-12-19 10:31: initial creation
var (
	ErrQuantized = errors.New("quantized model")
)

// QuantTensors gives the indices of the tensors that can be quantized.
//
// Revisions:
//   - 2026-12-19 10:31: initial creation
func QuantTensors() []int {
	return []int{TensorWte, TensorQkvW, TensorAttProjW, TensorFcW, TensorFcProjW}
}

// QuantShape gives the rows and the columns of tensor i as a matrix (all layers one
// after the other), and false if tensor i cannot be quantized.
//
// Revisions:
//   - 2026-12-19 10:31: initial creation
func QuantShape(cfg Config, i int) (int, int, bool) {
	c, l := cfg.nEmbd, cfg.nLayer

	switch i {
	case TensorWte:
		return cfg.vocabSize, c, true
	case TensorQkvW:
		return l * QkvParts * c, c, true
	case TensorAttProjW:
		return l * c, c, true
	case TensorFcW:
		return l * MlpRatio * c, c, true
	case TensorFcProjW:
		return l * c, MlpRatio * c, true
	default:
		return 0, 0, false
	}
}

// NewQuantized makes a model with the quantized tensors q (nil for a float32 tensor); the
// float32 tensors are zero. Each quantized tensor must have the shape of QuantShape
// (else ErrQuantized); a wrong cfg gives the error of CheckConfig.
//
// Revisions:
//   - 2026-12-19 10:31: initial creation
//   - 2026-12-28 08:30: CheckConfig first
//   - 2026-12-28 16:00: the matrices of the layers (LayerRows)
func NewQuantized(cfg Config, q [NumTensors]*algo.QMatrix) (*GPT, error) {
	if err := CheckConfig(cfg); err != nil {
		return nil, err
	}

	sizes := TensorSizes(cfg)

	for i, t := range q {
		if t == nil {
			continue
		}

		rows, cols, ok := QuantShape(cfg, i)
		if !ok || t.Rows() != rows || t.Cols() != cols {
			return nil, fmt.Errorf(
				"%w: tensor %s as %d x %d",
				ErrQuantized,
				TensorName(i),
				t.Rows(),
				t.Cols(),
			)
		}

		sizes[i] = 0
	}

	m, err := NewSized(cfg, sizes)
	if err != nil {
		return nil, err
	}

	m.quant = q

	if err := LayerRows(m); err != nil {
		return nil, errors.Join(err, m.Close())
	}

	return m, nil
}

// TensorKind gives the kind of quantized matrix for tensor i in a model quantized with
// kind: wte (the token table, also the lm_head) stays Q8_0 when kind is Q4_0 or Q1_0, as
// llama.cpp keeps the output matrix in more bits; the other tensors get kind.
//
// Revisions:
//   - 2026-12-22 21:28: initial creation
func TensorKind(i int, kind algo.QKind) algo.QKind {
	if i == TensorWte && (kind == algo.QKindQ4 || kind == algo.QKindQ1) {
		return algo.QKindQ8
	}

	return kind
}

// Quantize changes the matrix tensors of m into quantized matrices of the kind (the kind
// of TensorKind for each tensor), in place; the float32 memory of these tensors is freed.
// The gradients and the AdamW state are removed.
//
// Revisions:
//   - 2026-12-19 10:31: initial creation
//   - 2026-12-22 21:28: wte in Q8_0 for Q4_0 and Q1_0, and an own Team for CropBlockSize
//   - 2026-12-23 22:08: packed Q4 rows for the integer dot products
//   - 2026-12-28 10:00: ErrState for a closed model; Close the model of the new tensors
//   - 2026-12-28 16:00: the error of PackQuant
func (m *GPT) Quantize(kind algo.QKind) error {
	if err := CheckModel(m); err != nil {
		return err
	}

	var q [NumTensors]*algo.QMatrix

	for _, i := range QuantTensors() {
		if m.quant[i] != nil {
			return fmt.Errorf("%w: tensor %s is already quantized", ErrQuantized,
				TensorName(i))
		}

		rows, cols, _ := QuantShape(m.cfg, i)

		t, err := algo.Quantize(TensorKind(i, kind), m.p.tensors[i], rows, cols)
		if err != nil {
			return fmt.Errorf("tensor %s: %w", TensorName(i), err)
		}

		q[i] = t
	}

	out, err := NewQuantized(m.cfg, q)
	if err != nil {
		return err
	}

	for i, t := range out.p.tensors {
		copy(t, m.p.tensors[i])
	}

	m.sizes, m.mem, m.p, m.quant = out.sizes, out.mem, out.p, out.quant

	if err := out.Close(); err != nil {
		return err
	}

	var none Params

	m.grad, m.m, m.v, m.g = nil, nil, nil, none
	FreeActs(m)

	return PackQuant(m)
}

// Quantized tells if the model has a quantized tensor.
//
// No benchmark: a loop over the list of tensors, not over data.
//
// Revisions:
//   - 2026-12-19 10:31: initial creation
//   - 2026-12-19 21:41: a benchmark for each function, convention check
func (m *GPT) Quantized() bool {
	for _, t := range m.quant {
		if t != nil {
			return true
		}
	}

	return false
}

// QuantTensor gives tensor i as a quantized matrix; nil if it is float32 or i is outside
// 0..NumTensors-1.
//
// Revisions:
//   - 2026-12-19 10:31: initial creation
//   - 2026-12-28 14:00: nil for an i outside the tensors
func (m *GPT) QuantTensor(i int) *algo.QMatrix {
	if !ValidTensor(i) {
		return nil
	}

	return m.quant[i]
}

// Tensor gives the float32 values of tensor i (all layers): a part of Params, so a write
// changes the model; Quantize makes new memory. A quantized tensor gives an empty slice, an
// i outside 0..NumTensors-1 gives nil.
//
// Revisions:
//   - 2026-12-19 10:31: initial creation
//   - 2026-12-28 14:00: nil for an i outside the tensors
func (m *GPT) Tensor(i int) []float32 {
	if !ValidTensor(i) {
		return nil
	}

	return m.p.tensors[i]
}

// QuantRows gives the rows of layer l of the quantized tensor i, or nil if tensor i is
// float32: the matrix that LayerRows made, so that a new token makes no heap object and
// has no error.
//
// Revisions:
//   - 2026-12-19 10:31: initial creation
//   - 2026-12-28 00:30: keep the matrices of the layers (qrows)
//   - 2026-12-28 08:00: a function, not a method (not public API)
//   - 2026-12-28 16:00: the matrices of LayerRows
func QuantRows(m *GPT, i, l int) *algo.QMatrix {
	if m.qrows[i] == nil {
		return nil
	}

	return m.qrows[i][l]
}

// LayerRows makes qrows: the rows of each layer of each quantized layer tensor (SubRows),
// with the packed copy that the tensor has now. NewQuantized and PackQuant call it.
//
// No benchmark: a loop over the tensors and the layers; SubRows makes no copy.
//
// Revisions:
//   - 2026-12-28 16:00: initial creation (from QuantRows)
func LayerRows(m *GPT) error {
	m.qrows = [NumTensors][]*algo.QMatrix{}

	for _, i := range QuantTensors() {
		t := m.quant[i]
		if t == nil || i == TensorWte {
			continue
		}

		var (
			n    = t.Rows() / m.cfg.nLayer
			rows = make([]*algo.QMatrix, m.cfg.nLayer)
		)

		for l := range rows {
			sub, err := t.SubRows(l*n, (l+1)*n)
			if err != nil {
				return fmt.Errorf("tensor %s, layer %d: %w", TensorName(i), l, err)
			}

			rows[l] = sub
		}

		m.qrows[i] = rows
	}

	return nil
}

// LayerParams gives the weights and biases of block l, with the quantized matrices.
//
// Revisions:
//   - 2026-12-19 10:31: initial creation
func LayerParams(m *GPT, l int) BlockParams {
	var (
		c  = m.cfg.nEmbd
		bp = m.p.Block(l, c)
	)

	bp.attn.q = QuantRows(m, TensorQkvW, l)
	bp.attnProj.q = QuantRows(m, TensorAttProjW, l)
	bp.fc.q = QuantRows(m, TensorFcW, l)
	bp.fcProj.q = QuantRows(m, TensorFcProjW, l)

	return bp
}

// LmHead gives the weight of the lm_head: wte, float32 or quantized.
//
// Revisions:
//   - 2026-12-19 10:31: initial creation
func LmHead(m *GPT) Affine {
	return Affine{weight: m.p.wte, bias: nil, q: m.quant[TensorWte]}
}

// QuantParams gives the number of weights in the quantized tensors.
//
// No benchmark: a sum over the list of tensors, not over data.
//
// Revisions:
//   - 2026-12-19 10:31: initial creation
//   - 2026-12-19 21:41: a benchmark for each function, convention check
//   - 2026-12-28 08:00: a function, not a method (not public API)
func QuantParams(m *GPT) int {
	n := 0

	for _, t := range m.quant {
		if t != nil {
			n += t.Rows() * t.Cols()
		}
	}

	return n
}

// QuantBytes gives the memory of the quantized tensors.
//
// Revisions:
//   - 2026-12-19 10:31: initial creation
//   - 2026-12-28 08:00: a function, not a method (not public API)
func QuantBytes(m *GPT) int {
	n := 0

	for _, t := range m.quant {
		if t != nil {
			n += t.Bytes()
		}
	}

	return n
}
