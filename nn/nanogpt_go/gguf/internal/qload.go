package internal

// The quantized matrices of a GGUF file: Load keeps the matrices of a Q8_0, Q4_0 or Q1_0
// file quantized (algo.QMatrix, the same blocks with a float32 scale), so that the model
// needs about the memory of the file. A matrix of another quantized type (Q4_1, Q5_0,
// Q2_K ... Q6_K) changes into Q8_0; a float matrix (F32, F16, BF16) stays float32.

import (
	"encoding/binary"
	"fmt"
	"slices"

	"github.com/thebagchi/jexp/nn/nanogpt_go/gpt"
	"github.com/thebagchi/jexp/nn/nanogpt_go/simd/algo"
)

// DirectKinds gives the tensor types that have the blocks of a kind of algo.QMatrix.
func DirectKinds() map[Type]algo.QKind {
	return map[Type]algo.QKind{
		TypeQ8_0: algo.QKindQ8,
		TypeQ4_0: algo.QKindQ4,
		TypeQ1_0: algo.QKindQ1,
	}
}

// KindFor gives the kind of quantized matrix for a tensor of type t, and false for a float
// type.
func KindFor(t Type) (algo.QKind, bool) {
	if k, ok := DirectKinds()[t]; ok {
		return k, true
	}

	if t == TypeF32 || t == TypeF16 || t == TypeBF16 {
		return 0, false
	}

	return algo.QKindQ8, true
}

// ReadQuants reads the matrix tensors of the file that are quantized, all layers in one
// matrix for each tensor of package gpt; a float tensor gives nil.
//
// Benchmark: BenchmarkLoad.
func ReadQuants(g *File, cfg gpt.Config) ([gpt.NumTensors]*algo.QMatrix, error) {
	var out [gpt.NumTensors]*algo.QMatrix

	for _, spec := range TensorSpecs() {
		if _, _, ok := gpt.QuantShape(cfg, spec.index); !ok || !spec.matrix {
			continue
		}

		m, err := ReadQuant(g, cfg, spec)
		if err != nil {
			return out, err
		}

		out[spec.index] = m
	}

	return out, nil
}

// QuantParts are the blocks and the scales of a quantized matrix, layer after layer.
type QuantParts struct {
	kind   algo.QKind
	q      []byte
	scales []float32
}

// ReadQuant reads the tensor of spec for all layers as one quantized matrix; the type of
// layer 0 gives the kind. It gives nil if layer 0 is a float type.
//
// Benchmark: BenchmarkLoad.
func ReadQuant(g *File, cfg gpt.Config, spec TensorSpec) (*algo.QMatrix, error) {
	var (
		rows, cols, _ = gpt.QuantShape(cfg, spec.index)
		layers        = spec.Layers(cfg)
		want          = spec.dims(cfg.NEmbd(), cfg.VocabSize(), cfg.BlockSize())
	)

	first, ok := g.Tensor(spec.Name(0))
	if !ok {
		return nil, fmt.Errorf("%w: tensor %s", ErrMissing, spec.Name(0))
	}

	kind, ok := KindFor(first.Type())
	if !ok {
		return nil, nil //nolint:nilnil // a float tensor: no quantized matrix
	}

	var (
		block, bytes = kind.QInfo()
		blocks       = rows * cols / block
		parts        = QuantParts{
			kind:   kind,
			q:      make([]byte, 0, blocks*bytes),
			scales: make([]float32, 0, blocks),
		}
	)

	for l := range layers {
		t, raw, err := g.RawTensor(spec.Name(l))
		if err != nil {
			return nil, err
		}

		if !slices.Equal(t.Dims(), want) {
			return nil, fmt.Errorf("%w: tensor %s has the sizes %v, not %v", ErrModel,
				t.Name(), t.Dims(), want)
		}

		if err := parts.Add(t, raw, rows/layers); err != nil {
			return nil, fmt.Errorf("tensor %s: %w", t.Name(), err)
		}
	}

	m, err := algo.NewQMatrix(kind, cols, parts.q, parts.scales)
	if err != nil {
		return nil, fmt.Errorf("tensor %s: %w", spec.Name(0), err)
	}

	if m.Rows() != rows {
		return nil, fmt.Errorf("%w: tensor %s has %d rows, not %d", ErrModel, spec.Name(0),
			m.Rows(), rows)
	}

	return m, nil
}

// Add appends the blocks of one tensor (rows rows): the blocks as they are if the type
// has the kind of p, else the tensor quantized again from its float32 values.
//
// Benchmark: BenchmarkLoad.
func (p *QuantParts) Add(t Tensor, raw []byte, rows int) error {
	if k, ok := DirectKinds()[t.Type()]; ok && k == p.kind {
		size := TypeInfos()[t.Type()].blockBytes

		for at := 0; at < len(raw); at += size {
			p.scales = append(
				p.scales,
				HalfToFloat(binary.LittleEndian.Uint16(raw[at:])),
			)
			p.q = append(p.q, raw[at+HalfBytes:at+size]...)
		}

		return nil
	}

	n, _ := t.Elements()

	x, err := Dequantize(t.Type(), raw, n)
	if err != nil {
		return err
	}

	m, err := algo.Quantize(p.kind, x, rows, n/rows)
	if err != nil {
		return fmt.Errorf("quantize: %w", err)
	}

	q, scales := m.Parts()
	p.q, p.scales = append(p.q, q...), append(p.scales, scales...)

	return nil
}
