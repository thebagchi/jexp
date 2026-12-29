package internal

// The quantized matrices of a GGUF file: Load keeps the matrices of a Q8_0, Q4_0 or Q1_0
// file quantized (algo.QMatrix, the same blocks with a float32 scale), so that the model
// needs about the memory of the file. A matrix of another quantized type (Q4_1, Q5_0,
// Q2_K ... Q6_K) changes into Q8_0; a float matrix (F32, F16, BF16) stays float32.

import (
	"fmt"
	"slices"

	"github.com/thebagchi/jexp/nn/nanogpt_go/gpt"
	"github.com/thebagchi/jexp/nn/nanogpt_go/simd/algo"
)

// DirectKinds gives the tensor types that have the blocks of a kind of algo.QMatrix.
//
// Revisions:
//   - 2026-12-19 10:31: initial creation
func DirectKinds() map[Type]algo.QKind {
	return map[Type]algo.QKind{
		TypeQ8_0: algo.QKindQ8,
		TypeQ4_0: algo.QKindQ4,
		TypeQ1_0: algo.QKindQ1,
	}
}

// KindFor gives the kind of quantized matrix for a tensor of type t, and false for a float
// type.
//
// Revisions:
//   - 2026-12-19 10:31: initial creation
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
//
// Revisions:
//   - 2026-12-19 10:31: initial creation
//   - 2026-12-19 21:41: a benchmark for each function, convention check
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
//
// Revisions:
//   - 2026-12-19 10:31: initial creation
type QuantParts struct {
	kind   algo.QKind
	q      []byte
	scales []float32
}

// ReadQuant reads the tensor of spec for all layers as one quantized matrix; the type of
// layer 0 gives the kind. It gives nil if layer 0 is a float type.
//
// Benchmark: BenchmarkLoad.
//
// Revisions:
//   - 2026-12-19 10:31: initial creation
//   - 2026-12-19 21:41: a benchmark for each function, convention check
//   - 2026-12-21 21:09: convert the weights of GGUF files faster
//   - 2026-12-21 21:09: read and write GGUF files with several cores
//   - 2026-12-29 09:00: ReadParts is a function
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
			q:      make([]byte, blocks*bytes),
			scales: make([]float32, blocks),
		}
	)

	for l := range layers {
		t, ok := g.Tensor(spec.Name(l))
		if !ok {
			return nil, fmt.Errorf("%w: tensor %s", ErrMissing, spec.Name(l))
		}

		if !slices.Equal(t.Dims(), want) {
			return nil, fmt.Errorf("%w: tensor %s has the sizes %v, not %v", ErrModel,
				t.Name(), t.Dims(), want)
		}

		at := l * (rows / layers) * cols // the first value of the layer

		err := ReadParts(g, t, func(raw []byte, start, end int) error {
			return parts.Put(t.Type(), raw, at+start, at+end)
		})
		if err != nil {
			return nil, err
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

// Put sets the blocks of the values start..end-1 from the raw bytes of type t: the blocks as
// they are if the type has the kind of p, else the values quantized again.
//
// Benchmark: BenchmarkLoad.
//
// Revisions:
//   - 2026-12-19 10:31: initial creation
//   - 2026-12-19 21:41: a benchmark for each function, convention check
//   - 2026-12-21 21:09: read and write GGUF files with several cores
func (p *QuantParts) Put(t Type, raw []byte, start, end int) error {
	var (
		block, bytes = p.kind.QInfo()
		q            = p.q[start/block*bytes : end/block*bytes]
		scales       = p.scales[start/block : end/block]
	)

	if k, ok := DirectKinds()[t]; ok && k == p.kind {
		size := HalfBytes + bytes

		for i := range scales {
			b := raw[i*size : (i+1)*size]
			scales[i] = Half(b, 0)
			copy(q[i*bytes:], b[HalfBytes:])
		}

		return nil
	}

	x, err := Dequantize(t, raw, end-start)
	if err != nil {
		return err
	}

	m, err := algo.Quantize(p.kind, x, 1, len(x))
	if err != nil {
		return fmt.Errorf("quantize: %w", err)
	}

	mq, ms := m.Parts()
	copy(q, mq)
	copy(scales, ms)

	return nil
}
