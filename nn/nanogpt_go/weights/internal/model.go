package internal

// The tensors of a nanogpt_go model and their names in a nanoGPT state_dict. Tensor i of
// the model has all layers, one after the other; each layer is the PyTorch tensor in the
// layout of nanoGPT (a Linear weight is (out, in)). tools/export.py makes the same order
// (TENSORS, go_tensors).

import (
	"context"
	"errors"
	"fmt"
	"math"
	"slices"
	"strconv"
	"strings"

	"github.com/thebagchi/jexp/nn/nanogpt_go/gpt"
)

// The prefixes of the nanoGPT names: of all tensors, of a layer, and of a model of
// torch.compile.
//
// Revisions:
//   - 2026-12-30 14:46: initial creation
const (
	PrefixModel   = "transformer."
	PrefixLayer   = "transformer.h."
	PrefixCompile = "_orig_mod."
)

// The Go names of the tensors that are not in a layer, and the names that a source file can
// have but the model does not read: lm_head shares wte, attn.bias and attn.masked_bias are
// the causal masks of nanoGPT and Hugging Face.
//
// Revisions:
//   - 2026-12-30 14:46: initial creation
const (
	NameWte        = "wte"
	NameWpe        = "wpe"
	NameFinalNorm  = "ln_f."
	NameLmHead     = "lm_head.weight"
	NameMask       = ".attn.bias"
	NameMaskedBias = ".attn.masked_bias"
	NameWeight     = ".weight"
)

// The Go names of the matrices of a layer whose shape is not (n_embd).
//
// Revisions:
//   - 2026-12-30 14:46: initial creation
const (
	NameQkvWeight  = "attn.c_attn.weight"
	NameQkvBias    = "attn.c_attn.bias"
	NameProjWeight = "attn.c_proj.weight"
	NameFcWeight   = "mlp.c_fc.weight"
	NameFcBias     = "mlp.c_fc.bias"
	NameMlpProj    = "mlp.c_proj.weight"
)

// QkvParts is the number of matrices in c_attn (q, k, v); MlpRatio the width of the MLP in
// units of n_embd.
//
// Revisions:
//   - 2026-12-30 14:46: initial creation
const (
	QkvParts = 3
	MlpRatio = 4
)

// ErrOption is the error for a wrong option or a wrong use of Options.
//
// Revisions:
//   - 2026-12-30 14:46: initial creation
var (
	ErrOption = errors.New("bad option")
)

// Source gives the tensors of a state_dict by their nanoGPT names. Read writes the values of
// the tensor name, in the layout of nanoGPT with the shape shape, into dst; Extra gives the
// names of the tensors of the file that no Read took, without lm_head.weight and the masks.
//
// Revisions:
//   - 2026-12-30 14:46: initial creation
type Source interface {
	Read(name string, shape []int, dst []float32) error
	Extra() []string
}

// Job is one conversion: the size of the model, its information (data set, iterations,
// best validation loss) and the output file.
//
// Revisions:
//   - 2026-12-30 14:46: initial creation
type Job struct {
	cfg  gpt.Config
	info gpt.Info
	out  string
}

// Key gives the nanoGPT name of the Go tensor name in layer l (l is not used for a tensor
// that is not in a layer).
//
// Revisions:
//   - 2026-12-30 14:46: initial creation
func Key(name string, l int) string {
	switch {
	case name == NameWte || name == NameWpe:
		return PrefixModel + name + NameWeight
	case strings.HasPrefix(name, NameFinalNorm):
		return PrefixModel + name
	}

	return PrefixLayer + strconv.Itoa(l) + "." + name
}

// InLayer tells if the Go tensor name has one part for each layer.
//
// Revisions:
//   - 2026-12-30 14:46: initial creation
func InLayer(name string) bool {
	return name != NameWte && name != NameWpe && !strings.HasPrefix(name, NameFinalNorm)
}

// ShapeOf gives the nanoGPT shape of the Go tensor name (of one layer) for a model of size
// cfg.
//
// Revisions:
//   - 2026-12-30 14:46: initial creation
func ShapeOf(name string, cfg gpt.Config) []int {
	c := cfg.NEmbd()

	switch name {
	case NameWte:
		return []int{cfg.VocabSize(), c}
	case NameWpe:
		return []int{cfg.BlockSize(), c}
	case NameQkvWeight:
		return []int{QkvParts * c, c}
	case NameQkvBias:
		return []int{QkvParts * c}
	case NameProjWeight:
		return []int{c, c}
	case NameFcWeight:
		return []int{MlpRatio * c, c}
	case NameFcBias:
		return []int{MlpRatio * c}
	case NameMlpProj:
		return []int{c, MlpRatio * c}
	}

	return []int{c}
}

// Numel gives the product of a shape (1 for no dimension); -1 if it does not fit in an int.
// The sizes must be 0 or more.
//
// No benchmark: a product of at most 4 sizes.
//
// Revisions:
//   - 2026-12-30 14:46: initial creation
//   - 2027-01-02 12:56: -1 for a product that does not fit
func Numel(shape []int) int {
	n := 1
	for _, d := range shape {
		if d != 0 && n > math.MaxInt/d {
			return -1
		}

		n *= d
	}

	return n
}

// Ignored tells if a name of a source file is a tensor that the model does not need:
// lm_head.weight (it shares wte) and the causal masks.
//
// Revisions:
//   - 2026-12-30 14:46: initial creation
func Ignored(name string) bool {
	return strings.HasSuffix(name, NameLmHead) || strings.HasSuffix(name, NameMask) ||
		strings.HasSuffix(name, NameMaskedBias)
}

// FillModel reads the tensors of src into m, in the Go order, one layer at a time. It stops
// when ctx ends, and gives ErrFormat for a tensor of the file that the model does not have.
//
// Benchmark: BenchmarkConvert.
//
// Revisions:
//   - 2026-12-30 14:46: initial creation
func FillModel(ctx context.Context, m *gpt.GPT, src Source) error {
	cfg := m.Config()

	for i := range gpt.NumTensors {
		var (
			dst    = m.Tensor(i)
			name   = gpt.TensorName(i)
			shape  = ShapeOf(name, cfg)
			layers = 1
		)

		if InLayer(name) {
			layers = cfg.NLayer()
		}

		if len(dst) == 0 {
			continue // a bias of a model without biases
		}

		per := Numel(shape)
		if per*layers != len(dst) {
			return fmt.Errorf(
				"%w: tensor %s has %d values, not %d x %d",
				ErrFormat,
				name,
				len(dst),
				layers,
				per,
			)
		}

		for l := range layers {
			if err := context.Cause(ctx); err != nil {
				return fmt.Errorf("convert: %w", err)
			}

			if err := src.Read(Key(name, l), shape, dst[l*per:(l+1)*per]); err != nil {
				return err
			}
		}
	}

	if extra := src.Extra(); len(extra) > 0 {
		return fmt.Errorf("%w: the model has no tensor %s", ErrFormat,
			strings.Join(extra, ", "))
	}

	return nil
}

// Convert makes the model of job.cfg, reads the tensors of src into it (FillModel) and
// writes it into job.out with job.info. It gives the number of parameters of the file (with
// wpe, as tools/export.py counts them).
//
// Benchmark: BenchmarkConvert.
//
// Revisions:
//   - 2026-12-30 14:46: initial creation
//   - 2026-12-30 14:57: the count of the file, with wpe
func Convert(ctx context.Context, src Source, job Job) (int, error) {
	m, err := gpt.New(job.cfg)
	if err != nil {
		return 0, fmt.Errorf("convert: %w", err)
	}

	defer func() {
		_ = m.Close()
	}()

	if err := FillModel(ctx, m, src); err != nil {
		return 0, err
	}

	if err := m.Save(job.out, job.info); err != nil {
		return 0, fmt.Errorf("convert: %w", err)
	}

	return gpt.ParamCount(job.cfg), nil
}

// SortedExtra gives the names of names that used does not have and that Ignored does not
// skip, sorted.
//
// No benchmark: one pass over the names of a file, one time.
//
// Revisions:
//   - 2026-12-30 14:46: initial creation
func SortedExtra(names []string, used map[string]bool) []string {
	var extra []string

	for _, n := range names {
		if !used[n] && !Ignored(n) {
			extra = append(extra, n)
		}
	}

	slices.Sort(extra)

	return extra
}
