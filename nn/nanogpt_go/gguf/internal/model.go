package internal

// Export and Load: a GPT model of package gpt as a GGUF file of the architecture "gpt2" of
// llama.cpp, and back. The tensors of a layer are slices of the tensors of package gpt,
// which have all layers in one tensor.

import (
	"errors"
	"fmt"
	"math"
	"slices"

	"github.com/thebagchi/jexp/nn/nanogpt_go/gpt"
	"github.com/thebagchi/jexp/nn/nanogpt_go/simd/algo"
	"github.com/thebagchi/jexp/nn/nanogpt_go/tokenizer"
)

// The keys of the model.
//
// Revisions:
//   - 2026-12-19 00:19: initial creation
const (
	KeyArch        = "general.architecture"
	KeyName        = "general.name"
	KeyFileType    = "general.file_type"
	KeyQuantVer    = "general.quantization_version"
	KeyContext     = "gpt2.context_length"
	KeyEmbd        = "gpt2.embedding_length"
	KeyFF          = "gpt2.feed_forward_length"
	KeyBlocks      = "gpt2.block_count"
	KeyHeads       = "gpt2.attention.head_count"
	KeyHeadsKV     = "gpt2.attention.head_count_kv"
	KeyNormEps     = "gpt2.attention.layer_norm_epsilon"
	KeyVocabSize   = "gpt2.vocab_size"
	KeyNanoVocab   = "nanogpt_go.vocab"
	KeyNanoDataset = "nanogpt_go.dataset"
)

// Arch is the architecture of the models of package gpt in llama.cpp.
//
// Revisions:
//   - 2026-12-19 00:19: initial creation
const (
	Arch = "gpt2"
)

// NormEps is the epsilon of the layernorms of package gpt (nn.LayerNorm of PyTorch);
// EpsTolerance is the difference that Load accepts in a file.
//
// Revisions:
//   - 2026-12-19 00:19: initial creation
const (
	NormEps      = 1e-5
	EpsTolerance = 1e-9
)

// MlpRatio is the width of the MLP divided by n_embd; QkvParts is the number of matrices
// in attn_qkv.
//
// Revisions:
//   - 2026-12-19 00:19: initial creation
const (
	MlpRatio = 4
	QkvParts = 3
)

// The values of general.file_type (llama_ftype) for the types of Export.
//
// Revisions:
//   - 2026-12-19 00:19: initial creation
//   - 2026-12-19 10:31: quantized matrices, Q1_0, SWAR decoders, var blocks
const (
	FileF32  uint32 = 0
	FileF16  uint32 = 1
	FileQ4_0 uint32 = 2
	FileQ8_0 uint32 = 7
	FileQ1_0 uint32 = 40
)

// EmbedTensors is the number of tensors of package gpt before the layer tensors (wte and
// wpe); NormTensors is the number after them (ln_f).
//
// Revisions:
//   - 2026-12-19 00:19: initial creation
const (
	EmbedTensors = 2
	NormTensors  = 2
)

// QuantVersion is the value of general.quantization_version for quantized tensors.
//
// Revisions:
//   - 2026-12-19 00:19: initial creation
const (
	QuantVersion = 2
)

// OutputWeight is the name of the output matrix, if it is not token_embd.weight.
//
// Revisions:
//   - 2026-12-19 00:19: initial creation
const (
	OutputWeight = "output.weight"
)

// ErrModel is the error for a GGUF file that package gpt cannot use.
//
// Revisions:
//   - 2026-12-19 00:19: initial creation
var (
	ErrModel = errors.New("GGUF model not supported")
)

// ExportOptions are the settings of Export: the output file, the type of the matrices, the
// model name and the number of goroutines.
//
// Revisions:
//   - 2026-12-19 00:19: initial creation
//   - 2026-12-21 21:09: read and write GGUF files with several cores
type ExportOptions struct {
	out     string
	typ     Type
	name    string
	threads int
}

// LoadOptions are the settings of LoadWith: the file, the reader of the quantized matrices and
// the number of goroutines.
//
// Revisions:
//   - 2026-12-21 21:09: initial creation
type LoadOptions struct {
	path    string
	read    QuantReader
	threads int
}

// TensorSpec is a tensor of the GGUF file for tensor index of package gpt: its name (with
// %d for the layer number), whether it is a matrix (written with the type of the export),
// whether it is a bias, and its sizes in the file.
//
// Revisions:
//   - 2026-12-19 00:19: initial creation
type TensorSpec struct {
	index  int
	name   string
	matrix bool
	bias   bool
	dims   func(c, v, t int) []int
}

// NewExportOptions gives the settings to write a GGUF file to out: float32 values, no name,
// and one goroutine for each CPU.
//
// Revisions:
//   - 2026-12-19 00:19: initial creation
//   - 2026-12-21 21:09: read and write GGUF files with several cores
func NewExportOptions(out string) ExportOptions {
	return ExportOptions{out: out, typ: TypeF32, name: "", threads: 0}
}

// WithType gives o with the type of the matrices: TypeF32, TypeF16, TypeQ8_0, TypeQ4_0 or
// TypeQ1_0.
// The vectors (layernorms and biases) and the position embedding stay float32.
//
// Revisions:
//   - 2026-12-19 00:19: initial creation
//   - 2026-12-19 10:31: quantized matrices, Q1_0, SWAR decoders, var blocks
func (o ExportOptions) WithType(t Type) ExportOptions {
	o.typ = t

	return o
}

// WithName gives o with the model name (general.name).
//
// Revisions:
//   - 2026-12-19 00:19: initial creation
func (o ExportOptions) WithName(name string) ExportOptions {
	o.name = name

	return o
}

// WithThreads gives o with n goroutines that convert the values; less than 1 gives one for each
// CPU.
//
// Revisions:
//   - 2026-12-21 21:09: initial creation
func (o ExportOptions) WithThreads(n int) ExportOptions {
	o.threads = n

	return o
}

// NewLoadOptions gives the settings to read a GGUF file as Load: the quantized matrices stay
// quantized, and one goroutine for each CPU.
//
// Revisions:
//   - 2026-12-21 21:09: initial creation
func NewLoadOptions(path string) LoadOptions {
	return LoadOptions{path: path, read: ReadQuants, threads: 0}
}

// WithFloat gives o for a model with float32 values only, as LoadFloat.
//
// Revisions:
//   - 2026-12-21 21:09: initial creation
func (o LoadOptions) WithFloat() LoadOptions {
	o.read = NoQuants

	return o
}

// WithThreads gives o with n goroutines that read and convert the values; less than 1 gives one
// for each CPU.
//
// Revisions:
//   - 2026-12-21 21:09: initial creation
func (o LoadOptions) WithThreads(n int) LoadOptions {
	o.threads = n

	return o
}

// TensorSpecs gives the GGUF tensors of a model of package gpt, in the order of the file.
//
// Revisions:
//   - 2026-12-19 00:19: initial creation
func TensorSpecs() []TensorSpec {
	vec := func(c, _, _ int) []int {
		return []int{c}
	}

	return []TensorSpec{
		{0, "token_embd.weight", true, false, func(c, v, _ int) []int {
			return []int{c, v}
		}},
		{1, "position_embd.weight", false, false, func(c, _, t int) []int {
			return []int{c, t}
		}},
		{2, "blk.%d.attn_norm.weight", false, false, vec},
		{3, "blk.%d.attn_norm.bias", false, true, vec},
		{4, "blk.%d.attn_qkv.weight", true, false, func(c, _, _ int) []int {
			return []int{c, QkvParts * c}
		}},
		{5, "blk.%d.attn_qkv.bias", false, true, func(c, _, _ int) []int {
			return []int{QkvParts * c}
		}},
		{6, "blk.%d.attn_output.weight", true, false, func(c, _, _ int) []int {
			return []int{c, c}
		}},
		{7, "blk.%d.attn_output.bias", false, true, vec},
		{8, "blk.%d.ffn_norm.weight", false, false, vec},
		{9, "blk.%d.ffn_norm.bias", false, true, vec},
		{10, "blk.%d.ffn_up.weight", true, false, func(c, _, _ int) []int {
			return []int{c, MlpRatio * c}
		}},
		{11, "blk.%d.ffn_up.bias", false, true, func(c, _, _ int) []int {
			return []int{MlpRatio * c}
		}},
		{12, "blk.%d.ffn_down.weight", true, false, func(c, _, _ int) []int {
			return []int{MlpRatio * c, c}
		}},
		{13, "blk.%d.ffn_down.bias", false, true, vec},
		{14, "output_norm.weight", false, false, vec},
		{15, "output_norm.bias", false, true, vec},
	}
}

// Layered tells if a tensor of package gpt has one part for each layer.
//
// Revisions:
//   - 2026-12-19 00:19: initial creation
func (s TensorSpec) Layered() bool {
	return s.index >= EmbedTensors && s.index < gpt.NumTensors-NormTensors
}

// Name gives the name of the tensor for layer l.
//
// Revisions:
//   - 2026-12-19 00:19: initial creation
func (s TensorSpec) Name(l int) string {
	if !s.Layered() {
		return s.name
	}

	return fmt.Sprintf(s.name, l)
}

// Size gives the number of values of the tensor (one layer).
//
// Revisions:
//   - 2026-12-19 00:19: initial creation
func (s TensorSpec) Size(cfg gpt.Config) int {
	n := 1
	for _, d := range s.dims(cfg.NEmbd(), cfg.VocabSize(), cfg.BlockSize()) {
		n *= d
	}

	return n
}

// Layers gives the number of parts of the tensor: n_layer or 1.
//
// Revisions:
//   - 2026-12-19 00:19: initial creation
func (s TensorSpec) Layers(cfg gpt.Config) int {
	if s.Layered() {
		return cfg.NLayer()
	}

	return 1
}

// Export writes a model and its vocabulary as a GGUF file. A model without biases gets
// biases of zero, because llama.cpp needs them. It gives ErrModel for a nil, closed or zero
// model, a nil or empty vocabulary, or a vocabulary with more tokens than vocab_size.
//
// Revisions:
//   - 2026-12-19 00:19: initial creation
//   - 2026-12-19 10:31: quantized matrices, Q1_0, SWAR decoders, var blocks
//   - 2026-12-21 21:09: read and write GGUF files with several cores
//   - 2026-12-29 09:00: ErrModel for no model or no vocabulary, not a panic
func Export(m *gpt.GPT, vocab *tokenizer.Vocab, opt ExportOptions) error {
	switch {
	case m == nil || m.NumParams() == 0:
		return fmt.Errorf("%w: no model (nil, closed or not made by gpt.New)", ErrModel)
	case vocab.Size() == 0:
		return fmt.Errorf("%w: no vocabulary (nil or empty)", ErrModel)
	}

	var (
		b   = NewBuilder()
		cfg = m.Config()
	)

	if vocab.Size() > cfg.VocabSize() {
		return fmt.Errorf("%w: %d tokens for vocab_size %d", ErrModel, vocab.Size(),
			cfg.VocabSize())
	}

	b.SetThreads(opt.threads)
	SetModelKeys(b, cfg, opt)
	SetVocabKeys(b, vocab, cfg.VocabSize())

	if err := AddTensors(b, m, opt.typ); err != nil {
		return err
	}

	return b.Write(opt.out)
}

// SetModelKeys sets the keys of the architecture and of the model size.
//
// Revisions:
//   - 2026-12-19 00:19: initial creation
func SetModelKeys(b *Builder, cfg gpt.Config, opt ExportOptions) {
	b.Set(KeyArch, Arch)

	if opt.name != "" {
		b.Set(KeyName, opt.name)
	}

	b.Set(KeyFileType, FileType(opt.typ))

	if opt.typ != TypeF32 && opt.typ != TypeF16 {
		b.Set(KeyQuantVer, uint32(QuantVersion))
	}

	values := []struct {
		key   string
		value int
	}{
		{KeyContext, cfg.BlockSize()},
		{KeyEmbd, cfg.NEmbd()},
		{KeyFF, MlpRatio * cfg.NEmbd()},
		{KeyBlocks, cfg.NLayer()},
		{KeyHeads, cfg.NHead()},
		{KeyVocabSize, cfg.VocabSize()},
	}

	for _, kv := range values {
		b.Set(kv.key, uint32(kv.value)) //nolint:gosec // model sizes fit in 32 bits
	}

	b.Set(KeyNormEps, float32(NormEps))
}

// FileType gives general.file_type (llama_ftype) for the type of the matrices.
//
// Revisions:
//   - 2026-12-19 00:19: initial creation
//   - 2026-12-19 10:31: quantized matrices, Q1_0, SWAR decoders, var blocks
func FileType(t Type) uint32 {
	return map[Type]uint32{
		TypeF32:  FileF32,
		TypeF16:  FileF16,
		TypeQ4_0: FileQ4_0,
		TypeQ8_0: FileQ8_0,
		TypeQ1_0: FileQ1_0,
	}[t]
}

// MatrixType gives the type of the matrix tensor i of package gpt in a file of type t: for
// a quantized t the type of gpt.TensorKind (token_embd stays Q8_0 in a Q4_0 or Q1_0 file),
// else t.
//
// No benchmark: a loop over the 3 quantized types, not over data.
//
// Revisions:
//   - 2026-12-22 21:28: initial creation
func MatrixType(i int, t Type) Type {
	kind, ok := DirectKinds()[t]
	if !ok {
		return t
	}

	want := gpt.TensorKind(i, kind)

	for typ, k := range DirectKinds() {
		if k == want {
			return typ
		}
	}

	return t
}

// AddTensors adds all tensors of the model. The matrices get the type of MatrixType, the
// other tensors float32.
//
// Revisions:
//   - 2026-12-19 00:19: initial creation
//   - 2026-12-19 10:31: quantized matrices, Q1_0, SWAR decoders, var blocks
//   - 2026-12-21 21:09: convert the weights of GGUF files faster
//   - 2026-12-22 21:28: wte in Q8_0 for Q4_0 and Q1_0, and an own Team for CropBlockSize
func AddTensors(b *Builder, m *gpt.GPT, t Type) error {
	cfg := m.Config()
	if m.Quantized() {
		return fmt.Errorf("%w: export a float32 model (gguf.LoadFloat)", gpt.ErrQuantized)
	}

	c, v, ctx := cfg.NEmbd(), cfg.VocabSize(), cfg.BlockSize()

	for _, s := range OrderedSpecs(cfg.NLayer()) {
		spec, l := s.spec, s.layer

		var (
			n   = spec.Size(cfg)
			x   []float32
			typ = TypeF32
		)

		if spec.bias && !cfg.Bias() {
			x = make([]float32, n) // a model without biases gets zeros
		} else {
			x = m.Tensor(spec.index)[l*n : (l+1)*n]
		}

		if spec.matrix {
			typ = MatrixType(spec.index, t)
		}

		if err := b.AddTensor(spec.Name(l), spec.dims(c, v, ctx), typ, x); err != nil {
			return err
		}
	}

	return nil
}

// LayerSpec is a tensor spec for one layer (layer 0 for a tensor without layers).
//
// Revisions:
//   - 2026-12-19 00:19: initial creation
type LayerSpec struct {
	spec  TensorSpec
	layer int
}

// OrderedSpecs gives the tensors in the order of llama.cpp: the embeddings, the tensors of
// layer 0, of layer 1, ..., then the last layernorm.
//
// Benchmark: BenchmarkExport, BenchmarkLoad.
//
// Revisions:
//   - 2026-12-19 00:19: initial creation
//   - 2026-12-19 21:41: a benchmark for each function, convention check
func OrderedSpecs(layers int) []LayerSpec {
	var first, blocks, last []LayerSpec

	specs := TensorSpecs()

	for _, s := range specs {
		switch {
		case s.index < EmbedTensors:
			first = append(first, LayerSpec{spec: s, layer: 0})
		case !s.Layered():
			last = append(last, LayerSpec{spec: s, layer: 0})
		}
	}

	for l := range layers {
		for _, s := range specs {
			if s.Layered() {
				blocks = append(blocks, LayerSpec{spec: s, layer: l})
			}
		}
	}

	return append(append(first, blocks...), last...)
}

// Load reads a GGUF file of the architecture "gpt2" into a model of package gpt, and its
// vocabulary: the key nanogpt_go.vocab, or the tokens of a byte-level BPE. The quantized
// matrices stay quantized (qload.go).
//
// Revisions:
//   - 2026-12-19 00:19: initial creation
//   - 2026-12-19 10:31: quantized matrices, Q1_0, SWAR decoders, var blocks
//   - 2026-12-21 21:09: read and write GGUF files with several cores
func Load(path string) (*gpt.GPT, *tokenizer.Vocab, error) {
	return LoadWith(NewLoadOptions(path))
}

// LoadFloat reads a GGUF file as Load; all tensors become float32.
//
// Revisions:
//   - 2026-12-19 10:31: initial creation
//   - 2026-12-21 21:09: read and write GGUF files with several cores
func LoadFloat(path string) (*gpt.GPT, *tokenizer.Vocab, error) {
	return LoadWith(NewLoadOptions(path).WithFloat())
}

// QuantReader gives the quantized matrices of a GGUF file for a model of size cfg:
// ReadQuants, or NoQuants for a float32 model.
//
// Revisions:
//   - 2026-12-19 10:31: initial creation
type QuantReader func(g *File, cfg gpt.Config) ([gpt.NumTensors]*algo.QMatrix, error)

// NoQuants gives no quantized matrices: all tensors become float32.
//
// Revisions:
//   - 2026-12-19 10:31: initial creation
func NoQuants(*File, gpt.Config) ([gpt.NumTensors]*algo.QMatrix, error) {
	var none [gpt.NumTensors]*algo.QMatrix

	return none, nil
}

// LoadWith reads a GGUF file as Load, with the settings opt.
//
// Revisions:
//   - 2026-12-19 10:31: initial creation
//   - 2026-12-21 21:09: read and write GGUF files with several cores
//   - 2026-12-28 10:00: Close the model on an error
func LoadWith(opt LoadOptions) (*gpt.GPT, *tokenizer.Vocab, error) {
	g, err := Open(opt.path)
	if err != nil {
		return nil, nil, err
	}

	g.SetThreads(opt.threads)

	defer func() {
		_ = g.Close()
	}()

	m, err := LoadModel(g, opt.read)
	if err != nil {
		return nil, nil, fmt.Errorf("%s: %w", opt.path, err)
	}

	vocab, err := LoadVocab(g)
	if err != nil {
		return nil, nil, fmt.Errorf("%s: %w", opt.path, errors.Join(err, m.Close()))
	}

	return m, vocab, nil
}

// LoadModel makes the model of an open GGUF file, with the quantized matrices of read.
//
// Revisions:
//   - 2026-12-19 00:19: initial creation
//   - 2026-12-19 10:31: quantized matrices, Q1_0, SWAR decoders, var blocks
//   - 2026-12-28 10:00: Close the model on an error
//   - 2027-01-02 12:56: CheckDims before the memory of the model
func LoadModel(g *File, read QuantReader) (*gpt.GPT, error) {
	cfg, err := ModelConfig(g)
	if err != nil {
		return nil, err
	}

	if err := CheckDims(g, cfg); err != nil {
		return nil, err
	}

	bias, err := HasBias(g, cfg.NLayer())
	if err != nil {
		return nil, err
	}

	cfg = cfg.WithBias(bias)

	q, err := read(g, cfg)
	if err != nil {
		return nil, err
	}

	m, err := gpt.NewQuantized(cfg, q)
	if err != nil {
		return nil, fmt.Errorf("make the model: %w", err)
	}

	if err := ReadTensors(g, m); err != nil {
		return nil, errors.Join(err, m.Close())
	}

	if err := CheckOutput(g); err != nil {
		return nil, errors.Join(err, m.Close())
	}

	return m, nil
}

// ModelConfig reads the size of the model from the keys and from token_embd.weight.
//
// Revisions:
//   - 2026-12-19 00:19: initial creation
func ModelConfig(g *File) (gpt.Config, error) {
	var none gpt.Config

	if arch, _ := g.String(KeyArch); arch != Arch {
		return none, fmt.Errorf("%w: architecture %q (only %q)", ErrModel, arch, Arch)
	}

	sizes, err := ReadSizes(g)
	if err != nil {
		return none, err
	}

	if err := CheckShape(g, sizes); err != nil {
		return none, err
	}

	c := sizes[KeyEmbd]

	emb, ok := g.Tensor(TensorSpecs()[0].name)
	if dims := emb.Dims(); !ok || len(dims) != 2 || dims[0] != c {
		return none, fmt.Errorf("%w: token_embd.weight", ErrMissing)
	}

	return gpt.NewConfig(sizes[KeyContext], emb.Dims()[1]).
		WithLayers(sizes[KeyBlocks], sizes[KeyHeads], c), nil
}

// ReadSizes reads the keys of the model size.
//
// Benchmark: BenchmarkLoad.
//
// Revisions:
//   - 2026-12-19 00:19: initial creation
//   - 2026-12-19 21:41: a benchmark for each function, convention check
func ReadSizes(g *File) (map[string]int, error) {
	sizes := map[string]int{}

	for _, key := range []string{KeyContext, KeyEmbd, KeyFF, KeyBlocks, KeyHeads} {
		v, ok := g.Uint(key)
		if !ok || v == 0 || v > math.MaxInt32 {
			return nil, fmt.Errorf("%w: key %s", ErrMissing, key)
		}

		sizes[key] = int(v)
	}

	return sizes, nil
}

// CheckShape makes sure that package gpt can make a model of this shape: as many key and
// value heads as heads, the layernorm epsilon of PyTorch, and an MLP of 4 * n_embd.
//
// Revisions:
//   - 2026-12-19 00:19: initial creation
func CheckShape(g *File, sizes map[string]int) error {
	c, heads := sizes[KeyEmbd], sizes[KeyHeads]

	if kv, ok := g.Uint(KeyHeadsKV); ok && kv != uint64(heads) { //nolint:gosec // > 0
		return fmt.Errorf("%w: %d key and value heads for %d heads", ErrModel, kv, heads)
	}

	if eps, ok := g.Float(KeyNormEps); ok && math.Abs(eps-NormEps) > EpsTolerance {
		return fmt.Errorf("%w: layernorm epsilon %g (only %g)", ErrModel, eps, NormEps)
	}

	if sizes[KeyFF] != MlpRatio*c || c%heads != 0 {
		return fmt.Errorf("%w: n_embd %d, %d heads, feed-forward %d", ErrModel, c, heads,
			sizes[KeyFF])
	}

	return nil
}

// HasBias tells if one of the bias tensors has a value that is not zero. A model of
// package gpt without biases is faster.
//
// Benchmark: BenchmarkLoad.
//
// Revisions:
//   - 2026-12-19 00:19: initial creation
//   - 2026-12-19 21:41: a benchmark for each function, convention check
func HasBias(g *File, layers int) (bool, error) {
	for _, s := range OrderedSpecs(layers) {
		if !s.spec.bias {
			continue
		}

		x, err := g.ReadTensor(s.spec.Name(s.layer))
		if err != nil {
			return false, err
		}

		for _, v := range x {
			if v != 0 {
				return true, nil
			}
		}
	}

	return false, nil
}

// CheckDims makes sure that the file has each tensor of a model of size cfg, with a known type
// and the sizes of the model. Thus the memory of the model cannot be much larger than the file
// (Open checked that the data of each tensor is in the file).
//
// Benchmark: BenchmarkLoad.
//
// Revisions:
//   - 2027-01-02 12:56: initial creation (from ReadTensors)
func CheckDims(g *File, cfg gpt.Config) error {
	// Each layer has tensors: do not make the list of the tensors for a damaged count.
	if cfg.NLayer() > len(g.tensors) {
		return fmt.Errorf("%w: %d layers, the file has %d tensors", ErrMissing,
			cfg.NLayer(), len(g.tensors))
	}

	types := TypeInfos()

	for _, s := range OrderedSpecs(cfg.NLayer()) {
		name := s.spec.Name(s.layer)

		t, ok := g.Tensor(name)
		if !ok {
			return fmt.Errorf("%w: tensor %s", ErrMissing, name)
		}

		if _, ok := types[t.typ]; !ok {
			return fmt.Errorf("tensor %s: %w: %v", name, ErrType, t.typ)
		}

		want := s.spec.dims(cfg.NEmbd(), cfg.VocabSize(), cfg.BlockSize())
		if !slices.Equal(t.Dims(), want) {
			return fmt.Errorf("%w: tensor %s has the sizes %v, not %v", ErrModel, name,
				t.Dims(), want)
		}
	}

	return nil
}

// ReadTensors reads all tensors into the parameters of m. CheckDims checked their sizes.
//
// Benchmark: BenchmarkLoad.
//
// Revisions:
//   - 2026-12-19 00:19: initial creation
//   - 2026-12-19 10:31: quantized matrices, Q1_0, SWAR decoders, var blocks
//   - 2026-12-19 21:41: a benchmark for each function, convention check
//   - 2026-12-21 21:09: convert the weights of GGUF files faster
func ReadTensors(g *File, m *gpt.GPT) error {
	cfg := m.Config()

	for _, s := range OrderedSpecs(cfg.NLayer()) {
		spec, l := s.spec, s.layer
		if (spec.bias && !cfg.Bias()) || m.QuantTensor(spec.index) != nil {
			continue
		}

		n := spec.Size(cfg)
		if err := g.ReadInto(spec.Name(l), m.Tensor(spec.index)[l*n:(l+1)*n]); err != nil {
			return err
		}
	}

	return nil
}

// CheckOutput makes sure that output.weight, if the file has it, has the values of the
// token embedding: package gpt uses one matrix for both.
//
// Revisions:
//   - 2026-12-19 00:19: initial creation
//   - 2026-12-19 10:31: quantized matrices, Q1_0, SWAR decoders, var blocks
func CheckOutput(g *File) error {
	if _, ok := g.Tensor(OutputWeight); !ok {
		return nil
	}

	out, err := g.ReadTensor(OutputWeight)
	if err != nil {
		return err
	}

	wte, err := g.ReadTensor(TensorSpecs()[0].Name(0))
	if err != nil {
		return err
	}

	if !slices.Equal(out, wte) {
		return fmt.Errorf("%w: output.weight is not token_embd.weight", ErrModel)
	}

	return nil
}
