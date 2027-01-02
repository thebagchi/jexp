package internal

// A reader of a nanoGPT ckpt.pt: a zip file of torch.save, with <name>/data.pkl (the pickle
// of the dict of train.py: model, optimizer, model_args, iter_num, best_val_loss, config),
// <name>/byteorder and one file <name>/data/<key> for each storage. The reader takes the
// model, model_args, iter_num, best_val_loss and config["dataset"]; it does not read the
// optimizer state.

import (
	"archive/zip"
	"fmt"
	"io"
	"math"
	"os"
	"slices"
	"strings"

	"github.com/thebagchi/jexp/nn/nanogpt_go/gpt"
	"github.com/thebagchi/jexp/nn/nanogpt_go/internal/fileio"
)

// The names of the files in the zip file, and the content of byteorder.
//
// Revisions:
//   - 2026-12-30 14:46: initial creation
const (
	FilePickle    = "data.pkl"
	FileByteOrder = "byteorder"
	DirData       = "data/"
	LittleEndian  = "little"
)

// MaxPickle is the largest pickle that the reader takes (100 MiB, as MaxHeader); the data.pkl
// of a GPT-2 has less than 1 MiB. MinValue is the smallest size of a value of a tensor in
// bytes.
//
// Revisions:
//   - 2027-01-02 12:56: initial creation
const (
	MaxPickle = 100 << 20
	MinValue  = 2
)

// The keys of the dict of train.py.
//
// Revisions:
//   - 2026-12-30 14:46: initial creation
const (
	KeyModel     = "model"
	KeyModelArgs = "model_args"
	KeyIterNum   = "iter_num"
	KeyBestVal   = "best_val_loss"
	KeyConfig    = "config"
	KeyDataset   = "dataset"
	KeyBias      = "bias"
)

// The keys of model_args with an integer value, in the order of gpt.NewConfig and
// WithLayers: block_size, vocab_size, n_layer, n_head, n_embd.
//
// Revisions:
//   - 2026-12-30 14:46: initial creation
const (
	ModelArgKeys = "block_size vocab_size n_layer n_head n_embd"
)

// Checkpoint is an open ckpt.pt: the file and its size, the files of the zip by name, the
// prefix of the names, the tensors of the model (without the prefix of torch.compile) in
// order, the dict of train.py, the names that Read took, and a buffer of one tensor. Call
// Close when you do not need it.
//
// Revisions:
//   - 2026-12-30 14:46: initial creation
//   - 2027-01-02 12:56: the size of the file
type Checkpoint struct {
	f       *os.File
	size    int64
	files   map[string]*zip.File
	prefix  string
	tensors map[string]*Tensor
	names   []string
	root    *Dict
	used    map[string]bool
	buf     []byte
}

// OpenCheckpoint opens a ckpt.pt and reads its pickle.
//
// Revisions:
//   - 2026-12-30 14:46: initial creation
func OpenCheckpoint(path string) (*Checkpoint, error) {
	f, err := os.Open(path)
	if err != nil {
		return nil, fmt.Errorf("checkpoint: %w", err)
	}

	c, err := ReadCheckpoint(f)
	if err != nil {
		_ = f.Close()

		return nil, fmt.Errorf("%s: %w", path, err)
	}

	return c, nil
}

// ReadCheckpoint reads the zip directory, the byte order and the pickle of f; the
// Checkpoint then owns f.
//
// Benchmark: BenchmarkConvert.
//
// Revisions:
//   - 2026-12-30 14:46: initial creation
func ReadCheckpoint(f *os.File) (*Checkpoint, error) {
	st, err := f.Stat()
	if err != nil {
		return nil, fmt.Errorf("checkpoint: %w", err)
	}

	zr, err := zip.NewReader(f, st.Size())
	if err != nil {
		return nil, fmt.Errorf("%w: not the zip file of torch.save: %w", ErrFormat, err)
	}

	c := &Checkpoint{
		f:       f,
		size:    st.Size(),
		files:   make(map[string]*zip.File, len(zr.File)),
		prefix:  "",
		tensors: map[string]*Tensor{},
		names:   nil,
		root:    nil,
		used:    map[string]bool{},
		buf:     nil,
	}

	for _, zf := range zr.File {
		c.files[zf.Name] = zf

		if p, ok := PickleFolder(zf.Name); ok && c.root == nil {
			c.prefix, c.root = p, &Dict{keys: nil, values: nil}
		}
	}

	if c.root == nil {
		return nil, fmt.Errorf("%w: the zip file has no %s", ErrFormat, FilePickle)
	}

	if err := c.Load(); err != nil {
		return nil, err
	}

	return c, nil
}

// PickleFolder gives the folder of name (with its slash) when name is the data.pkl of
// torch.save: in the top folder of the zip file, or in no folder.
//
// Revisions:
//   - 2026-12-30 14:57: initial creation
func PickleFolder(name string) (string, bool) {
	p, ok := strings.CutSuffix(name, FilePickle)
	if !ok || p != "" && (strings.Count(p, "/") != 1 || !strings.HasSuffix(p, "/")) {
		return "", false
	}

	return p, true
}

// Load checks the byte order, and reads the pickle and the tensors of the model.
//
// Revisions:
//   - 2026-12-30 14:46: initial creation
func (c *Checkpoint) Load() error {
	if order, err := c.ReadFile(FileByteOrder); err == nil && string(order) != LittleEndian {
		return fmt.Errorf("%w: byte order %q", ErrFormat, order)
	}

	data, err := c.ReadFile(FilePickle)
	if err != nil {
		return err
	}

	v, err := Unpickle(data)
	if err != nil {
		return err
	}

	root, ok := v.(*Dict)
	if !ok {
		return fmt.Errorf("%w: the checkpoint is a %T, not a dict", ErrFormat, v)
	}

	c.root = root

	return c.LoadModel()
}

// LoadModel takes the tensors of root["model"], without the prefix "_orig_mod." of
// torch.compile.
//
// Benchmark: BenchmarkConvert.
//
// Revisions:
//   - 2026-12-30 14:46: initial creation
func (c *Checkpoint) LoadModel() error {
	v, _ := c.root.Get(KeyModel)

	model, ok := v.(*Dict)
	if !ok {
		return fmt.Errorf("%w: the checkpoint has no dict %q", ErrFormat, KeyModel)
	}

	for i, k := range model.keys {
		name, ok1 := k.(string)
		t, ok2 := model.values[i].(*Tensor)

		if !ok1 || !ok2 {
			return fmt.Errorf(
				"%w: model entry %s is a %T",
				ErrFormat,
				Show(k),
				model.values[i],
			)
		}

		name = strings.TrimPrefix(name, PrefixCompile)
		c.tensors[name] = t
		c.names = append(c.names, name)
	}

	return nil
}

// ReadFile gives the content of the file name (after the prefix) of the zip file, at most
// MaxPickle bytes.
//
// Revisions:
//   - 2026-12-30 14:46: initial creation
//   - 2027-01-02 12:56: at most MaxPickle bytes
func (c *Checkpoint) ReadFile(name string) ([]byte, error) {
	zf, ok := c.files[c.prefix+name]
	if !ok {
		return nil, fmt.Errorf("%w: the zip file has no %s%s", ErrFormat, c.prefix, name)
	}

	rc, err := zf.Open()
	if err != nil {
		return nil, fmt.Errorf("%w: %s: %w", ErrFormat, zf.Name, err)
	}

	defer func() {
		_ = rc.Close()
	}()

	data, err := io.ReadAll(io.LimitReader(rc, MaxPickle+1))
	if err != nil {
		return nil, fmt.Errorf("%w: %s: %w", ErrFormat, zf.Name, err)
	}

	if len(data) > MaxPickle {
		return nil, fmt.Errorf("%w: %s has more than %d bytes", ErrFormat, zf.Name,
			MaxPickle)
	}

	return data, nil
}

// Close closes the file. A second Close does nothing.
//
// Revisions:
//   - 2026-12-30 14:46: initial creation
func (c *Checkpoint) Close() error {
	if c.f == nil {
		return nil
	}

	err := c.f.Close()
	c.f = nil

	if err != nil {
		return fmt.Errorf("checkpoint: %w", err)
	}

	return nil
}

// Read writes the tensor name of the model into dst: it must have the shape shape, a float
// data type and contiguous values.
//
// Benchmark: BenchmarkConvert.
//
// Revisions:
//   - 2026-12-30 14:46: initial creation
func (c *Checkpoint) Read(name string, shape []int, dst []float32) error {
	t, ok := c.tensors[name]

	switch {
	case c.f == nil:
		return fmt.Errorf("%w: the checkpoint is closed", ErrOption)
	case !ok:
		return fmt.Errorf("%w: the checkpoint has no tensor %s", ErrFormat, name)
	case !slices.Equal(t.shape, shape) || len(dst) != Numel(shape):
		return fmt.Errorf(
			"%w: tensor %s has the shape %v, not %v",
			ErrFormat,
			name,
			t.shape,
			shape,
		)
	}

	c.used[name] = true

	if err := c.ReadValues(t, dst); err != nil {
		return fmt.Errorf("tensor %s: %w", name, err)
	}

	return nil
}

// ReadValues writes the values of t into dst (len(dst) is t.Numel()).
//
// Benchmark: BenchmarkConvert.
//
// Revisions:
//   - 2026-12-30 14:46: initial creation
//   - 2027-01-02 12:56: checks that cannot overflow
func (c *Checkpoint) ReadValues(t *Tensor, dst []float32) error {
	size, ok := t.storage.dtype.Size()

	switch {
	case !ok:
		return fmt.Errorf(
			"%w: the storage %s is not a float type",
			ErrFormat,
			t.storage.key,
		)
	case !Contiguous(t.shape, t.stride):
		return fmt.Errorf("%w: strides %v of the shape %v are not contiguous", ErrFormat,
			t.stride, t.shape)
	case t.offset > t.storage.numel-len(dst):
		return fmt.Errorf("%w: %d values at %d of a storage of %d", ErrFormat, len(dst),
			t.offset, t.storage.numel)
	}

	zf, found := c.files[c.prefix+DirData+t.storage.key]
	if !found || zf.UncompressedSize64 > math.MaxInt64 ||
		int(zf.UncompressedSize64)/size < t.storage.numel {
		return fmt.Errorf("%w: no data of %d values for the storage %s", ErrFormat,
			t.storage.numel, t.storage.key)
	}

	n := len(dst) * size
	if cap(c.buf) < n {
		c.buf = make([]byte, n)
	}

	raw := c.buf[:n]
	if err := ReadZipPart(c.f, zf, int64(t.offset*size), raw); err != nil {
		return err
	}

	return DecodeFloats(dst, raw, t.storage.dtype)
}

// ReadZipPart reads the bytes at off of the file zf of the zip file f into raw: a stored
// file directly from f, a compressed one through its decompressor.
//
// Revisions:
//   - 2026-12-30 14:46: initial creation
func ReadZipPart(f io.ReaderAt, zf *zip.File, off int64, raw []byte) error {
	if zf.Method == zip.Store {
		start, err := zf.DataOffset()
		if err == nil {
			_, err = f.ReadAt(raw, start+off)
		}

		if err != nil {
			return fmt.Errorf("%w: %s: %w", ErrFormat, zf.Name, err)
		}

		return nil
	}

	rc, err := zf.Open()
	if err != nil {
		return fmt.Errorf("%w: %s: %w", ErrFormat, zf.Name, err)
	}

	defer func() {
		_ = rc.Close()
	}()

	if _, err := io.CopyN(io.Discard, rc, off); err != nil {
		return fmt.Errorf("%w: %s: %w", ErrFormat, zf.Name, err)
	}

	if _, err := io.ReadFull(rc, raw); err != nil {
		return fmt.Errorf("%w: %s: %w", ErrFormat, zf.Name, err)
	}

	return nil
}

// Contiguous tells if the strides are those of a row-major tensor of the shape (a size of
// 1 can have any stride).
//
// No benchmark: at most 4 sizes.
//
// Revisions:
//   - 2026-12-30 14:46: initial creation
func Contiguous(shape, stride []int) bool {
	want := 1

	for i, size := range slices.Backward(shape) {
		if size != 1 && stride[i] != want {
			return false
		}

		want *= size
	}

	return true
}

// Converted gives the data types of the tensors of the model that are not float32, in
// order: Read converts their values to float32.
//
// No benchmark: one pass over the tensors of the model.
//
// Revisions:
//   - 2026-12-30 14:57: initial creation
func (c *Checkpoint) Converted() []DType {
	var out []DType

	for _, t := range c.tensors {
		if d := t.storage.dtype; d != DTypeF32 && !slices.Contains(out, d) {
			out = append(out, d)
		}
	}

	slices.Sort(out)

	return out
}

// Extra gives the tensors of the model that no Read took, without lm_head.weight and the
// masks.
//
// Revisions:
//   - 2026-12-30 14:46: initial creation
func (c *Checkpoint) Extra() []string {
	return SortedExtra(c.names, c.used)
}

// Config gives the model size of model_args: block_size, vocab_size, n_layer, n_head,
// n_embd and bias.
//
// Benchmark: BenchmarkConvert.
//
// Revisions:
//   - 2026-12-30 14:46: initial creation
//   - 2027-01-02 12:56: CheckParams
func (c *Checkpoint) Config() (gpt.Config, error) {
	var none gpt.Config

	v, _ := c.root.Get(KeyModelArgs)

	args, ok := v.(*Dict)
	if !ok {
		return none, fmt.Errorf("%w: the checkpoint has no dict %q", ErrFormat,
			KeyModelArgs)
	}

	var sizes []int

	for key := range strings.FieldsSeq(ModelArgKeys) {
		v, _ := args.Get(key)

		n, ok := v.(int64)
		if !ok {
			return none, fmt.Errorf(
				"%w: model_args[%q] is %s",
				ErrFormat,
				key,
				Show(v),
			)
		}

		sizes = append(sizes, int(n))
	}

	b, _ := args.Get(KeyBias)

	bias, ok := b.(bool)
	if !ok {
		return none, fmt.Errorf("%w: model_args[%q] is %s", ErrFormat, KeyBias, Show(b))
	}

	cfg := gpt.NewConfig(sizes[0], sizes[1]).WithLayers(sizes[2], sizes[3], sizes[4]).
		WithBias(bias)

	return cfg, CheckParams(cfg, c.size)
}

// CheckParams gives ErrFormat for a model that a checkpoint file of size bytes cannot have,
// before a caller makes the memory of the model. The estimate with float64 values cannot
// overflow, as the sizes of a damaged file could; it does not count all the tensors.
//
// Revisions:
//   - 2027-01-02 12:56: initial creation
func CheckParams(cfg gpt.Config, size int64) error {
	var (
		c      = float64(cfg.NEmbd())
		tables = float64(cfg.VocabSize()) + float64(cfg.BlockSize())
		bytes  = c * (tables + c*float64(cfg.NLayer())) * MinValue
	)

	if bytes > float64(size)*fileio.MaxInflate {
		return fmt.Errorf("%w: model_args %+v in a file of %d bytes", ErrFormat, cfg,
			size)
	}

	return nil
}

// Info gives the data set (config["dataset"], "" without it), iter_num (0 without it) and
// best_val_loss (a tensor or a number; 0 without it) of the checkpoint.
//
// Revisions:
//   - 2026-12-30 14:46: initial creation
func (c *Checkpoint) Info() (gpt.Info, error) {
	var (
		none    gpt.Info
		dataset = ""
		iter    = int64(0)
	)

	if v, ok := c.root.Get(KeyConfig); ok {
		cfg, isDict := v.(*Dict)
		if isDict {
			d, _ := cfg.Get(KeyDataset)
			dataset, _ = d.(string)
		}
	}

	if v, ok := c.root.Get(KeyIterNum); ok {
		n, isInt := v.(int64)
		if !isInt {
			return none, fmt.Errorf("%w: iter_num is %s", ErrFormat, Show(v))
		}

		iter = n
	}

	best, err := c.BestValLoss()
	if err != nil {
		return none, err
	}

	return gpt.NewInfo(dataset).WithProgress(int(iter), best), nil
}

// BestValLoss gives best_val_loss: the value of a tensor of one value, a float or an
// integer, as float32 (as struct.pack("f") of export.py); 0 without it.
//
// Revisions:
//   - 2026-12-30 14:46: initial creation
func (c *Checkpoint) BestValLoss() (float32, error) {
	v, ok := c.root.Get(KeyBestVal)
	if !ok {
		return 0, nil
	}

	switch x := v.(type) {
	case float64:
		return float32(x), nil
	case int64:
		return float32(x), nil
	case *Tensor:
		if x.Numel() == 1 {
			var one [1]float32
			if err := c.ReadValues(x, one[:]); err != nil {
				return 0, fmt.Errorf("best_val_loss: %w", err)
			}

			return one[0], nil
		}
	}

	return 0, fmt.Errorf("%w: best_val_loss is %s", ErrFormat, Show(v))
}
