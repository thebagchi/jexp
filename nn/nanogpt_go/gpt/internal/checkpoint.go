package internal

// The model file: a 256-byte header, the parameters and, if present, the AdamW state.
// All values are little-endian. tools/export.py writes the same format from PyTorch.

import (
	"bufio"
	"bytes"
	"encoding/binary"
	"errors"
	"fmt"
	"io"
	"math"
	"os"
	"sync"

	"github.com/thebagchi/jexp/nn/nanogpt_go/internal/fileio"
)

// FileMagic and FileVersion are the first two values of a model file.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
const (
	FileMagic   = 20261211
	FileVersion = 1
)

// DatasetLen is the size of the dataset name in the header.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
const (
	DatasetLen = 64
)

// HeaderLen is the size of the header; HeaderPad fills it up.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
//   - 2026-12-21 21:29: read the model file in parts, on several cores
const (
	HeaderLen = 256
	HeaderPad = 144
)

// IoChunk is the number of floats that one read or one write moves: 256 KiB, which fit in the
// L2 cache.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
//   - 2026-12-21 21:29: read the model file in parts, on several cores
const (
	IoChunk = 1 << 16
)

// ErrModelFile is the error for a file that is not a model file of this version.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
var (
	ErrModelFile = errors.New("not a nanogpt_go model file")
)

// ErrHeaderValue is the error for a value that does not fit in the header.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
var (
	ErrHeaderValue = errors.New("value does not fit in the model file header")
)

// Info is the content of a model file other than the parameters.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
type Info struct {
	// dataset is the name of the data folder, for example "shakespeare_char".
	dataset string
	// iterNum is the number of training iterations done.
	iterNum int
	// bestValLoss is the best validation loss so far.
	bestValLoss float32
	// hasOptimizer tells Save to write the AdamW state; Load sets it if the file has it.
	hasOptimizer bool
}

// LoadOptions are the settings of LoadWith: the file, the run-time settings of the model, and
// whether the AdamW state of the file is left out.
//
// Revisions:
//   - 2026-12-21 21:29: initial creation
type LoadOptions struct {
	path        string
	exec        Exec
	noOptimizer bool
}

// NewLoadOptions gives the settings to read a model file as Load: all of the file, with one
// goroutine for each CPU and the best kernel set.
//
// Revisions:
//   - 2026-12-21 21:29: initial creation
func NewLoadOptions(path string) LoadOptions {
	return LoadOptions{path: path, exec: NewExec(), noOptimizer: false}
}

// WithExec gives o with run-time settings: LoadWith reads the file with the goroutines of e, and
// applies e to the model.
//
// Revisions:
//   - 2026-12-21 21:29: initial creation
func (o LoadOptions) WithExec(e Exec) LoadOptions {
	o.exec = e

	return o
}

// WithoutOptimizer gives o without the AdamW state and its step count: it has twice the size of
// the parameters, and only a training that continues needs it.
//
// Revisions:
//   - 2026-12-21 21:29: initial creation
func (o LoadOptions) WithoutOptimizer() LoadOptions {
	o.noOptimizer = true

	return o
}

// FileHeader is the first 256 bytes of a model file.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
type FileHeader struct {
	magic, version, blockSize, vocabSize, nLayer, nHead, nEmbd, bias int32
	hasOptimizer, iterNum, step                                      int32
	bestValLoss                                                      float32
	dataset                                                          [DatasetLen]byte
}

// HeaderValues gives pointers to the values of the header in file order, then pad (the
// zero bytes at the end), for encoding/binary: it cannot set unexported struct fields.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func HeaderValues(h *FileHeader, pad *[HeaderPad]byte) []any {
	return []any{
		&h.magic,
		&h.version,
		&h.blockSize,
		&h.vocabSize,
		&h.nLayer,
		&h.nHead,
		&h.nEmbd,
		&h.bias,
		&h.hasOptimizer,
		&h.iterNum,
		&h.step,
		&h.bestValLoss,
		&h.dataset,
		pad,
	}
}

// ReadHeader reads the 256 bytes of the header.
//
// Benchmark: BenchmarkLoad.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
//   - 2026-12-19 21:41: a benchmark for each function, convention check
func ReadHeader(r io.Reader) (FileHeader, error) {
	var (
		h   FileHeader
		pad [HeaderPad]byte
	)

	for _, v := range HeaderValues(&h, &pad) {
		if err := binary.Read(r, binary.LittleEndian, v); err != nil {
			return h, fmt.Errorf("read the header: %w", err)
		}
	}

	return h, nil
}

// WriteHeader writes the 256 bytes of the header.
//
// Benchmark: BenchmarkSave.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
//   - 2026-12-19 21:41: a benchmark for each function, convention check
func WriteHeader(w io.Writer, h *FileHeader) error {
	var pad [HeaderPad]byte

	for _, v := range HeaderValues(h, &pad) {
		if err := binary.Write(w, binary.LittleEndian, v); err != nil {
			return fmt.Errorf("write the header: %w", err)
		}
	}

	return nil
}

// Load reads a model file.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
//   - 2026-12-21 21:29: read the model file in parts, on several cores
func Load(path string) (*GPT, Info, error) {
	return LoadWith(NewLoadOptions(path))
}

// LoadWith reads a model file with the settings opt.
//
// Revisions:
//   - 2026-12-21 21:29: initial creation
func LoadWith(opt LoadOptions) (*GPT, Info, error) {
	f, err := os.Open(opt.path)
	if err != nil {
		return nil, Info{}, fmt.Errorf("load the model: %w", err)
	}

	defer func() {
		_ = f.Close()
	}()

	m, info, err := ReadModel(f, opt)
	if err != nil {
		return nil, Info{}, fmt.Errorf("%s: %w", opt.path, err)
	}

	return m, info, nil
}

// ReadModel reads the model of an open model file. It checks the size of the file before it
// makes the model.
//
// Revisions:
//   - 2026-12-21 21:29: initial creation
//   - 2026-12-28 10:00: Close the model on an error
func ReadModel(f *os.File, opt LoadOptions) (*GPT, Info, error) {
	var info Info

	st, err := f.Stat()
	if err != nil {
		return nil, info, fmt.Errorf("read the model: %w", err)
	}

	h, err := ReadHeader(f)
	if err != nil {
		return nil, info, err
	}

	if h.magic != FileMagic || h.version != FileVersion {
		return nil, info, fmt.Errorf("%w (magic %d, version %d)", ErrModelFile, h.magic,
			h.version)
	}

	if err := h.Check(st.Size()); err != nil {
		return nil, info, err
	}

	m, err := New(h.Config())
	if err != nil {
		return nil, info, err
	}

	if err := m.Apply(opt.exec); err != nil {
		return nil, info, errors.Join(err, m.Close())
	}

	info = h.Info()

	if opt.noOptimizer {
		info.hasOptimizer = false // the step count stays 0
	} else {
		m.step = int(h.step)
	}

	if err := ReadState(m, f, info); err != nil {
		return nil, info, errors.Join(err, m.Close())
	}

	return m, info, nil
}

// Save writes the model to path: first to a temporary file in the same folder, then it
// renames the file, so that a crash never leaves a half-written model file.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
//   - 2026-12-19 10:31: quantized matrices, Q1_0, SWAR decoders, var blocks
//   - 2026-12-28 08:00: the file through a temporary file (fileio)
//   - 2026-12-28 10:00: ErrState for a closed model (CheckModel)
func (m *GPT) Save(path string, info Info) error {
	if err := CheckModel(m); err != nil {
		return err
	}

	if m.Quantized() {
		return fmt.Errorf("%w: a model file has float32 tensors only", ErrQuantized)
	}

	h, err := Header(m, info)
	if err != nil {
		return err
	}

	err = fileio.WriteFile(path, fileio.FileMode, func(w io.Writer) error {
		return WriteState(m, w, h)
	})
	if err != nil {
		return fmt.Errorf("save the model: %w", err)
	}

	return nil
}

// Header makes the file header of the model.
//
// Benchmark: BenchmarkSave.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
//   - 2026-12-19 10:31: quantized matrices, Q1_0, SWAR decoders, var blocks
//   - 2026-12-19 21:41: a benchmark for each function, convention check
func Header(m *GPT, info Info) (FileHeader, error) {
	var h FileHeader

	var (
		values = []int{
			m.cfg.blockSize,
			m.cfg.vocabSize,
			m.cfg.nLayer,
			m.cfg.nHead,
			m.cfg.nEmbd,
			info.iterNum,
			m.step,
		}
		targets = []*int32{
			&h.blockSize,
			&h.vocabSize,
			&h.nLayer,
			&h.nHead,
			&h.nEmbd,
			&h.iterNum,
			&h.step,
		}
	)

	for i, v := range values {
		if v < 0 || v > math.MaxInt32 {
			return h, fmt.Errorf("%w: %d", ErrHeaderValue, v)
		}

		*targets[i] = int32(v)
	}

	if len(info.dataset) > DatasetLen {
		return h, fmt.Errorf("%w: dataset name %q", ErrHeaderValue, info.dataset)
	}

	h.magic, h.version = FileMagic, FileVersion

	if m.cfg.bias {
		h.bias = 1
	}

	if info.hasOptimizer && m.m != nil {
		h.hasOptimizer = 1
	}

	h.bestValLoss = info.bestValLoss
	copy(h.dataset[:], info.dataset)

	return h, nil
}

// WriteState writes the header, the parameters and, if the header says so, the AdamW state.
//
// Benchmark: BenchmarkSave.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
//   - 2026-12-19 21:41: a benchmark for each function, convention check
//   - 2026-12-30 21:32: the floats with the kernel EncodeFloat32
func WriteState(m *GPT, f io.Writer, h FileHeader) error {
	w := bufio.NewWriter(f)

	if err := WriteHeader(w, &h); err != nil {
		return err
	}

	parts := [][]float32{m.mem}
	if h.hasOptimizer != 0 {
		parts = append(parts, m.m, m.v)
	}

	for _, p := range parts {
		if err := m.workers.WriteFloats(w, p); err != nil {
			return err
		}
	}

	if err := w.Flush(); err != nil {
		return fmt.Errorf("write the model: %w", err)
	}

	return nil
}

// ReadState reads the parameters and, if info has it set, the AdamW state.
//
// Benchmark: BenchmarkLoad.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
//   - 2026-12-19 21:41: a benchmark for each function, convention check
//   - 2026-12-21 21:29: read the model file in parts, on several cores
func ReadState(m *GPT, r io.ReaderAt, info Info) error {
	parts := [][]float32{m.mem}

	if info.hasOptimizer {
		m.m = make([]float32, len(m.mem))
		m.v = make([]float32, len(m.mem))
		parts = append(parts, m.m, m.v)
	}

	at := int64(HeaderLen)

	for _, p := range parts {
		if err := m.workers.ReadFloats(r, at, p); err != nil {
			return err
		}

		at += int64(len(p) * BytesPerFloat)
	}

	return nil
}

// Check makes sure that the model size in the header is a possible one, and that it gives the
// size of the file. The estimate with float64 values cannot overflow, as the sizes of a damaged
// header could.
//
// Revisions:
//   - 2026-12-21 21:29: initial creation
func (h *FileHeader) Check(size int64) error {
	var (
		cfg    = h.Config()
		c      = float64(cfg.nEmbd)
		rows   = float64(cfg.vocabSize) + float64(cfg.blockSize) + c*float64(cfg.nLayer)
		about  = c * rows
		copies = 1
	)

	low := min(cfg.vocabSize, cfg.blockSize, cfg.nLayer, cfg.nHead, cfg.nEmbd)
	if low < 1 || cfg.nEmbd%cfg.nHead != 0 || about > float64(size) {
		return fmt.Errorf("%w: model size %+v", ErrModelFile, cfg)
	}

	if h.hasOptimizer != 0 {
		copies = ParamCopies - 1 // no gradients
	}

	want := int64(HeaderLen + copies*ParamCount(cfg)*BytesPerFloat)
	if size != want {
		return fmt.Errorf("%w: %d bytes, not %d", ErrModelFile, size, want)
	}

	return nil
}

// Config gives the model size in the header.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func (h *FileHeader) Config() Config {
	return Config{
		blockSize: int(h.blockSize),
		vocabSize: int(h.vocabSize),
		nLayer:    int(h.nLayer),
		nHead:     int(h.nHead),
		nEmbd:     int(h.nEmbd),
		bias:      h.bias != 0,
	}
}

// Info gives the values of the header other than the model size.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func (h *FileHeader) Info() Info {
	return Info{
		dataset:      string(bytes.TrimRight(h.dataset[:], "\x00")),
		iterNum:      int(h.iterNum),
		bestValLoss:  h.bestValLoss,
		hasOptimizer: h.hasOptimizer != 0,
	}
}

// WriteFloats writes x in parts of IoChunk floats, with one buffer for all parts. The
// kernel EncodeFloat32 of p gives the bytes of a part.
//
// Benchmark: BenchmarkSave.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
//   - 2026-12-19 21:41: a benchmark for each function, convention check
//   - 2026-12-21 21:29: read the model file in parts, on several cores
//   - 2026-12-30 21:32: a method of Pool, with the kernel EncodeFloat32
func (p Pool) WriteFloats(w io.Writer, x []float32) error {
	buf := make([]byte, min(len(x), IoChunk)*BytesPerFloat)

	for start := 0; start < len(x); start += IoChunk {
		part := x[start:min(start+IoChunk, len(x))]

		p.kern.EncodeFloat32(buf, part)

		if _, err := w.Write(buf[:len(part)*BytesPerFloat]); err != nil {
			return fmt.Errorf("write the floats: %w", err)
		}
	}

	return nil
}

// ReadFloats fills x with the floats from position at of r. The goroutines read parts of IoChunk
// floats, each into its own buffer.
//
// Benchmark: BenchmarkLoad.
//
// Revisions:
//   - 2026-12-21 21:29: initial creation
//   - 2026-12-30 21:32: ReadPart of p (the kernel DecodeFloat32)
func (p Pool) ReadFloats(r io.ReaderAt, at int64, x []float32) error {
	var (
		once   sync.Once
		failed error
	)

	p.ParallelFor((len(x)+IoChunk-1)/IoChunk, func(s, e int) {
		buf := make([]byte, min(len(x), IoChunk)*BytesPerFloat)

		for i := s; i < e; i++ {
			part := x[i*IoChunk : min((i+1)*IoChunk, len(x))]

			err := p.ReadPart(r, at+int64(i*IoChunk*BytesPerFloat), part, buf)
			if err != nil {
				once.Do(func() {
					failed = err
				})

				return
			}
		}
	})

	return failed
}

// ReadPart fills x with the floats from position at of r. buf has space for their bytes.
// The kernel DecodeFloat32 of p gives the floats.
//
// Benchmark: BenchmarkLoad.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
//   - 2026-12-19 21:41: a benchmark for each function, convention check
//   - 2026-12-21 21:29: read the model file in parts, on several cores
//   - 2026-12-30 21:32: a method of Pool, with the kernel DecodeFloat32
func (p Pool) ReadPart(r io.ReaderAt, at int64, x []float32, buf []byte) error {
	raw := buf[:len(x)*BytesPerFloat]
	if _, err := r.ReadAt(raw, at); err != nil {
		return fmt.Errorf("read the floats: %w", err)
	}

	p.kern.DecodeFloat32(x, raw)

	return nil
}
