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
	"path/filepath"
)

// FileMagic and FileVersion are the first two values of a model file.
const (
	FileMagic   = 20261211
	FileVersion = 1
)

// DatasetLen is the size of the dataset name in the header.
const (
	DatasetLen = 64
)

// HeaderPad fills the header up to 256 bytes.
const (
	HeaderPad = 144
)

// IoChunk is the number of floats that one read or one write moves.
const (
	IoChunk = 1 << 20
)

// ErrModelFile is the error for a file that is not a model file of this version.
var (
	ErrModelFile = errors.New("not a nanogpt_go model file")
)

// ErrHeaderValue is the error for a value that does not fit in the header.
var (
	ErrHeaderValue = errors.New("value does not fit in the model file header")
)

// Info is the content of a model file other than the parameters.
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

// FileHeader is the first 256 bytes of a model file.
type FileHeader struct {
	magic, version, blockSize, vocabSize, nLayer, nHead, nEmbd, bias int32
	hasOptimizer, iterNum, step                                      int32
	bestValLoss                                                      float32
	dataset                                                          [DatasetLen]byte
}

// HeaderValues gives pointers to the values of the header in file order, then pad (the
// zero bytes at the end), for encoding/binary: it cannot set unexported struct fields.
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
func Load(path string) (*GPT, Info, error) {
	var info Info

	raw, err := os.Open(path)
	if err != nil {
		return nil, info, fmt.Errorf("load the model: %w", err)
	}

	defer func() {
		_ = raw.Close()
	}()

	r := bufio.NewReader(raw)

	h, err := ReadHeader(r)
	if err != nil {
		return nil, info, fmt.Errorf("%s: %w", path, err)
	}

	if h.magic != FileMagic || h.version != FileVersion {
		return nil, info, fmt.Errorf("%s: %w (magic %d, version %d)", path, ErrModelFile,
			h.magic, h.version)
	}

	m := New(h.Config())
	m.step = int(h.step)
	info = h.Info()

	if err := ReadState(m, r, info); err != nil {
		return nil, info, fmt.Errorf("%s: %w", path, err)
	}

	return m, info, nil
}

// Save writes the model to path: first to a temporary file in the same folder, then it
// renames the file, so that a crash never leaves a half-written model file.
func (m *GPT) Save(path string, info Info) error {
	if m.Quantized() {
		return fmt.Errorf("%w: a model file has float32 tensors only", ErrQuantized)
	}

	h, err := Header(m, info)
	if err != nil {
		return err
	}

	tmp, err := os.CreateTemp(filepath.Dir(path), filepath.Base(path)+".tmp*")
	if err != nil {
		return fmt.Errorf("save the model: %w", err)
	}

	defer func() {
		_ = os.Remove(tmp.Name())
	}()

	if err := WriteState(m, tmp, h); err != nil {
		_ = tmp.Close()

		return fmt.Errorf("save the model: %w", err)
	}

	if err := tmp.Close(); err != nil {
		return fmt.Errorf("save the model: %w", err)
	}

	if err := os.Rename(tmp.Name(), path); err != nil {
		return fmt.Errorf("save the model: %w", err)
	}

	return nil
}

// Header makes the file header of the model.
//
// Benchmark: BenchmarkSave.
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
		if err := WriteFloats(w, p); err != nil {
			return err
		}
	}

	if err := w.Flush(); err != nil {
		return fmt.Errorf("write the model: %w", err)
	}

	return nil
}

// ReadState reads the parameters and, if info has it set, the AdamW state;
// then it makes sure that the file has no more bytes.
//
// Benchmark: BenchmarkLoad.
func ReadState(m *GPT, r *bufio.Reader, info Info) error {
	parts := []*[]float32{&m.mem}
	if info.hasOptimizer {
		m.m = make([]float32, len(m.mem))
		m.v = make([]float32, len(m.mem))
		parts = append(parts, &m.m, &m.v)
	}

	for _, p := range parts {
		if err := ReadFloats(r, *p); err != nil {
			return err
		}
	}

	if _, err := r.ReadByte(); !errors.Is(err, io.EOF) {
		return fmt.Errorf("%w: extra bytes at the end", ErrModelFile)
	}

	return nil
}

// Config gives the model size in the header.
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
func (h *FileHeader) Info() Info {
	return Info{
		dataset:      string(bytes.TrimRight(h.dataset[:], "\x00")),
		iterNum:      int(h.iterNum),
		bestValLoss:  h.bestValLoss,
		hasOptimizer: h.hasOptimizer != 0,
	}
}

// WriteFloats writes x in parts of IoChunk floats, so that no large byte buffer is needed.
//
// Benchmark: BenchmarkSave.
func WriteFloats(w io.Writer, x []float32) error {
	for start := 0; start < len(x); start += IoChunk {
		part := x[start:min(start+IoChunk, len(x))]
		if err := binary.Write(w, binary.LittleEndian, part); err != nil {
			return fmt.Errorf("write the floats: %w", err)
		}
	}

	return nil
}

// ReadFloats fills x in parts of IoChunk floats.
//
// Benchmark: BenchmarkLoad.
func ReadFloats(r io.Reader, x []float32) error {
	for start := 0; start < len(x); start += IoChunk {
		part := x[start:min(start+IoChunk, len(x))]
		if err := binary.Read(r, binary.LittleEndian, part); err != nil {
			return fmt.Errorf("read the floats: %w", err)
		}
	}

	return nil
}
