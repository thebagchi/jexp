// Package internal is the code of package encode.
package internal

// The text file can be larger than the memory: the command reads it in parts, encodes the
// parts in parallel and writes the token ids in the order of the text. Goroutine w gets
// the parts w, w+n, w+2n, ..., so the results of each goroutine come in order, and the
// writer takes them from the goroutines one after the other.

import (
	"bufio"
	"bytes"
	"context"
	"errors"
	"flag"
	"fmt"
	"io"
	"os"
	"runtime"
	"time"
	"unicode/utf8"

	"github.com/thebagchi/jexp/nn/nanogpt_go/data"
	"github.com/thebagchi/jexp/nn/nanogpt_go/internal/fileio"
	"github.com/thebagchi/jexp/nn/nanogpt_go/internal/safe"
	"github.com/thebagchi/jexp/nn/nanogpt_go/simd/algo"
	"github.com/thebagchi/jexp/nn/nanogpt_go/tokenizer"
)

// DefChunk is the default size of a part of the text, and MinChunk the smallest size.
//
// Revisions:
//   - 2026-12-18 17:32: initial creation
const (
	DefChunk = 4 << 20
	MinChunk = 1 << 10
)

// MaxTokens is the largest vocabulary for a token file of uint16 values.
//
// Revisions:
//   - 2026-12-18 17:32: initial creation
const (
	MaxTokens = 1 << 16
)

// TokenBytes is the size of one token id in a token file.
//
// Revisions:
//   - 2026-12-18 17:32: initial creation
const (
	TokenBytes = 2
)

// ProgressBytes is the quantity of text between two progress lines.
//
// Revisions:
//   - 2026-12-18 17:32: initial creation
const (
	ProgressBytes = 1 << 30
)

// StdinName is the name of the standard input in --input.
//
// Revisions:
//   - 2026-12-18 17:32: initial creation
const (
	StdinName = "-"
)

// MegaByte is the unit of the speed.
//
// Revisions:
//   - 2026-12-18 17:32: initial creation
const (
	MegaByte = 1e6
)

// FileMode is the mode of the token file.
//
// Revisions:
//   - 2026-12-18 17:32: initial creation
const (
	FileMode = 0o644
)

// ErrOption is the error for a value that is not correct; ErrRange for a token id that is
// not a uint16.
//
// Revisions:
//   - 2026-12-18 17:32: initial creation
//   - 2026-12-30 18:32: ErrRange
var (
	ErrOption = errors.New("bad option")
	ErrRange  = errors.New("token id out of range")
)

// EmptyLine is the end of a document in the text files of tools/export.py text.
//
// Revisions:
//   - 2026-12-18 17:32: initial creation
const (
	EmptyLine = "\n\n"
)

// Options are the settings of an encoding: the vocabulary file, the input (a text file, or
// tokens: a token file of the vocabulary file source), the token file, the number of
// goroutines, the size of a part of the text, and the limit of text of tokens (0: none).
//
// Revisions:
//   - 2026-12-18 17:32: initial creation
//   - 2026-12-31 22:23: the documents of a token file (tokens, source, maxBytes)
type Options struct {
	vocab, input, output string
	tokens, source       string
	workers, chunk       int
	maxBytes             int64
}

// Piece is a part of the text and the result of its encoding.
//
// Revisions:
//   - 2026-12-18 17:32: initial creation
//   - 2026-12-31 22:23: docs
type Piece struct {
	text   string
	docs   []Span // the documents of a token file, in place of text
	raw    []byte // the token ids, uint16 little-endian
	size   int    // the bytes of the text
	tokens int
	err    error
}

// Stats is the quantity of text and tokens that the encoding wrote.
//
// Revisions:
//   - 2026-12-18 17:32: initial creation
type Stats struct {
	bytes, tokens int64
}

// Job is one encoding: the vocabulary, the text (or the documents of a token file and the
// start token bos of the vocabulary), the token file, the log and the options.
//
// Revisions:
//   - 2026-12-18 17:32: initial creation
//   - 2026-12-31 22:23: the documents of a token file (docs, bos)
type Job struct {
	vocab *tokenizer.Vocab
	in    io.Reader
	docs  *DocReader
	bos   int32
	out   io.Writer
	log   io.Writer
	opt   Options
}

// NewOptions gives the options to encode a text file into a token file with a vocabulary
// file: one goroutine for each CPU, parts of 4 MiB.
//
// Revisions:
//   - 2026-12-18 17:32: initial creation
//   - 2026-12-31 22:23: the fields of NewDocOptions
func NewOptions(vocab, input, output string) Options {
	return Options{
		vocab:    vocab,
		input:    input,
		output:   output,
		tokens:   "",
		source:   "",
		workers:  runtime.NumCPU(),
		chunk:    DefChunk,
		maxBytes: 0,
	}
}

// NewDocOptions gives the options to encode again the documents of a token file into a token
// file with a vocabulary file: the start token of the vocabulary before each document. The
// documents are between the start tokens of the source vocabulary (vocab/gpt2.bin;
// WithSource changes it), as <|endoftext|> in train.bin of openwebtext.
//
// Revisions:
//   - 2026-12-31 22:23: initial creation
func NewDocOptions(vocab, tokens, output string) Options {
	o := NewOptions(vocab, "", output)
	o.tokens, o.source = tokens, tokenizer.VocabPath("", "")

	return o
}

// WithSource gives o with the vocabulary file of the token file of NewDocOptions.
//
// Revisions:
//   - 2026-12-31 22:23: initial creation
func (o Options) WithSource(vocab string) Options {
	o.source = vocab

	return o
}

// WithMaxBytes gives o set to stop after the document that reaches n bytes of text, for the
// documents of NewDocOptions; 0 (the default) reads all documents.
//
// Revisions:
//   - 2026-12-31 22:23: initial creation
func (o Options) WithMaxBytes(n int64) Options {
	o.maxBytes = n

	return o
}

// WithWorkers gives o with n goroutines.
//
// Revisions:
//   - 2026-12-18 17:32: initial creation
func (o Options) WithWorkers(n int) Options {
	o.workers = n

	return o
}

// WithChunk gives o with parts of about n bytes of text.
//
// Revisions:
//   - 2026-12-18 17:32: initial creation
func (o Options) WithChunk(n int) Options {
	o.chunk = n

	return o
}

// RunArgs reads the command line arguments and encodes the text, until ctx ends.
//
// Revisions:
//   - 2026-12-18 17:32: initial creation
//   - 2026-12-28 12:00: the context (stop at the next step)
func RunArgs(ctx context.Context, args []string) error {
	opt, err := ParseOptions(args)
	if err != nil {
		return err
	}

	return Run(ctx, opt)
}

// ParseOptions reads the options of the command line: --input for a text file, or
// --input_tokens for the documents of a token file (NewDocOptions).
//
// Revisions:
//   - 2026-12-18 17:32: initial creation
//   - 2026-12-31 22:23: --input_tokens, --input_vocab and --max_bytes
func ParseOptions(args []string) (Options, error) {
	fs := flag.NewFlagSet("encode", flag.ContinueOnError)

	var (
		vocab    = fs.String("vocab", "", "vocabulary file (necessary)")
		input    = fs.String("input", "", "text file, - for standard input")
		tokens   = fs.String("input_tokens", "", "or a token file: encode its documents")
		source   = fs.String("input_vocab", tokenizer.VocabPath("", ""), "its vocabulary")
		maxBytes = fs.Int64("max_bytes", 0, "input_tokens: bytes of text (0: all)")
		output   = fs.String("out", "", "token file to write (necessary)")
		workers  = fs.Int("workers", runtime.NumCPU(), "goroutines")
		chunk    = fs.Int("chunk_bytes", DefChunk, "bytes of text in one part")
	)

	if err := fs.Parse(args); err != nil {
		return Options{}, fmt.Errorf("encode: %w", err)
	}

	if fs.NArg() > 0 {
		return Options{}, fmt.Errorf("%w: unexpected argument %q", ErrOption, fs.Arg(0))
	}

	opt := NewOptions(*vocab, *input, *output)
	if *tokens != "" {
		opt = NewDocOptions(*vocab, *tokens, *output).WithSource(*source)
		opt.input = *input // Validate rejects both inputs
	}

	return opt.WithWorkers(*workers).WithChunk(*chunk).WithMaxBytes(*maxBytes), nil
}

// Validate checks the options.
//
// Revisions:
//   - 2026-12-18 17:32: initial creation
//   - 2026-12-31 22:23: one input: a text file or a token file (ValidateInput)
func Validate(o *Options) error {
	if err := ValidateInput(o); err != nil {
		return err
	}

	switch {
	case o.workers < 1:
		return fmt.Errorf("%w: workers must be 1 or more", ErrOption)
	case o.chunk < MinChunk:
		return fmt.Errorf("%w: chunk_bytes must be %d or more", ErrOption, MinChunk)
	}

	return nil
}

// ValidateInput checks the files of the options: the vocabulary, the token file to write,
// and one input (a text file, or a token file and its vocabulary); max_bytes only with a
// token file.
//
// Revisions:
//   - 2026-12-31 22:30: initial creation (from Validate)
func ValidateInput(o *Options) error {
	switch {
	case o.vocab == "" || o.output == "" || (o.input == "") == (o.tokens == ""):
		return fmt.Errorf("%w: give --vocab, --out, and --input or --input_tokens",
			ErrOption)
	case o.tokens != "" && o.source == "":
		return fmt.Errorf("%w: give --input_vocab", ErrOption)
	case o.maxBytes < 0 || (o.maxBytes > 0 && o.tokens == ""):
		return fmt.Errorf("%w: max_bytes must be 0 or more, with --input_tokens",
			ErrOption)
	}

	return nil
}

// Run encodes the text file into the token file and writes a summary to standard output.
// When ctx ends it stops at the next part, does not write the token file, and gives the
// cause of ctx.
//
// Revisions:
//   - 2026-12-18 17:32: initial creation
//   - 2026-12-28 12:00: the context (stop at the next step)
//   - 2026-12-31 22:23: the documents of a token file (RunDocs)
func Run(ctx context.Context, opt Options) error {
	if err := Validate(&opt); err != nil {
		return err
	}

	vocab, err := tokenizer.LoadVocab(opt.vocab)
	if err != nil {
		return fmt.Errorf("encode: %w", err)
	}

	if vocab.Size() > MaxTokens {
		return fmt.Errorf("%w: %s has %d tokens; a token file holds at most %d", ErrOption,
			opt.vocab, vocab.Size(), MaxTokens)
	}

	if opt.tokens != "" {
		return RunDocs(ctx, opt, vocab)
	}

	in, err := OpenInput(opt.input)
	if err != nil {
		return fmt.Errorf("encode: %w", err)
	}

	defer func() {
		_ = in.Close()
	}()

	j := Job{vocab: vocab, in: in, docs: nil, bos: 0, out: nil, log: os.Stdout, opt: opt}

	return Write(ctx, j)
}

// RunDocs encodes the documents of the token file opt.tokens again with vocab, with its start
// token before each document. It gives ErrOption for a vocabulary without a start token.
//
// No benchmark: it opens the files; the work is in Encode (BenchmarkEncodeDocs).
//
// Revisions:
//   - 2026-12-31 22:23: initial creation
func RunDocs(ctx context.Context, opt Options, vocab *tokenizer.Vocab) error {
	bos, ok := vocab.DocumentStart()
	if !ok {
		return fmt.Errorf("%w: %s has no start token", ErrOption, opt.vocab)
	}

	source, err := tokenizer.LoadVocab(opt.source)
	if err != nil {
		return fmt.Errorf("encode: %w", err)
	}

	tokens, err := data.OpenTokens(opt.tokens)
	if err != nil {
		return fmt.Errorf("encode: %w", err)
	}

	defer func() {
		_ = tokens.Close()
	}()

	docs, err := NewDocReader(tokens, source, opt.maxBytes)
	if err != nil {
		return fmt.Errorf("encode: %s: %w", opt.source, err)
	}

	j := Job{vocab: vocab, in: nil, docs: docs, bos: bos, out: nil, log: os.Stdout, opt: opt}

	return Write(ctx, j)
}

// OpenInput opens the text file; "-" is the standard input.
//
// Revisions:
//   - 2026-12-18 17:32: initial creation
func OpenInput(path string) (io.ReadCloser, error) {
	if path == StdinName {
		return io.NopCloser(os.Stdin), nil
	}

	f, err := os.Open(path)
	if err != nil {
		return nil, fmt.Errorf("open the text: %w", err)
	}

	return f, nil
}

// Write creates the token file, encodes the text into it and writes the summary; when ctx
// ends, the error of Encode removes the file.
//
// Revisions:
//   - 2026-12-18 17:32: initial creation
//   - 2026-12-28 08:00: the file through a temporary file (fileio)
//   - 2026-12-28 12:00: the context (stop at the next step)
func Write(ctx context.Context, j Job) error {
	var (
		start = time.Now()
		s     Stats
	)

	err := fileio.WriteFile(j.opt.output, FileMode, func(f io.Writer) error {
		w := bufio.NewWriterSize(f, DefChunk)
		j.out = w

		var err error
		if s, err = Encode(ctx, j); err != nil {
			return err
		}

		return w.Flush()
	})
	if err != nil {
		return fmt.Errorf("encode: %w", err)
	}

	_, err = fmt.Fprintf(j.log, "wrote %s: %d tokens, %d bytes of text, %.3f bytes per "+
		"token, %.1f MB/s\n", j.opt.output, s.tokens, s.bytes,
		float64(s.bytes)/float64(max(1, s.tokens)), Speed(s.bytes, time.Since(start)))
	if err != nil {
		return fmt.Errorf("encode: write the log: %w", err)
	}

	return nil
}

// Encode reads the text in parts, encodes the parts in parallel and writes the token ids
// in order. A panic of a goroutine of Split or Work ends its channels; Encode then panics
// with the first panic (a *safe.PanicError). When parent ends, the goroutines stop at the
// next part and Encode gives the cause of parent.
//
// Revisions:
//   - 2026-12-18 17:32: initial creation
//   - 2026-12-19 10:31: quantized matrices, Q1_0, SWAR decoders, var blocks
//   - 2026-12-28 11:00: a panic of a goroutine goes to the caller
//   - 2026-12-28 12:00: the context (stop at the next step)
//   - 2026-12-31 22:23: the documents of a token file (SplitDocs)
func Encode(parent context.Context, j Job) (Stats, error) {
	ctx, cancel := context.WithCancel(parent)
	defer cancel()

	var (
		ins  = make([]chan Piece, j.opt.workers)
		outs = make([]chan Piece, j.opt.workers)
		slot safe.Slot
	)

	for w := range ins {
		ins[w], outs[w] = make(chan Piece, 1), make(chan Piece, 1)

		go j.Work(ctx, ins[w], outs[w], &slot)
	}

	if j.docs != nil {
		go j.SplitDocs(ctx, ins, &slot)
	} else {
		go j.Split(ctx, ins, &slot)
	}

	s, err := j.Collect(outs)

	slot.Raise()

	if err == nil && parent.Err() != nil {
		err = fmt.Errorf("after %d bytes of text: %w", s.bytes, context.Cause(parent))
	}

	return s, err
}

// Split reads the parts of the text and gives part i to goroutine i mod workers. A read
// error goes to the goroutine of the next part. slot gets a panic before the channels end.
//
// Benchmark: BenchmarkEncode.
//
// Revisions:
//   - 2026-12-18 17:32: initial creation
//   - 2026-12-19 21:41: a benchmark for each function, convention check
//   - 2026-12-28 11:00: a panic goes to slot
//   - 2026-12-31 22:24: Piece.docs
func (j Job) Split(ctx context.Context, ins []chan Piece, slot *safe.Slot) {
	defer func() {
		for _, in := range ins {
			close(in)
		}
	}()
	defer slot.Catch()

	var carry []byte

	for i := 0; ; i++ {
		text, rest, err := NextPart(j.in, carry, j.opt.chunk)

		p := Piece{text: text, docs: nil, raw: nil, size: len(text), tokens: 0, err: nil}
		if err != nil && !errors.Is(err, io.EOF) {
			p.err = fmt.Errorf("read the text: %w", err)
		}

		if p.size > 0 || p.err != nil {
			select {
			case ins[i%len(ins)] <- p:
			case <-ctx.Done():
				return
			}
		}

		if err != nil {
			return
		}

		carry = rest
	}
}

// Work encodes the parts of one goroutine, in their order. slot gets a panic before out
// ends.
//
// Benchmark: BenchmarkEncode.
//
// Revisions:
//   - 2026-12-18 17:32: initial creation
//   - 2026-12-19 21:41: a benchmark for each function, convention check
//   - 2026-12-28 11:00: a panic goes to slot
//   - 2026-12-30 18:32: the NarrowU16 kernel (EncodePart)
//   - 2026-12-31 22:23: the documents of a token file (EncodeDocs)
func (j Job) Work(ctx context.Context, in <-chan Piece, out chan<- Piece, slot *safe.Slot) {
	defer close(out)
	defer slot.Catch()

	k := algo.AllKernels()[0]

	for p := range in {
		switch {
		case p.err != nil:
		case p.docs != nil:
			p.raw, p.tokens, p.size, p.err = j.EncodeDocs(k, p.docs)
			p.docs = nil
		default:
			p.raw, p.tokens, p.err = EncodePart(k, j.vocab, p.text)
			p.text = ""
		}

		select {
		case out <- p:
		case <-ctx.Done():
			return
		}
	}
}

// Collect writes the token ids of the parts in the order of the text, and a progress line
// for each ProgressBytes of text.
//
// Benchmark: BenchmarkEncode.
//
// Revisions:
//   - 2026-12-18 17:32: initial creation
//   - 2026-12-19 21:41: a benchmark for each function, convention check
func (j Job) Collect(outs []chan Piece) (Stats, error) {
	var (
		s     Stats
		next  = int64(ProgressBytes)
		start = time.Now()
	)

	for i := 0; ; i++ {
		p, ok := <-outs[i%len(outs)]
		if !ok {
			return s, nil // no part i: the text is complete
		}

		if p.err != nil {
			return s, p.err
		}

		if _, err := j.out.Write(p.raw); err != nil {
			return s, fmt.Errorf("write the tokens: %w", err)
		}

		s.bytes, s.tokens = s.bytes+int64(p.size), s.tokens+int64(p.tokens)
		if s.bytes >= next {
			next += ProgressBytes

			j.Progress(s, time.Since(start))
		}
	}
}

// Progress writes a progress line: the text and the tokens up to now, and the speed.
//
// Revisions:
//   - 2026-12-18 17:32: initial creation
func (j Job) Progress(s Stats, d time.Duration) {
	mb := int64(float64(s.bytes) / MegaByte)
	_, _ = fmt.Fprintf(j.log, "%d MB of text, %d tokens, %.1f MB/s\n", mb, s.tokens,
		Speed(s.bytes, d))
}

// NextPart reads up to size bytes after the carry from the last part. It cuts the text after
// the last empty line (the end of a document); without one, after the last new line, or
// before the last character. It gives the part, the rest for the next part, and io.EOF at
// the end of the input with all the remaining text. The tokens of the parts can differ from
// one encode of the full text at a cut (GPT-2: ↵↵ is one token at the end of a part, two
// in the full text); the text stays the same. This is on purpose: a cut that keeps the
// tokens depends on the split rules of each vocabulary.
//
// Revisions:
//   - 2026-12-18 17:32: initial creation
//   - 2026-12-29 21:30: the tokens at a cut (on purpose)
func NextPart(r io.Reader, carry []byte, size int) (string, []byte, error) {
	buf := make([]byte, len(carry)+size)
	copy(buf, carry)

	n, err := io.ReadFull(r, buf[len(carry):])
	buf = buf[:len(carry)+n]

	if errors.Is(err, io.EOF) || errors.Is(err, io.ErrUnexpectedEOF) {
		return string(buf), nil, io.EOF
	}

	if err != nil {
		return "", nil, fmt.Errorf("read: %w", err)
	}

	cut := CutPoint(buf)

	return string(buf[:cut]), bytes.Clone(buf[cut:]), nil
}

// CutPoint gives the end of the part in b: after the last empty line, after the last new
// line, or before the last character.
//
// Benchmark: BenchmarkEncode.
//
// Revisions:
//   - 2026-12-18 17:32: initial creation
//   - 2026-12-19 21:41: a benchmark for each function, convention check
func CutPoint(b []byte) int {
	if i := bytes.LastIndex(b, []byte(EmptyLine)); i > 0 {
		return i + len(EmptyLine)
	}

	if i := bytes.LastIndexByte(b, '\n'); i > 0 {
		return i + 1
	}

	for i := len(b) - 1; i > 0; i-- {
		if utf8.RuneStart(b[i]) {
			return i
		}
	}

	return len(b)
}

// EncodePart gives the token ids of a text as uint16 values (the NarrowU16 kernel of k),
// and the number of tokens. Run checks that the vocabulary has at most MaxTokens tokens;
// an id out of 0..65535 is ErrRange.
//
// Benchmark: BenchmarkEncode.
//
// Revisions:
//   - 2026-12-18 17:32: initial creation
//   - 2026-12-19 21:41: a benchmark for each function, convention check
//   - 2026-12-30 18:32: the NarrowU16 kernel
//   - 2026-12-31 22:23: NarrowIDs
func EncodePart(k *algo.Kernels, vocab *tokenizer.Vocab, text string) ([]byte, int, error) {
	ids, err := vocab.Encode(text)
	if err != nil {
		return nil, 0, fmt.Errorf("encode: %w", err)
	}

	raw, err := NarrowIDs(k, ids)
	if err != nil {
		return nil, 0, err
	}

	return raw, len(ids), nil
}

// NarrowIDs gives the token ids as uint16 values (the NarrowU16 kernel of k); an id out of
// 0..65535 is ErrRange.
//
// Benchmark: BenchmarkEncode.
//
// Revisions:
//   - 2026-12-31 22:23: initial creation (from EncodePart)
func NarrowIDs(k *algo.Kernels, ids []int32) ([]byte, error) {
	raw := make([]byte, TokenBytes*len(ids))
	if !k.NarrowU16(raw, ids) {
		return nil, fmt.Errorf("%w: a token id is not a uint16", ErrRange)
	}

	return raw, nil
}

// Speed gives the speed in MB/s.
//
// Revisions:
//   - 2026-12-18 17:32: initial creation
func Speed(n int64, d time.Duration) float64 {
	return float64(n) / MegaByte / max(d, time.Millisecond).Seconds()
}
