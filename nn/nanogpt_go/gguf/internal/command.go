package internal

// The gguf command: write a model file as a GGUF file, or show the content of a GGUF file.

import (
	"context"
	"flag"
	"fmt"
	"io"
	"os"
	"reflect"
	"strings"

	"github.com/thebagchi/jexp/nn/nanogpt_go/gpt"
	"github.com/thebagchi/jexp/nn/nanogpt_go/tokenizer"
)

// GGUFExt is the file name extension of a GGUF file.
//
// Revisions:
//   - 2026-12-19 00:19: initial creation
const (
	GGUFExt = ".gguf"
)

// DefaultModel is the model file of the command if --model is not set.
//
// Revisions:
//   - 2026-12-19 00:19: initial creation
const (
	DefaultModel = "out/ckpt.bin"
)

// ShowValues is the number of values of an array that Show writes.
//
// Revisions:
//   - 2026-12-19 00:19: initial creation
const (
	ShowValues = 4
)

// Options are the options of the gguf command.
//
// Revisions:
//   - 2026-12-19 00:19: initial creation
//   - 2026-12-21 21:09: read and write GGUF files with several cores
//   - 2027-01-01 00:10: the writer of the log (log)
type Options struct {
	model, vocab, out, typ, name, show string
	threads                            int
	log                                io.Writer
}

// NewOptions gives the options to write the GGUF file of a model file: out is the model file
// with the extension .gguf, the matrices are float32, and the vocabulary is the one of the
// data set of the model; the log is on standard output.
//
// Revisions:
//   - 2026-12-19 00:19: initial creation
//   - 2026-12-21 21:09: read and write GGUF files with several cores
//   - 2027-01-01 00:10: the log on standard output
func NewOptions(model string) Options {
	return Options{
		model:   model,
		vocab:   "",
		out:     "",
		typ:     "f32",
		name:    "",
		show:    "",
		threads: 0,
		log:     os.Stdout,
	}
}

// WithOut gives o with the GGUF file to write.
//
// Revisions:
//   - 2026-12-19 00:19: initial creation
func (o Options) WithOut(path string) Options {
	o.out = path

	return o
}

// WithType gives o with the type of the matrices: "f32", "f16", "q8_0", "q4_0" or "q1_0".
//
// Revisions:
//   - 2026-12-19 00:19: initial creation
//   - 2026-12-19 10:31: quantized matrices, Q1_0, SWAR decoders, var blocks
func (o Options) WithType(name string) Options {
	o.typ = name

	return o
}

// WithVocab gives o with a vocabulary file.
//
// Revisions:
//   - 2026-12-19 00:19: initial creation
func (o Options) WithVocab(path string) Options {
	o.vocab = path

	return o
}

// WithThreads gives o with n goroutines that convert the values; less than 1 gives one for each
// CPU.
//
// Revisions:
//   - 2026-12-21 21:09: initial creation
func (o Options) WithThreads(n int) Options {
	o.threads = n

	return o
}

// WithLog gives o with the writer of the log and of the show option; nil for none.
//
// Revisions:
//   - 2027-01-01 00:10: initial creation
func (o Options) WithLog(w io.Writer) Options {
	if w == nil {
		w = io.Discard
	}

	o.log = w

	return o
}

// RunArgs reads the command line arguments and runs the command with the goroutines of ex,
// until ctx ends (Run).
//
// Revisions:
//   - 2026-12-19 00:19: initial creation
//   - 2026-12-21 21:09: read and write GGUF files with several cores
//   - 2026-12-28 12:00: the context (stop at the next step)
//   - 2027-01-01 00:10: the show option to the writer of the log
func RunArgs(ctx context.Context, args []string, ex gpt.Exec) error {
	opt, err := ParseOptions(args)
	if err != nil {
		return err
	}

	opt = opt.WithThreads(ex.Threads())

	if opt.show != "" {
		return Show(opt.log, opt.show)
	}

	return Run(ctx, opt)
}

// ParseOptions reads the options of the command line.
//
// Revisions:
//   - 2026-12-19 00:19: initial creation
//   - 2026-12-19 10:31: quantized matrices, Q1_0, SWAR decoders, var blocks
//   - 2026-12-28 05:00: the flags in one var block
func ParseOptions(args []string) (Options, error) {
	var (
		def = NewOptions(DefaultModel)
		fs  = flag.NewFlagSet("gguf", flag.ContinueOnError)
	)

	// The flags: the files, then the contents of the GGUF file.
	var (
		model = fs.String("model", DefaultModel, "model file of nanogpt_go")
		vocab = fs.String("vocab", "", "vocabulary file (default vocab/<dataset>.bin)")
		out   = fs.String("out", "", "GGUF file to write (default: model file with .gguf)")
		show  = fs.String("show", "", "show the keys and the tensors of a GGUF file")
		typ   = fs.String("type", def.typ, "matrices: f32, f16, q8_0, q4_0 or q1_0")
		name  = fs.String("name", "", "model name in the file (default: the data set)")
	)

	if err := fs.Parse(args); err != nil {
		return def, fmt.Errorf("gguf: %w", err)
	}

	if fs.NArg() > 0 {
		return def, fmt.Errorf("gguf: %w: unexpected argument %q", ErrValue, fs.Arg(0))
	}

	opt := NewOptions(*model).WithVocab(*vocab).WithOut(*out).WithType(*typ)
	opt.name, opt.show = *name, *show

	return opt, nil
}

// Run writes the GGUF file of a model file and a line to the writer of the log. When ctx ends
// during the load, it gives the cause of ctx and does not write the file.
//
// Revisions:
//   - 2026-12-19 00:19: initial creation
//   - 2026-12-21 21:09: read and write GGUF files with several cores
//   - 2026-12-21 21:29: read the model file in parts, on several cores
//   - 2026-12-28 10:00: Close the model
//   - 2026-12-28 12:00: the context (stop at the next step)
//   - 2027-01-01 00:10: the writer of the log (WithLog)
func Run(ctx context.Context, opt Options) error {
	typ, err := OptionType(&opt)
	if err != nil {
		return fmt.Errorf("gguf: %w", err)
	}

	m, info, err := gpt.LoadWith(gpt.NewLoadOptions(opt.model).
		WithExec(gpt.NewExec().WithThreads(opt.threads)).
		WithoutOptimizer())
	if err != nil {
		return fmt.Errorf("gguf: %w", err)
	}

	defer func() {
		_ = m.Close()
	}()

	vocab, err := tokenizer.LoadVocab(tokenizer.VocabPath(opt.vocab, info.Dataset()))
	if err != nil {
		return fmt.Errorf("gguf: %w", err)
	}

	if ctx.Err() != nil {
		return fmt.Errorf("gguf: %w", context.Cause(ctx))
	}

	out := opt.out
	if out == "" {
		out = strings.TrimSuffix(opt.model, ".bin") + GGUFExt
	}

	name := opt.name
	if name == "" {
		name = info.Dataset()
	}

	if err := Export(
		m,
		vocab,
		NewExportOptions(out).WithType(typ).WithName(name).WithThreads(opt.threads),
	); err != nil {
		return fmt.Errorf("gguf: %w", err)
	}

	st, err := os.Stat(out)
	if err != nil {
		return fmt.Errorf("gguf: %w", err)
	}

	if _, err := fmt.Fprintf(opt.log, "wrote %s: %d bytes, matrices %v\n", out, st.Size(),
		typ); err != nil {
		return fmt.Errorf("gguf: write the log: %w", err)
	}

	return nil
}

// OptionType checks the writer of the log of opt and gives the type of the matrices of opt.
//
// Revisions:
//   - 2027-01-01 00:10: initial creation
func OptionType(opt *Options) (Type, error) {
	if opt.log == nil {
		return 0, fmt.Errorf("%w: no log writer: use NewOptions", ErrValue)
	}

	return ParseType(opt.typ)
}

// Show writes the keys and the tensors of a GGUF file to w.
//
// No benchmark: it shows a file to a person (`gguf --show`).
//
// Revisions:
//   - 2026-12-19 00:19: initial creation
//   - 2026-12-19 21:41: a benchmark for each function, convention check
func Show(w io.Writer, path string) error {
	g, err := Open(path)
	if err != nil {
		return fmt.Errorf("gguf: %w", err)
	}

	defer func() {
		_ = g.Close()
	}()

	_, _ = fmt.Fprintf(w, "GGUF version %d, %d keys, %d tensors\n", g.Version(),
		len(g.Keys()), len(g.Tensors()))

	for _, key := range g.Keys() {
		v, _ := g.Value(key)
		_, _ = fmt.Fprintf(w, "%s = %s\n", key, FormatValue(v))
	}

	for _, t := range g.Tensors() {
		_, _ = fmt.Fprintf(w, "%-32s %-20s %v\n", t.Name(), fmt.Sprint(t.Dims()), t.Type())
	}

	return nil
}

// FormatValue gives the text of a value: an array as its length, its element type and its
// first values.
//
// No benchmark: it shows a value to a person (`gguf --show`).
//
// Revisions:
//   - 2026-12-19 00:19: initial creation
//   - 2026-12-19 21:41: a benchmark for each function, convention check
func FormatValue(v any) string {
	if s, ok := v.(string); ok {
		return fmt.Sprintf("%q", s)
	}

	rv := reflect.ValueOf(v)
	if rv.Kind() != reflect.Slice {
		return fmt.Sprint(v)
	}

	parts := make([]string, 0, ShowValues+1)

	for i := range min(rv.Len(), ShowValues) {
		parts = append(parts, FormatValue(rv.Index(i).Interface()))
	}

	if rv.Len() > ShowValues {
		parts = append(parts, "...")
	}

	return fmt.Sprintf("[%d x %v: %s]", rv.Len(), rv.Type().Elem(), strings.Join(parts, " "))
}
