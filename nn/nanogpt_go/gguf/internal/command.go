package internal

// The gguf command: write a model file as a GGUF file, or show the content of a GGUF file.

import (
	"context"
	"errors"
	"flag"
	"fmt"
	"io"
	"os"
	"reflect"
	"strings"

	"github.com/thebagchi/jexp/nn/nanogpt_go/gpt"
	"github.com/thebagchi/jexp/nn/nanogpt_go/internal/progress"
	"github.com/thebagchi/jexp/nn/nanogpt_go/tokenizer"
)

// GGUFExt is the file name extension of a GGUF file.
//
// Revisions:
//   - 2026-12-19 00:19: initial creation
const (
	GGUFExt = ".gguf"
)

// The progress values of Run: GGUFSteps steps, StepLoaded after the load of the model and the
// vocabulary, StepWritten after the write of the GGUF file.
//
// Revisions:
//   - 2027-01-01 07:21: initial creation
const (
	GGUFSteps   = 2
	StepLoaded  = 1
	StepWritten = 2
)

// DefaultModel is the model file of the command if --model is not set.
//
// Revisions:
//   - 2026-12-19 00:19: initial creation
const (
	DefaultModel = "out/ckpt.bin"
)

// ErrOption is the error of the command for a wrong option: an argument that is not a flag,
// options without NewOptions, or a vocabulary that is not the one of the model.
//
// Revisions:
//   - 2027-01-01 08:01: initial creation
var (
	ErrOption = errors.New("bad option")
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
//   - 2027-01-01 07:21: the progress values (prog)
type Options struct {
	model, vocab, out, typ, name, show string
	threads                            int
	log                                io.Writer
	prog                               progress.Func
}

// NewOptions gives the options to write the GGUF file of a model file: out is the model file
// with the extension .gguf, the matrices are float32, and the vocabulary is the one of the
// data set of the model; the log is on standard output.
//
// Revisions:
//   - 2026-12-19 00:19: initial creation
//   - 2026-12-21 21:09: read and write GGUF files with several cores
//   - 2027-01-01 00:10: the log on standard output
//   - 2027-01-01 07:21: no progress values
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
		prog:    nil,
	}
}

// WithProgress gives o with the function of the progress values: StepGGUF, 1 of 2 steps after
// the load of the model and the vocabulary, 2 of 2 after the write of the file; nil for none.
//
// Revisions:
//   - 2027-01-01 07:21: initial creation
func (o Options) WithProgress(f progress.Func) Options {
	o.prog = f

	return o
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
//   - 2027-01-01 08:01: ErrOption for an argument that is not a flag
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
		return def, fmt.Errorf("gguf: %w: unexpected argument %q", ErrOption, fs.Arg(0))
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
//   - 2027-01-01 07:21: the progress values (WithProgress); the names of OutName
//   - 2027-01-01 08:01: the vocabulary of ModelVocab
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

	vocab, err := ModelVocab(&opt, m, info)
	if err != nil {
		return fmt.Errorf("gguf: %w", err)
	}

	if ctx.Err() != nil {
		return fmt.Errorf("gguf: %w", context.Cause(ctx))
	}

	var (
		rep    = progress.NewReporter(opt.prog)
		loaded = progress.New(progress.StepGGUF, progress.UnitSteps, StepLoaded, GGUFSteps)
	)

	if err := rep.Send(loaded); err != nil {
		return fmt.Errorf("gguf: %w", err)
	}

	out, name := OutName(&opt, info)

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

	written := progress.New(progress.StepGGUF, progress.UnitSteps, StepWritten, GGUFSteps)
	if err := rep.Send(written); err != nil {
		return fmt.Errorf("gguf: %w", err)
	}

	return nil
}

// ModelVocab loads the vocabulary of the model m: the option vocab, or the vocabulary of the
// data set of info (tokenizer.VocabPath). A vocabulary with more tokens than m gives ErrOption
// with a hint to --vocab.
//
// Revisions:
//   - 2027-01-01 08:01: initial creation (from Run)
func ModelVocab(opt *Options, m *gpt.GPT, info gpt.Info) (*tokenizer.Vocab, error) {
	path := tokenizer.VocabPath(opt.vocab, info.Dataset())

	vocab, err := tokenizer.LoadVocab(path)
	if err != nil {
		return nil, err //nolint:wrapcheck // it names the file: "load the vocabulary: ..."
	}

	if n := m.Config().VocabSize(); vocab.Size() > n {
		return nil, fmt.Errorf("%w: %s has %d tokens, the model %d: give the vocabulary "+
			"file of the training with --vocab", ErrOption, path, vocab.Size(), n)
	}

	return vocab, nil
}

// OutName gives the GGUF file and the model name of opt: by default the model file with the
// extension .gguf, and the data set of info.
//
// Revisions:
//   - 2027-01-01 07:21: initial creation (from Run)
func OutName(opt *Options, info gpt.Info) (string, string) {
	out, name := opt.out, opt.name

	if out == "" {
		out = strings.TrimSuffix(opt.model, ".bin") + GGUFExt
	}

	if name == "" {
		name = info.Dataset()
	}

	return out, name
}

// OptionType checks the writer of the log of opt and gives the type of the matrices of opt.
//
// Revisions:
//   - 2027-01-01 00:10: initial creation
//   - 2027-01-01 08:01: ErrOption
func OptionType(opt *Options) (Type, error) {
	if opt.log == nil {
		return 0, fmt.Errorf("%w: no log writer: use NewOptions", ErrOption)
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
