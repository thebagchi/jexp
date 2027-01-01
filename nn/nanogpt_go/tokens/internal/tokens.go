// Package internal is the code of package tokens.
//
// No benchmark: the tokens command measures the tokenizers itself; package tokenizer has the
// benchmarks of the work.
package internal

import (
	"context"
	"encoding/binary"
	"errors"
	"flag"
	"fmt"
	"io"
	"math"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"time"
	"unicode/utf8"

	"github.com/thebagchi/jexp/nn/nanogpt_go/gpt"
	"github.com/thebagchi/jexp/nn/nanogpt_go/internal/fileio"
	"github.com/thebagchi/jexp/nn/nanogpt_go/internal/progress"
	"github.com/thebagchi/jexp/nn/nanogpt_go/tokenizer"
)

// Default values of the options.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
const (
	DefVocabSize = 1000
	DefMaxBytes  = 10_000_000
	DefDataRoot  = "../nanogpt/data"
)

// VocabDir is the folder of the vocabulary files, as in the commands train and sample.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
const (
	VocabDir = "vocab"
)

// ValPart is the part of the text that the training does not see: one of ValPart bytes, at
// the end of the text, as prepare.py of nanoGPT.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
const (
	ValPart = 10
)

// The modes of new files and folders.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
const (
	FileMode = 0o644
	DirMode  = 0o755
)

// Title is the first line of the table, and Line the format of the other lines.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
const (
	Title = "tokenizer    vocab    tokens bytes/token   train s encode MB/s"
	Line  = "%-10s %7d %9d %11.3f %9.2f %11.1f\n"
)

// MinTime is the time that the measurement of an encoder takes at least.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
const (
	MinTime = 200 * time.Millisecond
)

// ByteSize is the size of the vocabulary of the byte tokenizer.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
const (
	ByteSize = 256
)

// MegaByte is the number of bytes of 1 MB.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
const (
	MegaByte = 1e6
)

// The errors of the command.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
var (
	ErrOption = errors.New("bad option")
	ErrText   = errors.New("the decoded text is different")
)

// Options are the settings of the comparison. save "" writes no files.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
//   - 2026-12-18 00:17: Add SuperBPE and the GPT-4 and Qwen split rules
//   - 2026-12-21 22:50: train the unigram tokenizer on several cores
//   - 2026-12-31 17:38: the special tokens of a family (WithSpecials)
//   - 2026-12-31 23:46: only some tokenizers (WithKinds)
//   - 2027-01-01 00:10: the writer of the table (WithLog)
//   - 2027-01-01 07:21: the progress values (WithProgress)
type Options struct {
	input, save, dataRoot string
	vocabSize, maxBytes   int
	transition, threads   int
	specials              tokenizer.Family
	kinds                 []string
	log                   io.Writer
	prog                  progress.Func
}

// NewOptions gives the options to compare the tokenizers on a text file, with vocabSize
// tokens in each vocabulary, and the table on standard output.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
//   - 2026-12-18 00:17: Add SuperBPE and the GPT-4 and Qwen split rules
//   - 2026-12-21 22:50: train the unigram tokenizer on several cores
//   - 2026-12-31 17:38: the special tokens of a family (WithSpecials)
//   - 2026-12-31 23:46: all tokenizers (WithKinds)
//   - 2027-01-01 00:10: the table on standard output (WithLog)
//   - 2027-01-01 07:21: no progress values
func NewOptions(input string, vocabSize int) Options {
	return Options{
		input:      input,
		save:       "",
		dataRoot:   DefDataRoot,
		vocabSize:  vocabSize,
		maxBytes:   DefMaxBytes,
		transition: 0,
		threads:    0,
		specials:   "",
		kinds:      nil,
		log:        os.Stdout,
		prog:       nil,
	}
}

// WithProgress gives o with the function of the progress values: StepTokens, the tokenizers
// that are done, after each tokenizer; nil for none.
//
// Revisions:
//   - 2027-01-01 07:21: initial creation
func (o Options) WithProgress(f progress.Func) Options {
	o.prog = f

	return o
}

// WithLog gives o with the writer of the table and the log; nil for none.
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

// WithTransition gives o with the number of tokens of SuperBPE that are in one word; 0 stands
// for the default, 90% of the vocabulary.
//
// Revisions:
//   - 2026-12-18 00:17: initial creation
func (o Options) WithTransition(tokens int) Options {
	o.transition = tokens

	return o
}

// WithThreads gives o with n goroutines for the training; less than 1 gives one for each CPU,
// as the default.
//
// Revisions:
//   - 2026-12-21 22:50: initial creation
func (o Options) WithThreads(n int) Options {
	o.threads = n

	return o
}

// WithSpecials gives o with the special tokens of family f as the last ids of each
// vocabulary; "" (the default) gives none. Each vocabulary keeps its size: the trainer learns
// the other tokens.
//
// Revisions:
//   - 2026-12-31 17:38: initial creation
func (o Options) WithSpecials(f tokenizer.Family) Options {
	o.specials = f

	return o
}

// WithKinds gives o set to train only the tokenizers with these names of Methods (for example
// "bytebpe"), in the order of Methods; no name (the default) trains all of them. Validate
// gives ErrOption for a name that is not in Methods.
//
// Revisions:
//   - 2026-12-31 23:46: initial creation
func (o Options) WithKinds(names ...string) Options {
	o.kinds = slices.Clone(names)

	return o
}

// Selected gives the methods of opt: all of Methods, or the ones of WithKinds.
//
// No benchmark: a loop over the 8 methods, not over data.
//
// Revisions:
//   - 2026-12-31 23:46: initial creation
func Selected(opt Options) []Method {
	all := Methods()
	if len(opt.kinds) == 0 {
		return all
	}

	return slices.DeleteFunc(all, func(m Method) bool {
		return !slices.Contains(opt.kinds, m.name)
	})
}

// CheckKinds gives ErrOption for a name of WithKinds that is not a method of Methods.
//
// No benchmark: a loop over the names and the 8 methods, not over data.
//
// Revisions:
//   - 2026-12-31 23:46: initial creation
func CheckKinds(names []string) error {
	known := make([]string, 0, len(Methods()))
	for _, m := range Methods() {
		known = append(known, m.name)
	}

	for _, name := range names {
		if !slices.Contains(known, name) {
			return fmt.Errorf("%w: unknown tokenizer %q (%s)", ErrOption, name,
				strings.Join(known, ", "))
		}
	}

	return nil
}

// WithMaxBytes gives o set to use only the first n bytes of the text. The default is
// 10,000,000.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func (o Options) WithMaxBytes(n int) Options {
	o.maxBytes = n

	return o
}

// WithSave gives o set to write the vocabulary vocab/<name>_<tokenizer>.bin and the data set
// <dataRoot>/<name>_<tokenizer> of each tokenizer.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func (o Options) WithSave(name, dataRoot string) Options {
	o.save, o.dataRoot = name, dataRoot

	return o
}

// Comparison is one comparison: the options, the output, and the two parts of the text.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
type Comparison struct {
	opt         Options
	w           io.Writer
	train, test string
}

// Method is a tokenizer of the comparison. size 0 stands for the option vocab_size.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
type Method struct {
	name string
	kind tokenizer.Kind
	size int
}

// Methods gives the tokenizers of the comparison.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
//   - 2026-12-18 00:17: Add SuperBPE and the GPT-4 and Qwen split rules
func Methods() []Method {
	return []Method{
		{name: "char", kind: tokenizer.KindChars, size: 0},
		{name: "byte", kind: tokenizer.KindBytes, size: ByteSize},
		{name: "bytebpe", kind: tokenizer.KindBytes, size: 0},
		{name: "spbpe", kind: tokenizer.KindSentenceBPE, size: 0},
		{name: "unigram", kind: tokenizer.KindUnigram, size: 0},
		{name: "wordpiece", kind: tokenizer.KindWordPiece, size: 0},
		{name: "superbpe", kind: tokenizer.KindSuperBPE, size: 0},
		{name: "gpt4bpe", kind: tokenizer.KindGPT4, size: 0},
	}
}

// RunArgs reads the command line arguments and compares the tokenizers, until ctx ends. The
// training uses the number of goroutines of ex.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
//   - 2026-12-21 22:50: train the unigram tokenizer on several cores
//   - 2026-12-28 12:00: the context (stop at the next step)
func RunArgs(ctx context.Context, args []string, ex gpt.Exec) error {
	opt, err := ParseOptions(args)
	if err != nil {
		return err
	}

	return Run(ctx, opt.WithThreads(ex.Threads()))
}

// Run compares the tokenizers and writes the table to the writer of the log (WithLog). When
// ctx ends it stops before the next tokenizer and gives the cause of ctx.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
//   - 2026-12-28 12:00: the context (stop at the next step)
//   - 2027-01-01 00:10: the writer of the log (WithLog)
func Run(ctx context.Context, opt Options) error {
	if err := Validate(&opt); err != nil {
		return err
	}

	raw, err := os.ReadFile(opt.input)
	if err != nil {
		return fmt.Errorf("tokens: %w", err)
	}

	return Compare(ctx, opt.log, opt, CutText(string(raw), opt.maxBytes))
}

// Validate checks the ranges of the options.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
//   - 2026-12-18 00:17: Add SuperBPE and the GPT-4 and Qwen split rules
//   - 2026-12-31 23:46: the names of WithKinds (CheckKinds)
//   - 2027-01-01 00:10: the writer of the log
func Validate(opt *Options) error {
	if err := CheckKinds(opt.kinds); err != nil {
		return err
	}

	switch {
	case opt.input == "":
		return fmt.Errorf("%w: give --input=FILE", ErrOption)
	case opt.log == nil:
		return fmt.Errorf("%w: no log writer: make the options with NewOptions", ErrOption)
	case opt.transition < 0:
		return fmt.Errorf("%w: transition must be 0 or more", ErrOption)
	case opt.maxBytes < ValPart:
		return fmt.Errorf("%w: max_bytes must be %d or more", ErrOption, ValPart)
	case opt.save != "" && opt.vocabSize > math.MaxUint16+1:
		return fmt.Errorf("%w: save needs a vocab_size of at most %d (uint16 files)",
			ErrOption, math.MaxUint16+1)
	}

	return nil
}

// ParseOptions reads the options of the command line.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
//   - 2026-12-18 00:17: Add SuperBPE and the GPT-4 and Qwen split rules
//   - 2026-12-31 17:38: the option specials
//   - 2026-12-31 23:46: the option kinds
func ParseOptions(args []string) (Options, error) {
	fs := flag.NewFlagSet("tokens", flag.ContinueOnError)

	var (
		input     = fs.String("input", "", "text file (necessary)")
		vocabSize = fs.Int("vocab_size", DefVocabSize, "tokens of each vocabulary")
		stage1    = fs.Int("transition", 0, "one-word tokens of superbpe (0: 90%)")
		maxBytes  = fs.Int("max_bytes", DefMaxBytes, "use this part of the text")
		save      = fs.String("save", "", "write the data sets <save>_<tokenizer>")
		dataRoot  = fs.String("data_root", DefDataRoot, "folder of the data sets")
		specials  = fs.String("specials", "", "special tokens of a family (nanogpt_go)")
		kinds     = fs.String("kinds", "", "only these tokenizers (bytebpe,gpt4bpe,...)")
	)

	if err := fs.Parse(args); err != nil {
		return Options{}, fmt.Errorf("tokens: %w", err)
	}

	if fs.NArg() > 0 {
		return Options{}, fmt.Errorf("%w: unexpected argument %q", ErrOption, fs.Arg(0))
	}

	return NewOptions(*input, *vocabSize).
		WithTransition(*stage1).
		WithMaxBytes(*maxBytes).
		WithSave(*save, *dataRoot).
		WithSpecials(tokenizer.Family(*specials)).
		WithKinds(SplitKinds(*kinds)...), nil
}

// SplitKinds gives the names of a comma-separated list; "" gives none.
//
// No benchmark: one split of a short option.
//
// Revisions:
//   - 2026-12-31 23:46: initial creation
func SplitKinds(list string) []string {
	if list == "" {
		return nil
	}

	return strings.Split(list, ",")
}

// CutText gives the first n bytes of a text, or less, so that it does not cut a character.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func CutText(text string, n int) string {
	if n >= len(text) {
		return text
	}

	for n > 0 && !utf8.RuneStart(text[n]) {
		n--
	}

	return text[:n]
}

// Compare trains each tokenizer on the first part of the text, and measures it on the last
// part, with a progress value after each tokenizer. When ctx ends it stops before the next
// tokenizer and gives the cause of ctx.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
//   - 2026-12-19 10:31: quantized matrices, Q1_0, SWAR decoders, var blocks
//   - 2026-12-28 12:00: the context (stop at the next step)
//   - 2026-12-31 17:38: a fixed size has room for the special tokens
//   - 2026-12-31 23:46: only the tokenizers of WithKinds (Selected)
//   - 2027-01-01 07:21: the progress values
func Compare(ctx context.Context, w io.Writer, opt Options, text string) error {
	var (
		train   = CutText(text, len(text)-len(text)/ValPart)
		c       = &Comparison{opt: opt, w: w, train: train, test: text[len(train):]}
		methods = Selected(opt)
		rep     = progress.NewReporter(opt.prog)
	)

	_, err := fmt.Fprintf(w, "train: %d bytes, test: %d bytes\n\n%s\n", len(c.train),
		len(c.test), Title)
	if err != nil {
		return fmt.Errorf("tokens: write: %w", err)
	}

	for i, m := range methods {
		if ctx.Err() != nil {
			return fmt.Errorf("tokens: %w", context.Cause(ctx))
		}

		if m.size == 0 {
			m.size = opt.vocabSize
		} else {
			m.size += len(tokenizer.FamilySpecials(opt.specials))
		}

		if err := c.Measure(m); err != nil {
			return fmt.Errorf("tokens: %s: %w", m.name, err)
		}

		v := progress.New(progress.StepTokens, progress.UnitTokenizers, int64(i+1),
			int64(len(methods)))
		if err := rep.Send(v); err != nil {
			return fmt.Errorf("tokens: %w", err)
		}
	}

	return nil
}

// Measure trains one tokenizer and writes its line of the table, and its files if the option
// save is set.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
//   - 2026-12-18 00:17: Add SuperBPE and the GPT-4 and Qwen split rules
//   - 2026-12-21 22:50: train the unigram tokenizer on several cores
//   - 2026-12-31 17:38: the special tokens of a family (WithSpecials)
func (c *Comparison) Measure(m Method) error {
	source := c.train
	if m.kind == tokenizer.KindChars {
		source = c.train + c.test // it has no token for a character that it did not see
	}

	opt := tokenizer.NewOptions(m.kind, m.size).
		WithThreads(c.opt.threads).
		WithSpecials(c.opt.specials)
	if c.opt.transition > 0 {
		opt = opt.WithTransition(c.opt.transition)
	}

	start := time.Now()

	vocab, err := tokenizer.TrainWith(source, opt)
	if err != nil {
		return fmt.Errorf("train: %w", err)
	}

	trainTime := time.Since(start)

	ids, speed, err := Encode(vocab, c.test)
	if err != nil {
		return err
	}

	_, err = fmt.Fprintf(c.w, Line, m.name, vocab.Size(), len(ids),
		float64(len(c.test))/float64(max(1, len(ids))), trainTime.Seconds(), speed)
	if err != nil {
		return fmt.Errorf("write: %w", err)
	}

	if c.opt.save == "" {
		return nil
	}

	trainIDs, err := vocab.Encode(c.train)
	if err != nil {
		return fmt.Errorf("encode: %w", err)
	}

	return c.Save(c.opt.save+"_"+m.name, vocab, trainIDs, ids)
}

// Encode encodes a text again and again for MinTime. It gives the tokens and the highest
// speed in MB/s, and checks that the tokens give the same text.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func Encode(vocab *tokenizer.Vocab, text string) ([]int32, float64, error) {
	var (
		ids  []int32
		best = time.Duration(math.MaxInt64)
	)

	for begin := time.Now(); time.Since(begin) < MinTime; {
		start := time.Now()

		var err error
		if ids, err = vocab.Encode(text); err != nil {
			return nil, 0, fmt.Errorf("encode: %w", err)
		}

		best = min(best, time.Since(start))
	}

	if vocab.Decode(ids) != text {
		return nil, 0, ErrText
	}

	return ids, float64(len(text)) / MegaByte / max(best, 1).Seconds(), nil
}

// Save writes the vocabulary file and the data set of a tokenizer, for the commands train
// and sample with --dataset=<name>.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
//   - 2026-12-28 08:00: the file through a temporary file (fileio)
func (c *Comparison) Save(name string, vocab *tokenizer.Vocab, train, val []int32) error {
	dir := filepath.Join(c.opt.dataRoot, name)

	for _, d := range []string{VocabDir, dir} {
		if err := os.MkdirAll(d, DirMode); err != nil {
			return fmt.Errorf("save: %w", err)
		}
	}

	if err := vocab.Save(filepath.Join(VocabDir, name+".bin")); err != nil {
		return fmt.Errorf("save: %w", err)
	}

	for file, ids := range map[string][]int32{"train.bin": train, "val.bin": val} {
		raw := make([]byte, 0, 2*len(ids)) //nolint:mnd // uint16
		for _, id := range ids {
			//nolint:gosec // Validate checks the size of the vocabulary
			raw = binary.LittleEndian.AppendUint16(raw, uint16(id))
		}

		if err := fileio.WriteBytes(filepath.Join(dir, file), FileMode, raw); err != nil {
			return fmt.Errorf("save: %w", err)
		}
	}

	return nil
}
