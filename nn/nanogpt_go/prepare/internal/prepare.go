// Package internal is the code of package prepare: the command "prepare" writes the data
// sets of nanoGPT (train.bin, val.bin) and their vocabulary files, as the prepare.py
// scripts of nanoGPT, and the command "vocab" writes the vocabulary files of GPT-2, GPT-4
// and of a tokenizer.json, as "tools/export.py vocab". Neither needs Python.
package internal

import (
	"context"
	"errors"
	"flag"
	"fmt"
	"io"
	"os"
	"path/filepath"
	"runtime"
	"slices"
	"strings"

	"github.com/thebagchi/jexp/nn/nanogpt_go/internal/progress"
)

// The data sets of the command prepare, as the folders of nanoGPT/data.
//
// Revisions:
//   - 2026-12-30 14:41: initial creation
const (
	DatasetChars       = "shakespeare_char"
	DatasetShakespeare = "shakespeare"
	DatasetOWT         = "openwebtext"
)

// The defaults of the options: the folder of the data sets (as data_root of train), the
// folder of the vocabulary files, and the folder of the downloads in the user cache.
//
// Revisions:
//   - 2026-12-30 14:41: initial creation
const (
	DefaultDataRoot = "../nanogpt/data"
	DefaultVocabDir = "vocab"
	CacheName       = "nanogpt_go"
)

// The file names of a data set, and the modes of the new files and folders.
//
// Revisions:
//   - 2026-12-30 14:41: initial creation
const (
	TrainFile = "train.bin"
	ValFile   = "val.bin"
	InputFile = "input.txt"
	FileMode  = 0o644
	DirMode   = 0o755
)

// ErrOption is the error for a wrong option; ErrData for data that the command cannot use
// (a token id above 65535, a wrong vocabulary file).
//
// Revisions:
//   - 2026-12-30 14:41: initial creation
var (
	ErrOption = errors.New("bad option")
	ErrData   = errors.New("bad data")
)

// Options are the settings of the command prepare: the data set, the folder of the data
// sets, the folder of the vocabulary files, the folder of the downloads, the most files of
// OpenWebText in one run (0 for all), the goroutines of the tokenizer and the writer of the
// log, and the function of the progress values. NewOptions makes them.
//
// Revisions:
//   - 2026-12-30 14:41: initial creation
//   - 2027-01-01 07:21: the progress values (prog)
type Options struct {
	dataset  string
	dataRoot string
	vocabDir string
	cache    string
	files    int
	threads  int
	log      io.Writer
	prog     progress.Func
}

// NewOptions gives the options of the data set: DefaultDataRoot, DefaultVocabDir, the
// downloads in the user cache (DefaultCache), all files, one goroutine for each CPU and
// the log on standard output, and no progress values.
//
// Revisions:
//   - 2026-12-30 14:41: initial creation
//   - 2027-01-01 07:21: no progress values
func NewOptions(dataset string) Options {
	return Options{
		dataset:  dataset,
		dataRoot: DefaultDataRoot,
		vocabDir: DefaultVocabDir,
		cache:    DefaultCache(),
		files:    0,
		threads:  runtime.NumCPU(),
		log:      os.Stdout,
		prog:     nil,
	}
}

// DefaultCache gives the folder of the downloads: nanogpt_go in the user cache folder, or
// in the temporary folder when there is no user cache folder.
//
// Revisions:
//   - 2026-12-30 14:41: initial creation
func DefaultCache() string {
	dir, err := os.UserCacheDir()
	if err != nil {
		dir = os.TempDir()
	}

	return filepath.Join(dir, CacheName)
}

// WithDataRoot gives o with the folder of the data sets; the data set goes into
// dir/<dataset>.
//
// Revisions:
//   - 2026-12-30 14:41: initial creation
func (o Options) WithDataRoot(dir string) Options {
	o.dataRoot = dir

	return o
}

// WithVocabDir gives o with the folder of the vocabulary files.
//
// Revisions:
//   - 2026-12-30 14:41: initial creation
func (o Options) WithVocabDir(dir string) Options {
	o.vocabDir = dir

	return o
}

// WithCache gives o with the folder of the downloads.
//
// Revisions:
//   - 2026-12-30 14:41: initial creation
func (o Options) WithCache(dir string) Options {
	o.cache = dir

	return o
}

// WithFiles gives o with the most files of OpenWebText that one run does; 0 for all.
//
// Revisions:
//   - 2026-12-30 14:41: initial creation
func (o Options) WithFiles(n int) Options {
	o.files = n

	return o
}

// WithThreads gives o with the number of goroutines of the tokenizer.
//
// Revisions:
//   - 2026-12-30 14:41: initial creation
func (o Options) WithThreads(n int) Options {
	o.threads = n

	return o
}

// WithLog gives o with the writer of the log; nil for no log.
//
// Revisions:
//   - 2026-12-30 14:41: initial creation
func (o Options) WithLog(w io.Writer) Options {
	if w == nil {
		w = io.Discard
	}

	o.log = w

	return o
}

// WithProgress gives o with the function of the progress values: StepDownload, the bytes of
// each download, and for openwebtext StepPrepare, the files that are done of all files,
// after each file; nil for none.
//
// Revisions:
//   - 2027-01-01 07:21: initial creation
func (o Options) WithProgress(f progress.Func) Options {
	o.prog = f

	return o
}

// Datasets gives the names of the data sets of the command prepare.
//
// Revisions:
//   - 2026-12-30 14:41: initial creation
func Datasets() []string {
	return []string{DatasetChars, DatasetShakespeare, DatasetOWT}
}

// Validate checks the options: a known data set, folders, files 0 or more, threads 1 or
// more.
//
// Revisions:
//   - 2026-12-30 14:41: initial creation
func Validate(o *Options) error {
	switch {
	case !slices.Contains(Datasets(), o.dataset):
		return fmt.Errorf("%w: dataset %q; it must be one of %s", ErrOption, o.dataset,
			strings.Join(Datasets(), ", "))
	case o.dataRoot == "" || o.vocabDir == "" || o.cache == "":
		return fmt.Errorf("%w: data_root, vocab_dir and cache must not be empty",
			ErrOption)
	case o.files < 0:
		return fmt.Errorf("%w: files = %d; it must be 0 (all) or more", ErrOption, o.files)
	case o.threads < 1:
		return fmt.Errorf("%w: threads = %d; it must be 1 or more", ErrOption, o.threads)
	case o.log == nil:
		return fmt.Errorf("%w: no log writer: make the options with NewOptions", ErrOption)
	}

	return nil
}

// Run writes the data set of o: train.bin and val.bin in data_root/<dataset>, and its
// vocabulary file in vocab_dir. It stops when ctx ends; the error is then the cause of
// ctx.
//
// Revisions:
//   - 2026-12-30 14:41: initial creation
func Run(ctx context.Context, o Options) error {
	if err := Validate(&o); err != nil {
		return err
	}

	var err error

	switch o.dataset {
	case DatasetChars:
		err = PrepareChars(ctx, &o)
	case DatasetShakespeare:
		err = PrepareShakespeare(ctx, &o)
	case DatasetOWT:
		err = PrepareOWT(ctx, &o)
	}

	if cause := context.Cause(ctx); cause != nil {
		return cause //nolint:wrapcheck // the cause of the stop, as the other commands
	}

	return err
}

// RunArgs is Run for the command line: args are the options of the command prepare.
//
// Revisions:
//   - 2026-12-30 14:41: initial creation
func RunArgs(ctx context.Context, args []string) error {
	opt, err := ParseOptions(args)
	if err != nil {
		return err
	}

	return Run(ctx, opt)
}

// ParseOptions reads the options of the command prepare.
//
// Revisions:
//   - 2026-12-30 14:41: initial creation
func ParseOptions(args []string) (Options, error) {
	var (
		fs  = flag.NewFlagSet("prepare", flag.ContinueOnError)
		def = NewOptions("")
	)

	// The flags: the data set, the folders, then the work of OpenWebText.
	var (
		dataset  = fs.String("dataset", "", "data set: "+strings.Join(Datasets(), ", "))
		dataRoot = fs.String("data_root", def.dataRoot, "folder of the data sets")
		vocabDir = fs.String("vocab_dir", def.vocabDir, "folder of the vocabulary files")
		cache    = fs.String("cache", def.cache, "folder of the downloads")
		files    = fs.Int("files", def.files, "openwebtext: files of this run (0: all)")
		threads  = fs.Int("threads", def.threads, "goroutines of the tokenizer")
	)

	if err := fs.Parse(args); err != nil {
		return def, fmt.Errorf("prepare: %w", err)
	}

	if fs.NArg() > 0 {
		return def, fmt.Errorf("%w: unexpected argument %q", ErrOption, fs.Arg(0))
	}

	return NewOptions(*dataset).WithDataRoot(*dataRoot).WithVocabDir(*vocabDir).
		WithCache(*cache).WithFiles(*files).WithThreads(*threads), nil
}

// DataDir gives the folder of the data set of o, and makes it.
//
// Revisions:
//   - 2026-12-30 14:41: initial creation
func DataDir(o *Options) (string, error) {
	dir := filepath.Join(o.dataRoot, o.dataset)
	if err := os.MkdirAll(dir, DirMode); err != nil {
		return "", fmt.Errorf("prepare: %w", err)
	}

	return dir, nil
}
