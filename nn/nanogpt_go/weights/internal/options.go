package internal

import (
	"context"
	"flag"
	"fmt"
	"io"
	"os"
	"path/filepath"
	"strconv"

	"github.com/thebagchi/jexp/nn/nanogpt_go/gpt"
	"github.com/thebagchi/jexp/nn/nanogpt_go/internal/download"
	"github.com/thebagchi/jexp/nn/nanogpt_go/internal/progress"
)

// The GPT-2 file of Hugging Face: the URL (model name, revision), the file name in the
// cache, the folder of the cache in the cache directory of the user, and the size of all
// GPT-2 models: the block size, the vocabulary and the data set of the model file.
//
// Revisions:
//   - 2026-12-30 14:46: initial creation
const (
	GPT2URL     = "https://huggingface.co/openai-community/%s/resolve/%s/model.safetensors"
	GPT2File    = "model.safetensors"
	CacheFolder = "nanogpt_go"
	GPT2Block   = 1024
	GPT2Vocab   = 50257
	GPT2Dataset = "openwebtext"
)

// The sizes of the GPT-2 models (small, medium, large, XL): the layers, the heads and the
// width.
//
// Revisions:
//   - 2026-12-30 14:57: initial creation
const (
	SmallLayers  = 12
	SmallHeads   = 12
	SmallWidth   = 768
	MediumLayers = 24
	MediumHeads  = 16
	MediumWidth  = 1024
	LargeLayers  = 36
	LargeHeads   = 20
	LargeWidth   = 1280
	XLLayers     = 48
	XLHeads      = 25
	XLWidth      = 1600
)

// GPT2Model is one GPT-2 model of Hugging Face: its name, its size, and the revision (a
// commit) and the SHA-256 of its model.safetensors.
//
// Revisions:
//   - 2026-12-30 14:46: initial creation
type GPT2Model struct {
	name                 string
	layers, heads, width int
	commit, sum          string
}

// Options are the settings of a conversion: the output model file, the source (a GPT-2
// name or a ckpt.pt), the directory of the downloads, and the writer of the progress and
// the summary, and the function of the progress values.
//
// Revisions:
//   - 2026-12-30 14:46: initial creation
//   - 2027-01-01 07:21: the progress values (prog)
type Options struct {
	out   string
	gpt2  string
	ckpt  string
	cache string
	log   io.Writer
	prog  progress.Func
}

// GPT2Models gives the four GPT-2 models, with the revision and the SHA-256 of the file of
// 2026-12-30.
//
// Revisions:
//   - 2026-12-30 14:46: initial creation
func GPT2Models() []GPT2Model {
	return []GPT2Model{
		{
			name:   "gpt2",
			layers: SmallLayers,
			heads:  SmallHeads,
			width:  SmallWidth,
			commit: "607a30d783dfa663caf39e06633721c8d4cfcd7e",
			sum:    "248dfc3911869ec493c76e65bf2fcf7f615828b0254c12b473182f0f81d3a707",
		},
		{
			name:   "gpt2-medium",
			layers: MediumLayers,
			heads:  MediumHeads,
			width:  MediumWidth,
			commit: "6dcaa7a952f72f9298047fd5137cd6e4f05f41da",
			sum:    "fc5a354a19255ad494f3d71549390baca1ccf61d1d822b9408971705c687c9cd",
		},
		{
			name:   "gpt2-large",
			layers: LargeLayers,
			heads:  LargeHeads,
			width:  LargeWidth,
			commit: "32b71b12589c2f8d625668d2335a01cac3249519",
			sum:    "5f47f3e12f91cd33b662ce7e433b6150ad5512b5884a2cee961b50e9c3bbebce",
		},
		{
			name:   "gpt2-xl",
			layers: XLLayers,
			heads:  XLHeads,
			width:  XLWidth,
			commit: "15ea56dee5df4983c59b2538573817e1667135e2",
			sum:    "0f8b28eb05a8075f48b61b6f35332978c74fc7763fa9fb4051a1c30511736a6a",
		},
	}
}

// GPT2ModelOf gives the GPT-2 model name, and false for another name.
//
// No benchmark: a search in a list of 4.
//
// Revisions:
//   - 2026-12-30 14:46: initial creation
func GPT2ModelOf(name string) (GPT2Model, bool) {
	for _, m := range GPT2Models() {
		if m.name == name {
			return m, true
		}
	}

	var none GPT2Model

	return none, false
}

// Config gives the size of the GPT-2 model: block 1024, 50257 tokens, the biases.
//
// Revisions:
//   - 2026-12-30 14:46: initial creation
func (g GPT2Model) Config() gpt.Config {
	return gpt.NewConfig(GPT2Block, GPT2Vocab).WithLayers(g.layers, g.heads, g.width).
		WithBias(true)
}

// DefaultCache gives the directory of the downloads: nanogpt_go in the cache directory of
// the user (os.UserCacheDir), or in the temporary directory without one.
//
// Revisions:
//   - 2026-12-30 14:46: initial creation
func DefaultCache() string {
	dir, err := os.UserCacheDir()
	if err != nil {
		dir = os.TempDir()
	}

	return filepath.Join(dir, CacheFolder)
}

// NewOptions gives the options to write the model file out, with no source, the default
// cache, the summary on standard output and no progress values.
//
// Revisions:
//   - 2026-12-30 14:46: initial creation
//   - 2027-01-01 07:21: no progress values
func NewOptions(out string) Options {
	return Options{
		out:   out,
		gpt2:  "",
		ckpt:  "",
		cache: DefaultCache(),
		log:   os.Stdout,
		prog:  nil,
	}
}

// WithProgress gives o with the function of the progress values: StepDownload, the bytes of
// the download of WithGPT2; nil for none.
//
// Revisions:
//   - 2027-01-01 07:21: initial creation
func (o Options) WithProgress(f progress.Func) Options {
	o.prog = f

	return o
}

// WithGPT2 gives o with the GPT-2 model name as the source: gpt2, gpt2-medium, gpt2-large or
// gpt2-xl.
//
// Revisions:
//   - 2026-12-30 14:46: initial creation
func (o Options) WithGPT2(name string) Options {
	o.gpt2 = name

	return o
}

// WithCheckpoint gives o with the nanoGPT ckpt.pt path as the source.
//
// Revisions:
//   - 2026-12-30 14:46: initial creation
func (o Options) WithCheckpoint(path string) Options {
	o.ckpt = path

	return o
}

// WithCache gives o with the directory of the downloads.
//
// Revisions:
//   - 2026-12-30 14:46: initial creation
func (o Options) WithCache(dir string) Options {
	o.cache = dir

	return o
}

// WithLog gives o with the writer of the progress and the summary; nil for none.
//
// Revisions:
//   - 2026-12-30 14:46: initial creation
func (o Options) WithLog(w io.Writer) Options {
	o.log = w

	return o
}

// RunArgs reads the command line arguments and writes the model file, until ctx ends.
//
// Revisions:
//   - 2026-12-30 14:46: initial creation
func RunArgs(ctx context.Context, args []string) error {
	opt, err := ParseOptions(args)
	if err != nil {
		return err
	}

	return Run(ctx, opt)
}

// ParseOptions reads the options of the command line.
//
// No benchmark: it reads the command line one time.
//
// Revisions:
//   - 2026-12-30 14:46: initial creation
func ParseOptions(args []string) (Options, error) {
	var (
		fs  = flag.NewFlagSet("weights", flag.ContinueOnError)
		def = NewOptions("")
	)

	// The flags: the source, the output file and the directory of the downloads.
	var (
		gpt2 = fs.String(
			"gpt2",
			"",
			"GPT-2 model: gpt2, gpt2-medium, gpt2-large, gpt2-xl",
		)
		ckpt  = fs.String("ckpt", "", "nanoGPT checkpoint ckpt.pt")
		out   = fs.String("out", "", "model file to write (necessary)")
		cache = fs.String("cache", def.cache, "directory of the downloaded files")
	)

	if err := fs.Parse(args); err != nil {
		var none Options

		return none, fmt.Errorf("weights: %w", err)
	}

	if fs.NArg() > 0 {
		var none Options

		return none, fmt.Errorf("%w: unexpected argument %q", ErrOption, fs.Arg(0))
	}

	return NewOptions(*out).WithGPT2(*gpt2).WithCheckpoint(*ckpt).WithCache(*cache), nil
}

// Validate checks the options: an output file, one source, a known GPT-2 name, a cache for
// GPT-2.
//
// Revisions:
//   - 2026-12-30 14:46: initial creation
func Validate(o *Options) error {
	_, known := GPT2ModelOf(o.gpt2)

	switch {
	case o.out == "":
		return fmt.Errorf("%w: give --out", ErrOption)
	case (o.gpt2 == "") == (o.ckpt == ""):
		return fmt.Errorf("%w: give one of --gpt2 and --ckpt", ErrOption)
	case o.gpt2 != "" && !known:
		return fmt.Errorf(
			"%w: GPT-2 model %q; it must be gpt2, gpt2-medium, gpt2-large or "+
				"gpt2-xl",
			ErrOption,
			o.gpt2,
		)
	case o.gpt2 != "" && o.cache == "":
		return fmt.Errorf("%w: give --cache for --gpt2", ErrOption)
	}

	return nil
}

// Run writes the model file of the source of opt: for GPT-2 it downloads the file into the
// cache first (not again when the file is there with the correct SHA-256). It stops when ctx
// ends; the model file is then not written.
//
// Revisions:
//   - 2026-12-30 14:46: initial creation
func Run(ctx context.Context, opt Options) error {
	if err := Validate(&opt); err != nil {
		return err
	}

	var (
		n    int
		info gpt.Info
		err  error
	)

	if opt.gpt2 != "" {
		n, info, err = RunGPT2(ctx, opt)
	} else {
		n, info, err = RunCheckpoint(ctx, opt)
	}

	if err != nil {
		return err
	}

	if opt.log != nil {
		_, _ = fmt.Fprintf(
			opt.log,
			"wrote %s: %s parameters, dataset '%s', iter %d, best "+
				"val loss %.4f\n",
			opt.out,
			Commas(n),
			info.Dataset(),
			info.IterNum(),
			info.BestValLoss(),
		)
	}

	return nil
}

// RunGPT2 downloads the GPT-2 file of opt and converts it. It gives the number of
// parameters and the information of the model file.
//
// Revisions:
//   - 2026-12-30 14:46: initial creation
//   - 2027-01-01 07:21: the progress values of the download
func RunGPT2(ctx context.Context, opt Options) (int, gpt.Info, error) {
	var (
		model, _ = GPT2ModelOf(opt.gpt2) // Validate checked the name
		url      = fmt.Sprintf(GPT2URL, model.name, model.commit)
		path     = filepath.Join(opt.cache, model.name, GPT2File)
		req      = download.NewRequest(url, path).WithSum(model.sum).WithLog(opt.log).
				WithProgress(progress.NewReporter(opt.prog))
		info = gpt.NewInfo(GPT2Dataset)
	)

	if err := download.Get(ctx, req); err != nil {
		return 0, info, fmt.Errorf("weights: %w", err)
	}

	f, err := OpenSafe(path)
	if err != nil {
		return 0, info, err
	}

	defer func() {
		_ = f.Close()
	}()

	job := Job{cfg: model.Config(), info: info, out: opt.out}
	n, err := Convert(ctx, NewGPT2Source(f), job)

	return n, info, err
}

// RunCheckpoint converts the ckpt.pt of opt, and tells of each data type that it converted
// to float32. It gives the number of parameters and the information of the model file.
//
// Benchmark: BenchmarkConvert.
//
// Revisions:
//   - 2026-12-30 14:46: initial creation
//   - 2026-12-30 14:57: tells of the conversions to float32
func RunCheckpoint(ctx context.Context, opt Options) (int, gpt.Info, error) {
	var none gpt.Info

	c, err := OpenCheckpoint(opt.ckpt)
	if err != nil {
		return 0, none, err
	}

	defer func() {
		_ = c.Close()
	}()

	cfg, err := c.Config()
	if err != nil {
		return 0, none, err
	}

	info, err := c.Info()
	if err != nil {
		return 0, none, err
	}

	n, err := Convert(ctx, c, Job{cfg: cfg, info: info, out: opt.out})
	if err == nil && opt.log != nil {
		for _, d := range c.Converted() {
			_, _ = fmt.Fprintf(opt.log, "converted the %s tensors to float32\n", d)
		}
	}

	return n, info, err
}

// Commas gives n with a comma between each group of three digits, as {n:,} of Python.
//
// No benchmark: it formats one number of the summary.
//
// Revisions:
//   - 2026-12-30 14:46: initial creation
func Commas(n int) string {
	var (
		s   = strconv.Itoa(n)
		out []byte
	)

	for i := range len(s) {
		if i > 0 && (len(s)-i)%3 == 0 && s[i-1] != '-' {
			out = append(out, ',')
		}

		out = append(out, s[i])
	}

	return string(out)
}
