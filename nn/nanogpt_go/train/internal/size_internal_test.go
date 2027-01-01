package internal

import (
	"errors"
	"io"
	"strings"
	"testing"

	"github.com/thebagchi/jexp/nn/nanogpt_go/data"
	"github.com/thebagchi/jexp/nn/nanogpt_go/gpt"
)

// CountCase is one value of TestCountOf: the setting value, the count, and ok.
//
// Revisions:
//   - 2026-12-30 11:00: initial creation
type CountCase struct {
	v    any
	want Count
	ok   bool
}

// TestCountOf checks the values of n_params: integers, integral floats, and text with
// and without K, M and B; and false for 0, negative, fractional, unknown and wrong types.
//
// Revisions:
//   - 2026-12-30 11:00: initial creation
func TestCountOf(t *testing.T) {
	t.Parallel()

	for _, c := range []CountCase{
		{v: 10_000_000, want: 10_000_000, ok: true},
		{v: 2e6, want: 2_000_000, ok: true},
		{v: "10M", want: 10_000_000, ok: true},
		{v: "1.5M", want: 1_500_000, ok: true},
		{v: " 500K ", want: 500_000, ok: true},
		{v: "1B", want: 1_000_000_000, ok: true},
		{v: "123", want: 123, ok: true},
		{v: 0, want: 0, ok: false},
		{v: -5, want: 0, ok: false},
		{v: 1.5, want: 0, ok: false},
		{v: "10m", want: 0, ok: false},
		{v: "M", want: 0, ok: false},
		{v: "-1M", want: 0, ok: false},
		{v: true, want: 0, ok: false},
	} {
		got, ok := CountOf(c.v)
		if got != c.want || ok != c.ok {
			t.Errorf("%v: %d %v, want %d %v", c.v, got, ok, c.want, c.ok)
		}
	}
}

// TestSizeFor checks SizeFor against all depths (CheckNearest). With the GPT-2 vocabulary
// and a block of 1024, 124M gives 12, 12, 768.
//
// Revisions:
//   - 2026-12-30 11:00: initial creation
func TestSizeFor(t *testing.T) {
	t.Parallel()

	cfg, _ := SizeFor(124_000_000, 1024, Gpt2VocabSize, false)
	if cfg.NLayer() != 12 || cfg.NHead() != 12 || cfg.NEmbd() != 768 {
		t.Errorf("124M: %d, %d, %d; want 12, 12, 768", cfg.NLayer(), cfg.NHead(),
			cfg.NEmbd())
	}

	for _, target := range []Count{1, 1_000_000, 10_000_000, 110_000_000, 1_500_000_000} {
		for _, bias := range []bool{false, true} {
			CheckNearest(t, target, gpt.NewConfig(256, 65).WithBias(bias))
		}
	}
}

// CheckNearest checks SizeFor for the block size, the vocabulary and the bias of base: the
// size has n_embd = HeadSize * n_layer and n_head = n_layer, its count is gpt.ParamCount,
// and no depth up to MaxDepth is nearer to the target.
//
// Revisions:
//   - 2026-12-30 11:00: initial creation
func CheckNearest(t *testing.T, target Count, base gpt.Config) {
	t.Helper()

	var (
		cfg, n = SizeFor(target, base.BlockSize(), base.VocabSize(), base.Bias())
		d      = cfg.NLayer()
	)

	if cfg.NHead() != d || cfg.NEmbd() != HeadSize*d || cfg.Bias() != base.Bias() ||
		n != gpt.ParamCount(cfg) {
		t.Errorf("%d: size %d, %d, %d, bias %v, count %d", target, d, cfg.NHead(),
			cfg.NEmbd(), cfg.Bias(), n)
	}

	for depth := 1; depth <= MaxDepth; depth++ {
		other := gpt.ParamCount(base.WithLayers(depth, depth, HeadSize*depth))
		if Distance(other, int(target)) < Distance(n, int(target)) {
			t.Errorf("%d: depth %d (%d) is nearer than %d (%d)", target, depth, other,
				d, n)

			return
		}
	}
}

// TestParams checks n_params in the settings: the value of --n_params, and ErrValue with
// n_layer (an argument or a config file value), with WithLayers, and for init_from resume.
//
// Revisions:
//   - 2026-12-30 11:00: initial creation
func TestParams(t *testing.T) {
	t.Parallel()

	opt, _, err := Parse([]string{"--n_params=10M"})
	if err != nil || opt.nParams != 10_000_000 || Validate(&opt) != nil {
		t.Errorf("--n_params=10M: %d, %v, %v", opt.nParams, err, Validate(&opt))
	}

	for name, args := range map[string][]string{
		"n_layer":    {"--n_params=10M", "--n_layer=4"},
		"n_embd":     {"--n_embd=128", "--n_params=10M"},
		"resume":     {"--n_params=10M", "--init_from=resume"},
		"bad number": {"--n_params=10m"},
	} {
		opt, _, err := Parse(args)
		if err == nil {
			err = Validate(&opt)
		}

		if !errors.Is(err, ErrValue) && !errors.Is(err, ErrType) {
			t.Errorf("%s: %v, want ErrValue or ErrType", name, err)
		}
	}

	both := Defaults().WithParams(10_000_000).WithLayers(4, 4, 128)
	if err := Validate(&both); !errors.Is(err, ErrValue) {
		t.Errorf("WithParams and WithLayers: %v, want ErrValue", err)
	}
}

// TestDepth checks depth in the settings: the value of --depth, and ErrValue below 0, with
// n_params, with n_layer, with WithLayers and for init_from resume.
//
// Revisions:
//   - 2026-12-30 12:00: initial creation
func TestDepth(t *testing.T) {
	t.Parallel()

	opt, _, err := Parse([]string{"--depth=4"})
	if err != nil || opt.depth != 4 || Validate(&opt) != nil {
		t.Errorf("--depth=4: %d, %v, %v", opt.depth, err, Validate(&opt))
	}

	for name, args := range map[string][]string{
		"negative": {"--depth=-1"},
		"n_params": {"--depth=4", "--n_params=10M"},
		"n_layer":  {"--n_layer=4", "--depth=4"},
		"resume":   {"--depth=4", "--init_from=resume"},
	} {
		opt, _, err := Parse(args)
		if err == nil {
			err = Validate(&opt)
		}

		if !errors.Is(err, ErrValue) {
			t.Errorf("%s: %v, want ErrValue", name, err)
		}
	}

	both := Defaults().WithLayers(4, 4, 128).WithDepth(4)
	if err := Validate(&both); !errors.Is(err, ErrValue) {
		t.Errorf("WithLayers and WithDepth: %v, want ErrValue", err)
	}
}

// TestNewConfig checks the size of a new model for 65 tokens: n_layer, n_head and n_embd;
// depth 4 gives 4, 4, 256; n_params gives the size of SizeFor; depth and n_params write the
// size to the settings and to the log.
//
// Revisions:
//   - 2026-12-30 12:00: initial creation
func TestNewConfig(t *testing.T) {
	t.Parallel()

	type Case struct {
		opt  Options
		want [3]int
		log  string
	}

	var (
		params, _ = SizeFor(1_000_000, DefBlockSize, 65, false)
		size      = [3]int{params.NLayer(), params.NHead(), params.NEmbd()}
		def       = Defaults()
		cases     = map[string]Case{
			"layers":   {def.WithLayers(2, 2, 64), [3]int{2, 2, 64}, ""},
			"depth":    {def.WithDepth(4), [3]int{4, 4, 256}, "depth = 4"},
			"n_params": {def.WithParams(1_000_000), size, "n_params = 1.00M"},
		}
	)

	for name, c := range cases {
		var (
			log  strings.Builder
			tr   = SizeTrainer(c.opt, &log)
			cfg  = tr.NewConfig(65)
			got  = [3]int{cfg.NLayer(), cfg.NHead(), cfg.NEmbd()}
			kept = [3]int{tr.s.nLayer, tr.s.nHead, tr.s.nEmbd}
		)

		if got != c.want || kept != c.want {
			t.Errorf("%s: config %v, settings %v, want %v", name, got, kept, c.want)
		}

		if !strings.Contains(log.String(), c.log) || (c.log == "") != (log.Len() == 0) {
			t.Errorf("%s: log %q, want %q", name, log.String(), c.log)
		}
	}
}

// SizeTrainer gives a Trainer with the settings opt and the log out, without a model or data.
//
// No benchmark: a test helper.
//
// Revisions:
//   - 2026-12-30 12:00: initial creation
//   - 2026-12-31 17:59: bos and packer
//   - 2027-01-01 07:21: rep
func SizeTrainer(opt Options, out io.Writer) *Trainer {
	return &Trainer{
		s:          opt,
		m:          nil,
		splits:     [NumSplits]*data.Tokens{},
		rng:        nil,
		bos:        0,
		packer:     nil,
		x:          nil,
		y:          nil,
		ex:         nil,
		ey:         nil,
		tokenBytes: nil,
		iterNum:    0,
		bestVal:    StartBestVal,
		out:        out,
		rep:        nil,
		err:        nil,
	}
}
