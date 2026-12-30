package internal

import (
	"errors"
	"math"
	"strings"
	"testing"

	"github.com/thebagchi/jexp/nn/nanogpt_go/gpt"
)

// The model of the schedule tests: depth 4 (n_embd 256) for the 65 tokens of
// shakespeare_char, block 64, batch 4 and the default 40 accumulation steps (10,240 tokens
// per iteration); SchedBlocks and SchedHead are its scaling parameters.
//
// Revisions:
//   - 2026-12-30 13:00: initial creation
const (
	SchedDepth  = 4
	SchedVocab  = 65
	SchedBlock  = 64
	SchedBatch  = 4
	SchedBlocks = 3_147_776
	SchedHead   = 16_640
	SchedIters  = 3_708
)

// SchedOptions gives the settings of the schedule tests with depth SchedDepth, and the
// model size of NewConfig for them.
//
// No benchmark: a test helper.
//
// Revisions:
//   - 2026-12-30 13:00: initial creation
func SchedOptions() (Options, gpt.Config) {
	var (
		s   = Defaults().WithDepth(SchedDepth).WithBatch(SchedBatch, SchedBlock)
		cfg = gpt.NewConfig(SchedBlock, SchedVocab).
			WithLayers(SchedDepth, SchedDepth, HeadSize*SchedDepth)
	)

	return s, cfg
}

// TestScalingParams checks ScalingParams: the blocks and wte of depth 4, and all tensors
// but wpe and ln_f, with and without the bias.
//
// Revisions:
//   - 2026-12-30 13:00: initial creation
func TestScalingParams(t *testing.T) {
	t.Parallel()

	_, cfg := SchedOptions()
	if blocks, head := ScalingParams(cfg); blocks != SchedBlocks || head != SchedHead {
		t.Errorf("depth 4: %d + %d, want %d + %d", blocks, head, SchedBlocks, SchedHead)
	}

	for bias, finalNorm := range map[bool]int{false: 1, true: 2} {
		var (
			c            = cfg.WithBias(bias)
			blocks, head = ScalingParams(c)
			want         = gpt.ParamCount(c) - (SchedBlock+finalNorm)*c.NEmbd()
		)

		if blocks+head != want {
			t.Errorf("bias %v: %d, want %d", bias, blocks+head, want)
		}
	}
}

// TestScheduleFor checks the schedule of depth 4: 12 x 3,164,416 / 10,240 = 3,708
// iterations and the learning rates times sqrt(768 / 256); each given value of max_iters,
// lr_decay_iters, learning_rate and min_lr stays alone (lr_decay_iters follows a given
// max_iters); at least 1 iteration.
//
// Revisions:
//   - 2026-12-30 13:00: initial creation
func TestScheduleFor(t *testing.T) {
	t.Parallel()

	s, cfg := SchedOptions()
	CheckDepthSchedule(t, &s, cfg)

	base, _ := SchedOptions()

	all := base.WithMaxIters(5000).WithDecayIters(4000).WithLearningRate(1e-3).WithMinLR(1e-4)
	ScheduleFor(&all, cfg, 0).Apply(&all)

	if all.maxIters != 5000 || all.lRDecayIters != 4000 || all.learningRate != 1e-3 ||
		all.minLR != 1e-4 {
		t.Errorf("all given: %+v", all)
	}

	some := base.WithMaxIters(5000).WithLearningRate(1e-3)
	ScheduleFor(&some, cfg, 0).Apply(&some)

	if some.lRDecayIters != 5000 || some.minLR != DefMinLR*math.Sqrt(3) {
		t.Errorf("max_iters and learning_rate given: lr_decay_iters %d, min_lr %g",
			some.lRDecayIters, some.minLR)
	}

	tiny, _ := SchedOptions()
	tiny = tiny.WithParamDataRatio(1e-6)

	if n := ScheduleFor(&tiny, cfg, 0).iters; n != 1 {
		t.Errorf("ratio 1e-6: %d iterations, want 1", n)
	}
}

// TestScheduleLines checks the log of the schedule: each step of the calculation, and that
// the settings of the last line give the same schedule without depth.
//
// Revisions:
//   - 2026-12-30 13:00: initial creation
func TestScheduleLines(t *testing.T) {
	t.Parallel()

	s, cfg := SchedOptions()
	p := ScheduleFor(&s, cfg, 0)
	p.Apply(&s)

	var (
		lines = p.Lines()
		text  = strings.Join(lines, "\n")
	)

	for _, want := range []string{
		"3,147,776 (blocks) + 16,640 (lm_head, shared with wte) = 3,164,416",
		"target_param_data_ratio 12 x 3,164,416 / 10,240 tokens per iteration",
		"37,972,992 / 10,240 = 3,708", "lr_decay_iters = max_iters = 3,708",
		"learning_rate = 0.0006 x sqrt(768 / 256)", "min_lr = 6e-05 x sqrt(768 / 256)",
		"warmup_iters = 2,000 (54 %",
	} {
		if !strings.Contains(text, want) {
			t.Errorf("no %q in\n%s", want, text)
		}
	}

	_, flags, _ := strings.Cut(lines[len(lines)-1], ": ")

	back, _, err := Parse(strings.Fields(flags))
	if err != nil || back.maxIters != s.maxIters || back.lRDecayIters != s.lRDecayIters ||
		back.learningRate != s.learningRate || back.minLR != s.minLR {
		t.Errorf("%s: %v, %+v", flags, err, back)
	}

	base, _ := SchedOptions()
	given := base.WithMaxIters(5000).WithDecayIters(6000).WithLearningRate(1e-3)

	text = strings.Join(ScheduleFor(&given, cfg, 0).Lines(), "\n")
	for _, want := range []string{
		"max_iters = 5,000 from the settings: 5,000 x 10,240",
		"lr_decay_iters = 6,000 from the settings",
		"learning_rate = 0.001 from the settings, not scaled", "min_lr = 6e-05 x sqrt",
	} {
		if !strings.Contains(text, want) {
			t.Errorf("given: no %q in\n%s", want, text)
		}
	}
}

// TestValidateRatio checks target_param_data_ratio: ErrValue for 0, below 0, above
// MaxParamDataRatio and without depth; a value with depth is correct.
//
// Revisions:
//   - 2026-12-30 13:00: initial creation
func TestValidateRatio(t *testing.T) {
	t.Parallel()

	for name, args := range map[string][]string{
		"zero":     {"--depth=4", "--target_param_data_ratio=0"},
		"negative": {"--depth=4", "--target_param_data_ratio=-1"},
		"large":    {"--depth=4", "--target_param_data_ratio=2e6"},
		"no depth": {"--target_param_data_ratio=20"},
	} {
		opt, _, err := Parse(args)
		if err == nil {
			err = Validate(&opt)
		}

		if !errors.Is(err, ErrValue) {
			t.Errorf("%s: %v, want ErrValue", name, err)
		}
	}

	opt, _, err := Parse([]string{"--depth=4", "--target_param_data_ratio=20"})
	if err != nil || Validate(&opt) != nil || opt.paramDataRatio != 20 {
		t.Errorf("ratio 20: %v, %v, %g", err, Validate(&opt), opt.paramDataRatio)
	}

	if opt := Defaults().WithParamDataRatio(20); !errors.Is(Validate(&opt), ErrValue) {
		t.Error("WithParamDataRatio without WithDepth: no ErrValue")
	}
}

// CheckDepthSchedule applies the schedule of depth 4 to s and checks it: the tokens, 3,708
// iterations, and the learning rates times sqrt(768 / 256).
//
// No benchmark: a test helper.
//
// Revisions:
//   - 2026-12-30 13:00: initial creation
func CheckDepthSchedule(t *testing.T, s *Options, cfg gpt.Config) {
	t.Helper()

	p := ScheduleFor(s, cfg, 0)
	p.Apply(s)

	if p.Tokens() != DefParamDataRatio*(SchedBlocks+SchedHead) || s.maxIters != SchedIters ||
		s.lRDecayIters != SchedIters {
		t.Errorf("tokens %d, max_iters %d, lr_decay_iters %d, want %d iterations",
			p.Tokens(), s.maxIters, s.lRDecayIters, SchedIters)
	}

	if scale := math.Sqrt(3); s.learningRate != DefLR*scale || s.minLR != DefMinLR*scale {
		t.Errorf("learning_rate %g, min_lr %g, want x %g", s.learningRate, s.minLR, scale)
	}
}

// TestSchedulePasses checks the passes over train.bin in the log: 37.8 passes over the
// 1,003,854 tokens of shakespeare_char with the note on the repeats, 0.4 passes without it,
// and no line when the train tokens are not known.
//
// Revisions:
//   - 2026-12-30 14:00: initial creation
func TestSchedulePasses(t *testing.T) {
	t.Parallel()

	s, cfg := SchedOptions()

	for train, want := range map[int]string{
		1_003_854: "37,969,920 tokens / 1,003,854 tokens of train.bin = 37.8 passes " +
			"over train.bin; the training repeats the data, so it can overfit",
		100_000_000: "37,969,920 tokens / 100,000,000 tokens of train.bin = 0.4 passes " +
			"over train.bin",
	} {
		text := strings.Join(ScheduleFor(&s, cfg, train).Lines(), "\n")
		if !strings.Contains(text, want+"\n") {
			t.Errorf("train %d: no %q in\n%s", train, want, text)
		}
	}

	if text := strings.Join(ScheduleFor(&s, cfg, 0).Lines(), "\n"); strings.Contains(text,
		"passes") {
		t.Errorf("train 0: a passes line in\n%s", text)
	}
}
