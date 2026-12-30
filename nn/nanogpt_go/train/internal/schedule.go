package internal

// The schedule of a model of the setting depth, as in nanochat: the number of iterations
// from a fixed number of tokens for each scaling parameter (target_param_data_ratio), and
// the learning rates scaled with sqrt(RefWidth / n_embd). The settings max_iters and
// lr_decay_iters, or learning_rate and min_lr, keep their values when they are given.

import (
	"fmt"
	"math"
	"strconv"
	"strings"

	"github.com/thebagchi/jexp/nn/nanogpt_go/gpt"
)

// RefWidth is the n_embd at which depth does not scale the learning rate, as in nanochat
// (the width of GPT-2 124M).
//
// Revisions:
//   - 2026-12-30 13:00: initial creation
const (
	RefWidth = 768
)

// The names of the tensors that ScalingParams uses: lm_head shares wte, and wpe and ln_f
// are not scaling parameters.
//
// Revisions:
//   - 2026-12-30 13:00: initial creation
const (
	TensorWte    = "wte"
	TensorWpe    = "wpe"
	PrefixFinalN = "ln_f."
)

// Percent is the factor of a fraction in percent.
//
// Revisions:
//   - 2026-12-30 13:00: initial creation
const (
	Percent = 100
)

// Schedule is the training length and the learning rates that the setting depth gives,
// with all the inputs of the calculation, so that the log (Lines) can show each step.
// ScheduleFor makes it, Apply writes it to the settings.
//
// Revisions:
//   - 2026-12-30 13:00: initial creation
type Schedule struct {
	blocks     int     // the parameters of the blocks
	head       int     // the parameters of lm_head (it shares wte)
	ratio      float64 // target_param_data_ratio
	perIter    int     // tokens per iteration
	iters      int     // max_iters
	decayIters int     // lr_decay_iters
	width      int     // n_embd
	scale      float64 // sqrt(RefWidth / width)
	baseLR     float64 // learning_rate of the settings, before the scale
	baseMinLR  float64 // min_lr of the settings, before the scale
	lr, minLR  float64 // learning_rate and min_lr of the schedule
	given      Given   // the settings with a given value
	warmup     int     // warmup_iters
	train      int     // the tokens of train.bin; 0 if not known
}

// TokensPerIter gives the number of tokens of one iteration of the settings s:
// gradient_accumulation_steps * batch_size * block_size.
//
// Revisions:
//   - 2026-12-30 13:00: initial creation (from Setup)
func TokensPerIter(s *Options) int {
	return s.gradientAccumulationSteps * s.batchSize * s.blockSize
}

// ScalingParams gives the parameters of cfg that the number of training tokens counts, as
// nanochat (transformer matrices and lm_head): blocks for the tensors of the blocks, head
// for wte (lm_head shares it). wpe and ln_f do not count.
//
// No benchmark: a sum over the NumTensors tensor sizes, one time at the start.
//
// Revisions:
//   - 2026-12-30 13:00: initial creation
func ScalingParams(cfg gpt.Config) (int, int) {
	blocks, head := 0, 0

	for i, n := range gpt.TensorSizes(cfg) {
		switch name := gpt.TensorName(i); {
		case name == TensorWte:
			head = n
		case name == TensorWpe, strings.HasPrefix(name, PrefixFinalN):
		default:
			blocks += n
		}
	}

	return blocks, head
}

// ScheduleFor gives the schedule of the settings s for a model of size cfg and the train
// tokens of train.bin (0 if not known: Lines then does not show the passes). Each of
// max_iters, lr_decay_iters, learning_rate and min_lr keeps a given value; else max_iters
// is target_param_data_ratio * scaling parameters / tokens per iteration (at least 1),
// lr_decay_iters is max_iters, and the learning rates are scaled with sqrt(RefWidth /
// n_embd).
//
// Revisions:
//   - 2026-12-30 13:00: initial creation
//   - 2026-12-30 14:00: the train tokens
func ScheduleFor(s *Options, cfg gpt.Config, train int) Schedule {
	var (
		blocks, head = ScalingParams(cfg)
		p            = Schedule{
			blocks:     blocks,
			head:       head,
			ratio:      s.paramDataRatio,
			perIter:    TokensPerIter(s),
			iters:      s.maxIters,
			decayIters: s.lRDecayIters,
			width:      cfg.NEmbd(),
			scale:      math.Sqrt(float64(RefWidth) / float64(cfg.NEmbd())),
			baseLR:     s.learningRate,
			baseMinLR:  s.minLR,
			lr:         s.learningRate,
			minLR:      s.minLR,
			given:      s.given,
			warmup:     s.warmupIters,
			train:      train,
		}
	)

	if !p.given.Has(GivenIters) {
		p.iters = max(1, p.Tokens()/p.perIter)
	}

	if !p.given.Has(GivenDecay) {
		p.decayIters = p.iters
	}

	if !p.given.Has(GivenRate) {
		p.lr *= p.scale
	}

	if !p.given.Has(GivenMinRate) {
		p.minLR *= p.scale
	}

	return p
}

// Tokens gives the number of training tokens of the ratio: target_param_data_ratio *
// scaling parameters.
//
// Revisions:
//   - 2026-12-30 13:00: initial creation
func (p Schedule) Tokens() int {
	return int(p.ratio * float64(p.blocks+p.head))
}

// Apply writes max_iters, lr_decay_iters, learning_rate and min_lr of the schedule to the
// settings s.
//
// Revisions:
//   - 2026-12-30 13:00: initial creation
func (p Schedule) Apply(s *Options) {
	s.maxIters, s.lRDecayIters = p.iters, p.decayIters
	s.learningRate, s.minLR = p.lr, p.minLR
}

// Lines gives the calculation of the schedule for the log, one step on each line: the
// scaling parameters, max_iters, the passes over train.bin (PassesLine), lr_decay_iters,
// learning_rate, min_lr, the warmup, and the settings that give the same schedule without
// depth (for init_from resume).
//
// Revisions:
//   - 2026-12-30 13:00: initial creation
//   - 2026-12-30 14:00: the passes over train.bin
func (p Schedule) Lines() []string {
	var (
		warmup = Percent * float64(p.warmup) / float64(p.iters)
		decay  = KeyDecayIters + " = " + KeyMaxIters + " = " + Commas(p.decayIters)
		flags  = []string{
			"--" + KeyMaxIters + "=" + strconv.Itoa(p.iters),
			"--" + KeyDecayIters + "=" + strconv.Itoa(p.decayIters),
			"--" + KeyLR + "=" + FloatText(p.lr),
			"--" + KeyMinLR + "=" + FloatText(p.minLR),
		}
	)

	if p.given.Has(GivenDecay) {
		decay = KeyDecayIters + " = " + Commas(p.decayIters) + " from the settings"
	}

	lines := []string{
		fmt.Sprintf("scaling parameters = %s (blocks) + %s (lm_head, shared with wte) = "+
			"%s; wpe and ln_f do not count", Commas(p.blocks), Commas(p.head),
			Commas(p.blocks+p.head)),
		p.ItersLine(),
	}

	if p.train > 0 {
		lines = append(lines, p.PassesLine())
	}

	return append(lines,
		decay,
		p.RateLine(KeyLR, p.baseLR, GivenRate),
		p.RateLine(KeyMinLR, p.baseMinLR, GivenMinRate),
		fmt.Sprintf("warmup_iters = %s (%.0f %% of %s), not from depth", Commas(p.warmup),
			warmup, KeyMaxIters),
		"the same schedule without depth (for init_from resume): "+
			strings.Join(flags, " "),
	)
}

// PassesLine gives the number of passes of the training over train.bin for the log: the
// tokens of max_iters / the train tokens; with more than one pass, the training repeats
// the data (target_param_data_ratio of nanochat assumes new tokens) and it can overfit.
//
// Revisions:
//   - 2026-12-30 14:00: initial creation
func (p Schedule) PassesLine() string {
	var (
		tokens = p.iters * p.perIter
		passes = float64(tokens) / float64(p.train)
		line   = fmt.Sprintf("%s tokens / %s tokens of train.bin = %.1f passes over "+
			"train.bin", Commas(tokens), Commas(p.train), passes)
	)

	if passes > 1 {
		line += "; the training repeats the data, so it can overfit"
	}

	return line
}

// ItersLine gives the calculation of max_iters for the log, with the tokens of the
// training and the tokens for each scaling parameter.
//
// Revisions:
//   - 2026-12-30 13:00: initial creation
func (p Schedule) ItersLine() string {
	var (
		scaling = p.blocks + p.head
		tokens  = p.iters * p.perIter
		each    = float64(tokens) / float64(scaling)
	)

	if p.given.Has(GivenIters) {
		return fmt.Sprintf("%s = %s from the settings: %s x %s tokens per iteration = %s "+
			"tokens, %.2f for each scaling parameter (%s not used)", KeyMaxIters,
			Commas(p.iters), Commas(p.iters), Commas(p.perIter), Commas(tokens), each,
			KeyRatio)
	}

	return fmt.Sprintf("%s = %s %s x %s / %s tokens per iteration = %s / %s = %s (%s "+
		"tokens, %.2f for each scaling parameter)", KeyMaxIters, KeyRatio,
		FloatText(p.ratio), Commas(scaling), Commas(p.perIter), Commas(p.Tokens()),
		Commas(p.perIter), Commas(p.iters), Commas(tokens), each)
}

// RateLine gives the calculation of the learning rate name (learning_rate or min_lr) for
// the log: base, the value of the settings, times sqrt(RefWidth / n_embd), or base alone
// when the group g is given.
//
// Revisions:
//   - 2026-12-30 13:00: initial creation
func (p Schedule) RateLine(name string, base float64, g Given) string {
	if p.given.Has(g) {
		return fmt.Sprintf("%s = %.5g from the settings, not scaled with %s", name, base,
			KeyEmbd)
	}

	return fmt.Sprintf("%s = %.5g x sqrt(%d / %d) = %.5g x %.4f = %.5g", name, base,
		RefWidth, p.width, base, p.scale, base*p.scale)
}

// FloatText gives v as the shortest text that reads back as the same float64, for example
// "0.0010392304845413264" or "12".
//
// Revisions:
//   - 2026-12-30 13:00: initial creation
func FloatText(v float64) string {
	return strconv.FormatFloat(v, 'g', -1, 64)
}
