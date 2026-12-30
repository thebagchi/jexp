package internal

// The presets of the train command: the settings of the config files of nanoGPT
// (config/*.py), in Go, so that the training needs no nanoGPT folder. --preset=NAME applies
// the settings at its place in the arguments, as a config file. The wandb settings are
// left out (nanogpt_go has no wandb). init_from of nanoGPT names a GPT-2 model that
// PyTorch downloads; here it is the model file out-<model>/ckpt.bin, which the command
// "weights" writes.

import (
	"fmt"
	"slices"
	"strings"
)

// PresetFlag is the argument of a preset; the names of the presets are those of the config
// files of nanoGPT.
//
// Revisions:
//   - 2026-12-30 14:41: initial creation
const (
	PresetFlag            = "--preset="
	PresetShakespeareChar = "train_shakespeare_char"
	PresetGPT2            = "train_gpt2"
	PresetFinetune        = "finetune_shakespeare"
	PresetEvalGPT2        = "eval_gpt2"
	PresetEvalMedium      = "eval_gpt2_medium"
	PresetEvalLarge       = "eval_gpt2_large"
	PresetEvalXL          = "eval_gpt2_xl"
)

// The values of the presets that are not 0 or 1, as in the config files.
//
// Revisions:
//   - 2026-12-30 14:41: initial creation
const (
	PresetEvalBatch   = 8
	PresetEvalIters   = 500
	PresetCharEval    = 250
	PresetCharBatch   = 64
	PresetCharBlock   = 256
	PresetCharLayers  = 6
	PresetCharEmbd    = 384
	PresetCharDropout = 0.2
	PresetCharLR      = 1e-3
	PresetCharIters   = 5000
	PresetCharMinLR   = 1e-4
	PresetCharBeta2   = 0.99
	PresetCharWarmup  = 100
	PresetLogInterval = 10
	PresetGPT2Eval    = 1000
	PresetFineEval    = 5
	PresetFineIters   = 40
	PresetFineAccum   = 32
	PresetFineMax     = 20
	PresetFineLR      = 3e-5
)

// Setting is one setting of a preset: the name and the value, as in a config file.
//
// Revisions:
//   - 2026-12-30 14:41: initial creation
type Setting struct {
	name  string
	value any
}

// Presets gives the settings of each preset.
//
// Revisions:
//   - 2026-12-30 14:41: initial creation
func Presets() map[string][]Setting {
	return map[string][]Setting{
		PresetShakespeareChar: ShakespeareCharPreset(),
		PresetGPT2:            GPT2Preset(),
		PresetFinetune:        FinetunePreset(),
		PresetEvalGPT2:        EvalPreset("gpt2"),
		PresetEvalMedium:      EvalPreset("gpt2-medium"),
		PresetEvalLarge:       EvalPreset("gpt2-large"),
		PresetEvalXL:          EvalPreset("gpt2-xl"),
	}
}

// ShakespeareCharPreset gives the settings of config/train_shakespeare_char.py.
//
// Revisions:
//   - 2026-12-30 14:41: initial creation
func ShakespeareCharPreset() []Setting {
	return []Setting{
		{KeyOutDir, "out-shakespeare-char"},
		{KeyEvalInterval, PresetCharEval},
		{KeyEvalIters, DefEvalIters},
		{KeyLogInterval, PresetLogInterval},
		{KeySaveAlways, false},
		{KeyDataset, "shakespeare_char"},
		{KeyAccum, 1},
		{KeyBatch, PresetCharBatch},
		{KeyBlock, PresetCharBlock},
		{KeyLayer, PresetCharLayers},
		{KeyHead, PresetCharLayers},
		{KeyEmbd, PresetCharEmbd},
		{KeyDropout, PresetCharDropout},
		{KeyLR, PresetCharLR},
		{KeyMaxIters, PresetCharIters},
		{KeyDecayIters, PresetCharIters},
		{KeyMinLR, PresetCharMinLR},
		{KeyBeta2, PresetCharBeta2},
		{KeyWarmup, PresetCharWarmup},
	}
}

// GPT2Preset gives the settings of config/train_gpt2.py.
//
// Revisions:
//   - 2026-12-30 14:41: initial creation
func GPT2Preset() []Setting {
	return []Setting{
		{KeyBatch, DefBatchSize},
		{KeyBlock, DefBlockSize},
		{KeyAccum, DefAccumulation},
		{KeyMaxIters, DefMaxIters},
		{KeyDecayIters, DefMaxIters},
		{KeyEvalInterval, PresetGPT2Eval},
		{KeyEvalIters, DefEvalIters},
		{KeyLogInterval, PresetLogInterval},
		{KeyWeightDecay, DefWeightDecay},
	}
}

// FinetunePreset gives the settings of config/finetune_shakespeare.py, from the model file
// of GPT-2 XL.
//
// Revisions:
//   - 2026-12-30 14:41: initial creation
func FinetunePreset() []Setting {
	return []Setting{
		{KeyOutDir, "out-shakespeare"},
		{KeyEvalInterval, PresetFineEval},
		{KeyEvalIters, PresetFineIters},
		{KeyDataset, "shakespeare"},
		{KeyInitFrom, PresetModel("gpt2-xl")},
		{KeySaveAlways, false},
		{KeyBatch, 1},
		{KeyAccum, PresetFineAccum},
		{KeyMaxIters, PresetFineMax},
		{KeyLR, PresetFineLR},
		{KeyDecayLR, false},
	}
}

// EvalPreset gives the settings of config/eval_<model>.py: the loss of the model file of
// the GPT-2 model, with 500 batches of 8 on each split.
//
// Revisions:
//   - 2026-12-30 14:41: initial creation
func EvalPreset(model string) []Setting {
	return []Setting{
		{KeyBatch, PresetEvalBatch},
		{KeyEvalIters, PresetEvalIters},
		{KeyEvalOnly, true},
		{KeyInitFrom, PresetModel(model)},
	}
}

// PresetModel gives the model file of a GPT-2 model of the presets: out-<model>/ckpt.bin.
//
// Revisions:
//   - 2026-12-30 14:41: initial creation
func PresetModel(model string) string {
	return "out-" + model + "/ckpt.bin"
}

// PresetNames gives the names of the presets, sorted.
//
// No benchmark: seven names, for an error message.
//
// Revisions:
//   - 2026-12-30 14:41: initial creation
func PresetNames() []string {
	var (
		presets = Presets()
		names   = make([]string, 0, len(presets))
	)

	for name := range presets {
		names = append(names, name)
	}

	slices.Sort(names)

	return names
}

// ApplyPreset applies the settings of the preset name to s, in order. It returns the
// messages: the name of the preset and each setting, as configurator.py prints a config
// file.
//
// No benchmark: at most 19 settings, one time at the start.
//
// Revisions:
//   - 2026-12-30 14:41: initial creation
func ApplyPreset(s *Options, name string) ([]string, error) {
	settings, ok := Presets()[name]
	if !ok {
		return nil, fmt.Errorf("%w: preset %q; it must be one of %s", ErrValue, name,
			strings.Join(PresetNames(), ", "))
	}

	log := []string{"Overriding config with the preset " + name + ":"}

	for _, set := range settings {
		if err := Set(s, set.name, set.value); err != nil {
			return log, fmt.Errorf("preset %s: %w", name, err)
		}

		log = append(log, fmt.Sprintf("%s = %s", set.name, PyString(set.value)))
	}

	return log, nil
}
