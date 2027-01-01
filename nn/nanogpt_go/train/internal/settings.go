// The settings of the "train" command: the defaults of train.py,
// then the changes from config files and --key=value arguments, as configurator.py.
//
// A config file is a Python file of nanoGPT, for example config/train_shakespeare_char.py.
// Each line must be empty, a comment, an import, or "name = value" with a simple value:
// True, False, a number, a quoted string, or a product of integers (5 * 8). Other Python
// code gives an error.

package internal

import (
	"errors"
	"fmt"
	"io"
	"os"
	"strconv"
	"strings"

	"github.com/thebagchi/jexp/nn/nanogpt_go/internal/progress"
)

// Default values of the Go settings. The other defaults are in Defaults, as in train.py.
// DefaultDataRoot is the folder of the nanoGPT data sets, from the nanogpt_go folder.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
const (
	DefaultDataRoot = "../nanogpt/data"
)

// DefaultSeed is the seed of torch.manual_seed in train.py.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
const (
	DefaultSeed = 1337
)

// MinFactors is the number of numbers in the smallest product.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
const (
	MinFactors = 2
)

// The defaults of train.py that are not 0 or 1.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
const (
	DefEvalInterval = 2000
	DefEvalIters    = 200
	DefAccumulation = 5 * 8
	DefBatchSize    = 12
	DefBlockSize    = 1024
	DefLayers       = 12
	DefEmbd         = 768
	DefLR           = 6e-4
	DefMaxIters     = 600000
	DefWeightDecay  = 1e-1
	DefBeta1        = 0.9
	DefBeta2        = 0.95
	DefWarmup       = 2000
	DefMinLR        = 6e-5
)

// DefParamDataRatio is the default of target_param_data_ratio, as in nanochat: the number
// of training tokens for each scaling parameter of a model of the setting depth (Chinchilla
// takes 20).
//
// Revisions:
//   - 2026-12-30 13:00: initial creation
const (
	DefParamDataRatio = 12
)

// MaxParamDataRatio is the largest target_param_data_ratio: with it, the number of
// training tokens stays far below the largest int.
//
// Revisions:
//   - 2026-12-30 13:00: initial creation
const (
	MaxParamDataRatio = 1e6
)

// ErrSyntax is the error for an argument or a config line that is not correct.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
var (
	ErrSyntax = errors.New("bad syntax")
)

// ErrUnknownKey is the error for a name that is not a setting.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
var (
	ErrUnknownKey = errors.New("unknown config key")
)

// ErrType is the error for a value of the wrong type.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
var (
	ErrType = errors.New("wrong type")
)

// ErrValue is the error for a value that is not in the permitted range.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
var (
	ErrValue = errors.New("bad value")
)

// Options are the settings of train.py, with the same names in lower case and with
// underscores (OutDir is out_dir), and seven Go settings: data_root, seed, eval_exact,
// bos_bestfit, n_params, depth and target_param_data_ratio. given tells which groups of
// settings have a value from a config file, an argument or an Options method (GivenOf):
// n_params or depth with n_layer is an error, and depth calculates max_iters and the learning
// rate only if they are not given.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
//   - 2026-12-18 17:32: Add the exact evaluation and the encode command
//   - 2026-12-30 11:00: n_params and sizeSet
//   - 2026-12-30 12:00: depth
//   - 2026-12-30 13:00: target_param_data_ratio; given in place of sizeSet
//   - 2026-12-31 17:55: bos_bestfit
//   - 2027-01-01 00:10: the writer of the log (log)
//   - 2027-01-01 07:21: the progress values (prog)
//   - 2027-01-01 08:01: the vocabulary file (vocab)
type Options struct {
	outDir                    string
	evalInterval              int
	logInterval               int
	evalIters                 int
	evalOnly                  bool
	alwaysSaveCheckpoint      bool
	initFrom                  string
	wandbLog                  bool
	wandbProject              string
	wandbRunName              string
	dataset                   string
	gradientAccumulationSteps int
	batchSize                 int
	blockSize                 int
	nLayer                    int
	nHead                     int
	nEmbd                     int
	dropout                   float64
	bias                      bool
	learningRate              float64
	maxIters                  int
	weightDecay               float64
	beta1                     float64
	beta2                     float64
	gradClip                  float64
	decayLR                   bool
	warmupIters               int
	lRDecayIters              int
	minLR                     float64
	backend                   string
	device                    string
	dtype                     string
	compile                   bool
	dataRoot                  string
	vocab                     string
	seed                      int
	evalExact                 bool
	bosBestfit                bool
	nParams                   Count
	depth                     int
	paramDataRatio            float64
	given                     Given
	log                       io.Writer
	prog                      progress.Func
}

// Given is a set of groups of settings that have a value from a config file, an argument
// or an Options method: GivenSize (n_layer, n_head, n_embd), GivenIters (max_iters),
// GivenDecay (lr_decay_iters), GivenRate (learning_rate), GivenMinRate (min_lr) and
// GivenRatio (target_param_data_ratio).
//
// Revisions:
//   - 2026-12-30 13:00: initial creation (from sizeSet)
type Given uint8

// The groups of Given, one bit each.
//
// Revisions:
//   - 2026-12-30 13:00: initial creation
const (
	GivenSize Given = 1 << iota
	GivenIters
	GivenDecay
	GivenRate
	GivenMinRate
	GivenRatio
)

// Has tells if the set g has the group x.
//
// Revisions:
//   - 2026-12-30 13:00: initial creation
func (g Given) Has(x Given) bool {
	return g&x != 0
}

// KeyLayer, KeyHead and KeyEmbd are the names of the settings of the model size; KeyParams
// and KeyDepth the names of the two settings that give the size in place of them; KeyRatio,
// KeyMaxIters, KeyDecayIters, KeyLR and KeyMinLR the names of the settings of the schedule
// that depth calculates.
//
// Revisions:
//   - 2026-12-30 11:00: initial creation
//   - 2026-12-30 12:00: KeyParams, KeyDepth
//   - 2026-12-30 13:00: KeyRatio and the keys of the schedule
const (
	KeyLayer      = "n_layer"
	KeyHead       = "n_head"
	KeyEmbd       = "n_embd"
	KeyParams     = "n_params"
	KeyDepth      = "depth"
	KeyRatio      = "target_param_data_ratio"
	KeyMaxIters   = "max_iters"
	KeyDecayIters = "lr_decay_iters"
	KeyLR         = "learning_rate"
	KeyMinLR      = "min_lr"
)

// The names of the other settings that more than one place uses (Fields, Validate and the
// presets).
//
// Revisions:
//   - 2026-12-30 14:41: initial creation
const (
	KeyOutDir       = "out_dir"
	KeyEvalInterval = "eval_interval"
	KeyEvalIters    = "eval_iters"
	KeyLogInterval  = "log_interval"
	KeySaveAlways   = "always_save_checkpoint"
	KeyDataset      = "dataset"
	KeyAccum        = "gradient_accumulation_steps"
	KeyBatch        = "batch_size"
	KeyBlock        = "block_size"
	KeyInitFrom     = "init_from"
	KeyEvalOnly     = "eval_only"
	KeyDropout      = "dropout"
	KeyBeta2        = "beta2"
	KeyWarmup       = "warmup_iters"
	KeyDecayLR      = "decay_lr"
	KeyWeightDecay  = "weight_decay"
)

// Field is the name of a setting and a pointer to its value (*int, *float64, *bool or
// *string).
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
type Field struct {
	name string
	ptr  any
}

// Defaults gives the defaults of train.py. device, dtype and compile have the values
// that agree with nanogpt_go: cpu, float32 and False.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
//   - 2026-12-18 17:32: Add the exact evaluation and the encode command
//   - 2026-12-31 17:55: bos_bestfit
//   - 2027-01-01 00:10: the log on standard output
//   - 2027-01-01 07:21: no progress values
//   - 2027-01-01 08:01: vocab
func Defaults() Options {
	return Options{
		outDir:                    "out",
		evalInterval:              DefEvalInterval,
		logInterval:               1,
		evalIters:                 DefEvalIters,
		evalOnly:                  false,
		alwaysSaveCheckpoint:      true,
		initFrom:                  "scratch",
		wandbLog:                  false,
		wandbProject:              "owt",
		wandbRunName:              "gpt2",
		dataset:                   "openwebtext",
		gradientAccumulationSteps: DefAccumulation,
		batchSize:                 DefBatchSize,
		blockSize:                 DefBlockSize,
		nLayer:                    DefLayers,
		nHead:                     DefLayers,
		nEmbd:                     DefEmbd,
		dropout:                   0,
		bias:                      false,
		learningRate:              DefLR,
		maxIters:                  DefMaxIters,
		weightDecay:               DefWeightDecay,
		beta1:                     DefBeta1,
		beta2:                     DefBeta2,
		gradClip:                  1,
		decayLR:                   true,
		warmupIters:               DefWarmup,
		lRDecayIters:              DefMaxIters,
		minLR:                     DefMinLR,
		backend:                   "nccl",
		device:                    "cpu",
		dtype:                     "float32",
		compile:                   false,
		dataRoot:                  DefaultDataRoot,
		vocab:                     "",
		seed:                      DefaultSeed,
		evalExact:                 false,
		bosBestfit:                false,
		nParams:                   0,
		depth:                     0,
		paramDataRatio:            DefParamDataRatio,
		given:                     0,
		log:                       os.Stdout,
		prog:                      nil,
	}
}

// Parse applies the arguments to the defaults, in order: --preset=NAME applies a preset
// (ApplyPreset), another argument with "=" is --key=value, another argument is a config
// file. It returns the settings and the messages of configurator.py (the config files, the
// presets and each override). Run checks the ranges.
//
// No benchmark: it reads the settings one time, at the start.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
//   - 2026-12-19 21:41: a benchmark for each function, convention check
//   - 2026-12-30 14:41: --preset=NAME
func Parse(args []string) (Options, []string, error) {
	s := Defaults()

	var log []string

	for _, arg := range args {
		if preset, ok := strings.CutPrefix(arg, PresetFlag); ok {
			lines, err := ApplyPreset(&s, preset)
			log = append(log, lines...)

			if err != nil {
				return s, log, err
			}

			continue
		}

		key, val, isPair := strings.Cut(arg, "=")
		if !isPair {
			lines, err := ApplyFile(&s, arg)
			log = append(log, lines...)

			if err != nil {
				return s, log, err
			}

			continue
		}

		name, ok := strings.CutPrefix(key, "--")
		if !ok {
			return s, log, fmt.Errorf("%w: %q: use --key=value", ErrSyntax, arg)
		}

		v, isLiteral := Literal(val)
		if !isLiteral {
			v = val // as configurator.py: a value that is not a literal is a string
		}

		if err := Set(&s, name, v); err != nil {
			return s, log, err
		}

		log = append(log, fmt.Sprintf("Overriding: %s = %s", name, PyString(v)))
	}

	return s, log, nil
}

// Notes gives a message for each setting that nanogpt_go does not use.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func Notes(s *Options) []string {
	var notes []string

	if s.dropout != 0 {
		notes = append(
			notes,
			fmt.Sprintf("dropout = %v is not used: nanogpt_go has no dropout",
				s.dropout),
		)
	}

	if s.wandbLog {
		notes = append(notes, "wandb_log is not used: nanogpt_go has no wandb")
	}

	if s.device != "cpu" {
		notes = append(
			notes,
			fmt.Sprintf("device = %s is not used: nanogpt_go uses the CPU",
				s.device),
		)
	}

	if s.dtype != "float32" {
		notes = append(
			notes,
			fmt.Sprintf("dtype = %s is not used: nanogpt_go uses float32",
				s.dtype),
		)
	}

	if s.compile {
		notes = append(notes, "compile is not used")
	}

	return notes
}

// Fields gives the name and a pointer of each setting.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
//   - 2026-12-18 17:32: Add the exact evaluation and the encode command
//   - 2026-12-30 11:00: n_params
//   - 2026-12-30 12:00: depth
//   - 2026-12-31 17:55: bos_bestfit
//   - 2027-01-01 08:01: vocab
func Fields(s *Options) []Field {
	return []Field{
		{KeyOutDir, &s.outDir},
		{KeyEvalInterval, &s.evalInterval},
		{KeyLogInterval, &s.logInterval},
		{KeyEvalIters, &s.evalIters},
		{KeyEvalOnly, &s.evalOnly},
		{KeySaveAlways, &s.alwaysSaveCheckpoint},
		{KeyInitFrom, &s.initFrom},
		{"wandb_log", &s.wandbLog},
		{"wandb_project", &s.wandbProject},
		{"wandb_run_name", &s.wandbRunName},
		{KeyDataset, &s.dataset},
		{KeyAccum, &s.gradientAccumulationSteps},
		{KeyBatch, &s.batchSize},
		{KeyBlock, &s.blockSize},
		{KeyLayer, &s.nLayer},
		{KeyHead, &s.nHead},
		{KeyEmbd, &s.nEmbd},
		{KeyDropout, &s.dropout},
		{"bias", &s.bias},
		{KeyLR, &s.learningRate},
		{KeyMaxIters, &s.maxIters},
		{KeyWeightDecay, &s.weightDecay},
		{"beta1", &s.beta1},
		{KeyBeta2, &s.beta2},
		{"grad_clip", &s.gradClip},
		{KeyDecayLR, &s.decayLR},
		{KeyWarmup, &s.warmupIters},
		{KeyDecayIters, &s.lRDecayIters},
		{KeyMinLR, &s.minLR},
		{"backend", &s.backend},
		{"device", &s.device},
		{"dtype", &s.dtype},
		{"compile", &s.compile},
		{"data_root", &s.dataRoot},
		{"vocab", &s.vocab},
		{"seed", &s.seed},
		{"eval_exact", &s.evalExact},
		{"bos_bestfit", &s.bosBestfit},
		{KeyParams, &s.nParams},
		{KeyDepth, &s.depth},
		{KeyRatio, &s.paramDataRatio},
	}
}

// Set gives a value to the setting name. The type of the value must be the type of the
// setting; an integer is also a correct value for a float setting. It adds the group of
// name (GivenOf) to the given groups.
//
// No benchmark: it reads the settings one time, at the start.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
//   - 2026-12-19 21:41: a benchmark for each function, convention check
//   - 2026-12-30 11:00: sizeSet
//   - 2026-12-30 13:00: given (GivenOf) in place of sizeSet
func Set(s *Options, name string, v any) error {
	for _, f := range Fields(s) {
		if f.name != name {
			continue
		}

		if !Assign(f.ptr, v) {
			return fmt.Errorf("%w: %s = %v", ErrType, name, v)
		}

		s.given |= GivenOf(name)

		return nil
	}

	return fmt.Errorf("%w: %s", ErrUnknownKey, name)
}

// GivenOf gives the group of Given of the setting name; 0 for a setting outside the groups.
//
// Revisions:
//   - 2026-12-30 13:00: initial creation
func GivenOf(name string) Given {
	switch name {
	case KeyLayer, KeyHead, KeyEmbd:
		return GivenSize
	case KeyMaxIters:
		return GivenIters
	case KeyDecayIters:
		return GivenDecay
	case KeyLR:
		return GivenRate
	case KeyMinLR:
		return GivenMinRate
	case KeyRatio:
		return GivenRatio
	}

	return 0
}

// Assign puts v into the setting that ptr points to. It returns false if the type of v
// is not correct for the setting (for a Count: CountOf).
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
//   - 2026-12-30 11:00: Count (n_params)
func Assign(ptr, v any) bool {
	ok := false

	switch p := ptr.(type) {
	case *int:
		*p, ok = v.(int)
	case *bool:
		*p, ok = v.(bool)
	case *string:
		*p, ok = v.(string)
	case *float64:
		if n, isInt := v.(int); isInt {
			v = float64(n)
		}

		*p, ok = v.(float64)
	case *Count:
		*p, ok = CountOf(v)
	}

	return ok
}

// ApplyFile applies a config file. It returns the messages: the name and the text of
// the file, as configurator.py prints them.
//
// No benchmark: it reads the settings one time, at the start.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
//   - 2026-12-19 21:41: a benchmark for each function, convention check
func ApplyFile(s *Options, path string) ([]string, error) {
	if strings.HasPrefix(path, "--") {
		return nil, fmt.Errorf("%w: %q: use --key=value", ErrSyntax, path)
	}

	raw, err := os.ReadFile(path)
	if err != nil {
		return nil, fmt.Errorf("read the config: %w", err)
	}

	log := []string{"Overriding config with " + path + ":", string(raw)}

	for n, line := range strings.Split(string(raw), "\n") {
		code := strings.TrimSpace(StripComment(line))
		if code == "" || strings.HasPrefix(code, "import ") ||
			strings.HasPrefix(code, "from ") {
			continue
		}

		name, val, isPair := strings.Cut(code, "=")

		v, isLiteral := Literal(strings.TrimSpace(val))
		if !isPair || !isLiteral {
			return log, fmt.Errorf("%w: %s:%d: %s", ErrSyntax, path, n+1, code)
		}

		if err := Set(s, strings.TrimSpace(name), v); err != nil {
			return log, fmt.Errorf("%s:%d: %w", path, n+1, err)
		}
	}

	return log, nil
}

// Validate checks the ranges of the settings, target_param_data_ratio (ValidateRatio), and
// n_params and depth (ValidateSize).
//
// No benchmark: it reads the settings one time, at the start.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
//   - 2026-12-19 21:41: a benchmark for each function, convention check
//   - 2026-12-30 11:00: n_params
//   - 2026-12-30 12:00: depth
//   - 2026-12-30 13:00: target_param_data_ratio
func Validate(s *Options) error {
	positive := []Field{
		{KeyEvalInterval, &s.evalInterval},
		{KeyLogInterval, &s.logInterval},
		{KeyEvalIters, &s.evalIters},
		{KeyAccum, &s.gradientAccumulationSteps},
		{KeyBatch, &s.batchSize},
		{KeyBlock, &s.blockSize},
		{KeyLayer, &s.nLayer},
		{KeyHead, &s.nHead},
		{KeyEmbd, &s.nEmbd},
	}

	for _, f := range positive {
		if v, ok := f.ptr.(*int); ok && *v < 1 {
			return fmt.Errorf(
				"%w: %s = %d; it must be 1 or more",
				ErrValue,
				f.name,
				*v,
			)
		}
	}

	switch {
	case s.nEmbd%s.nHead != 0:
		return fmt.Errorf(
			"%w: n_embd %d is not a multiple of n_head %d",
			ErrValue,
			s.nEmbd,
			s.nHead,
		)
	case s.maxIters < 0 || s.warmupIters < 0 || s.lRDecayIters < 0 || s.seed < 0:
		return fmt.Errorf(
			"%w: max_iters, warmup_iters, lr_decay_iters and seed must be 0 "+
				"or more",
			ErrValue,
		)
	}

	if err := ValidateRatio(s); err != nil {
		return err
	}

	return ValidateSize(s)
}

// ValidateRatio checks target_param_data_ratio: more than 0, at most MaxParamDataRatio,
// and only with depth.
//
// Revisions:
//   - 2026-12-30 13:00: initial creation
func ValidateRatio(s *Options) error {
	switch {
	case !(s.paramDataRatio > 0 && s.paramDataRatio <= MaxParamDataRatio):
		return fmt.Errorf("%w: %s = %v; it must be more than 0 and at most %v", ErrValue,
			KeyRatio, s.paramDataRatio, MaxParamDataRatio)
	case s.given.Has(GivenRatio) && s.depth == 0:
		return fmt.Errorf("%w: %s is for depth; give depth too", ErrValue, KeyRatio)
	}

	return nil
}

// ValidateSize checks n_params and depth: depth 0 or more, not both, not with n_layer,
// n_head or n_embd, and only for a new model (init_from scratch).
//
// Revisions:
//   - 2026-12-30 11:00: initial creation (ValidateParams)
//   - 2026-12-30 12:00: depth (ValidateSize)
func ValidateSize(s *Options) error {
	name := s.SizeName()

	switch {
	case s.depth < 0:
		return fmt.Errorf("%w: depth = %d; it must be 0 (not set) or more", ErrValue,
			s.depth)
	case s.depth > 0 && s.nParams > 0:
		return fmt.Errorf("%w: n_params with depth; give one of them", ErrValue)
	case s.depth == 0 && s.nParams == 0:
		return nil
	case s.given.Has(GivenSize):
		return fmt.Errorf("%w: %s with n_layer, n_head or n_embd; give one of them",
			ErrValue, name)
	case s.initFrom != InitScratch:
		return fmt.Errorf("%w: %s is for a new model; init_from %s takes the size of its "+
			"model", ErrValue, name, s.initFrom)
	}

	return nil
}

// SizeName gives the setting that gives the size of a new model: n_params, depth, or
// "n_layer or n_embd".
//
// Revisions:
//   - 2026-12-30 12:00: initial creation
func (o Options) SizeName() string {
	switch {
	case o.nParams > 0:
		return KeyParams
	case o.depth > 0:
		return KeyDepth
	}

	return KeyLayer + " or " + KeyEmbd
}

// Literal reads a simple Python value: True, False, a quoted string, an integer, a float
// or a product of integers. It returns false for other text.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func Literal(text string) (any, bool) {
	switch {
	case text == "True":
		return true, true
	case text == "False":
		return false, true
	case len(text) >= 2 && (text[0] == '\'' || text[0] == '"') && text[len(text)-1] == text[0]:
		return text[1 : len(text)-1], true
	}

	if n, err := strconv.ParseInt(text, 10, 0); err == nil {
		return int(n), true
	}

	if f, err := strconv.ParseFloat(text, 64); err == nil {
		return f, true
	}

	return Product(text)
}

// Product reads a product of integers, for example "5 * 8".
//
// No benchmark: it reads the settings one time, at the start.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
//   - 2026-12-19 21:41: a benchmark for each function, convention check
func Product(text string) (any, bool) {
	parts := strings.Split(text, "*")
	if len(parts) < MinFactors {
		return nil, false
	}

	result := 1

	for _, p := range parts {
		n, err := strconv.Atoi(strings.TrimSpace(p))
		if err != nil {
			return nil, false
		}

		result *= n
	}

	return result, true
}

// StripComment removes a "#" comment that is not in a quoted string.
//
// No benchmark: it reads the settings one time, at the start.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
//   - 2026-12-19 21:41: a benchmark for each function, convention check
func StripComment(line string) string {
	var quote rune

	for i, r := range line {
		switch {
		case quote != 0:
			if r == quote {
				quote = 0
			}
		case r == '\'' || r == '"':
			quote = r
		case r == '#':
			return line[:i]
		}
	}

	return line
}

// PyString writes a value as str() in Python: True and False for the bool values.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func PyString(v any) string {
	if b, ok := v.(bool); ok {
		if b {
			return "True"
		}

		return "False"
	}

	return fmt.Sprint(v)
}
