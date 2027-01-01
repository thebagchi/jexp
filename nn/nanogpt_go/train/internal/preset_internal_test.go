package internal

import (
	"errors"
	"os"
	"path/filepath"
	"reflect"
	"strings"
	"testing"
)

// EnvConfig is the variable with the folder of the config files of nanoGPT (config/) for
// TestPresetFiles; ConfigMode is the mode of the copies of ValueFile.
//
// Revisions:
//   - 2026-12-30 14:41: initial creation
const (
	EnvConfig  = "NANOGPT_CONFIG_DIR"
	ConfigMode = 0o600
)

// TestPreset checks --preset: the settings of train_shakespeare_char, a flag after the
// preset changes a setting of it, the log (CheckCharPreset); the model file of eval_gpt2,
// ErrValue for an unknown preset, and depth with the size of a preset.
//
// Revisions:
//   - 2026-12-30 14:41: initial creation
func TestPreset(t *testing.T) {
	t.Parallel()

	CheckCharPreset(t)

	if s, _, _ := Parse([]string{"--preset=eval_gpt2"}); s.initFrom != "out-gpt2/ckpt.bin" ||
		!s.evalOnly || s.evalIters != PresetEvalIters {
		t.Errorf("eval_gpt2: %+v", s)
	}

	if _, _, err := Parse([]string{"--preset=tiny"}); !errors.Is(err, ErrValue) {
		t.Errorf("unknown preset: %v, want ErrValue", err)
	}

	s, _, _ := Parse([]string{"--preset=train_shakespeare_char", "--depth=4"})
	if err := Validate(&s); !errors.Is(err, ErrValue) {
		t.Errorf("depth with the size of the preset: %v, want ErrValue", err)
	}
}

// TestPresetFiles compares each preset with the config file of nanoGPT of the same name in
// the folder of EnvConfig: the same settings, but for init_from (a model file here, a model
// name there) and the wandb settings. It skips without EnvConfig.
//
// Revisions:
//   - 2026-12-30 14:41: initial creation
//   - 2027-01-01 07:21: reflect.DeepEqual (the options have a function)
func TestPresetFiles(t *testing.T) {
	t.Parallel()

	dir := os.Getenv(EnvConfig)
	if dir == "" {
		t.Skip("set " + EnvConfig + " to the config folder of nanoGPT")
	}

	for _, name := range PresetNames() {
		var (
			path             = ValueFile(t, filepath.Join(dir, name+".py"))
			file, _, fileErr = Parse([]string{path})
			preset, _, err   = Parse([]string{PresetFlag + name})
		)

		if fileErr != nil || err != nil {
			t.Fatalf("%s: %v, %v", name, fileErr, err)
		}

		preset.initFrom, preset.wandbLog = file.initFrom, file.wandbLog
		preset.wandbProject, preset.wandbRunName = file.wandbProject, file.wandbRunName

		if !reflect.DeepEqual(preset, file) {
			t.Errorf("%s:\npreset %+v\nfile   %+v", name, preset, file)
		}
	}
}

// ValueFile gives a copy of the config file path without the lines that are not a value
// (wandb_run_name = 'ft-' + str(time.time()) of finetune_shakespeare.py), in a temporary
// folder.
//
// No benchmark: a test helper.
//
// Revisions:
//   - 2026-12-30 14:41: initial creation
func ValueFile(t *testing.T, path string) string {
	t.Helper()

	raw, err := os.ReadFile(path) //nolint:gosec // the folder of EnvConfig
	if err != nil {
		t.Fatal(err)
	}

	var keep []string

	for line := range strings.SplitSeq(string(raw), "\n") {
		if !strings.Contains(line, "time.time()") {
			keep = append(keep, line)
		}
	}

	var (
		out  = filepath.Join(t.TempDir(), filepath.Base(path))
		text = strings.Join(keep, "\n")
	)

	if err := os.WriteFile(out, []byte(text), ConfigMode); err != nil {
		t.Fatal(err)
	}

	return out
}

// CheckCharPreset checks the settings of train_shakespeare_char, with --max_iters=10 after
// the preset, and the log of the preset.
//
// No benchmark: a test helper.
//
// Revisions:
//   - 2026-12-30 14:41: initial creation
func CheckCharPreset(t *testing.T) {
	t.Helper()

	s, log, err := Parse([]string{"--preset=train_shakespeare_char", "--max_iters=10"})
	if err != nil || s.nLayer != PresetCharLayers || s.blockSize != PresetCharBlock ||
		s.maxIters != 10 || s.lRDecayIters != PresetCharIters ||
		s.beta2 != PresetCharBeta2 {
		t.Errorf("train_shakespeare_char: %v, %+v", err, s)
	}

	if !strings.Contains(strings.Join(log, "\n"), "the preset train_shakespeare_char:\n"+
		"out_dir = out-shakespeare-char") {
		t.Errorf("log %q", log)
	}
}
