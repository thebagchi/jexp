package internal

import (
	"errors"
	"os"
	"path/filepath"
	"reflect"
	"testing"
)

// TestOptions sets the same values with the methods and with the arguments: the results must
// be the same.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
//   - 2026-12-28 03:00: ctx_size
//   - 2026-12-28 05:00: ctx_shift
func TestOptions(t *testing.T) {
	t.Parallel()

	file := filepath.Join(t.TempDir(), "prompt.txt")
	if err := os.WriteFile(file, []byte("from a file"), 0o600); err != nil {
		t.Fatal(err)
	}

	cases := []struct {
		opt  Options
		args []string
	}{
		{NewOptions(filepath.Join("out", ModelFile)), nil},
		{NewOptions(filepath.Join("a", ModelFile)), []string{"--out_dir=a"}},
		{NewOptions("m").WithPrompt("Hi").WithVocab("v.bin").WithSamples(1, 2), []string{
			"--init_from=m", "--start=Hi", "--vocab=v.bin", "--num_samples=1",
			"--max_new_tokens=2",
		}},
		{NewOptions("m.bin").WithPromptIDs(1, 2).WithTemperature(0.5), []string{
			"--init_from=m.bin", "--start_ids=1, 2", "--temperature=0.5",
		}},
		{NewOptions("m.bin").WithPrompt("from a file").WithTopK(3).WithSeed(4), []string{
			"--init_from=m.bin", "--start=FILE:" + file, "--top_k=3", "--seed=4",
		}},
		{NewOptions("m.bin").WithContext(256).WithShift(true), []string{
			"--init_from=m.bin", "--ctx_size=256", "--ctx_shift",
		}},
	}

	for i, c := range cases {
		want, err := ParseOptions(c.args)
		if err != nil {
			t.Fatal(err)
		}

		if !reflect.DeepEqual(c.opt, want) {
			t.Errorf("case %d:\ngot  %+v\nwant %+v", i, c.opt, want)
		}
	}
}

// TestValidate gives values that Validate must refuse.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
//   - 2026-12-28 03:00: ctx_size
func TestValidate(t *testing.T) {
	t.Parallel()

	for i, opt := range []Options{
		NewOptions("m.bin").WithTemperature(0),
		NewOptions("m.bin").WithSamples(-1, 1),
		NewOptions("m.bin").WithSamples(1, -1),
		NewOptions("m.bin").WithTopK(-1),
		NewOptions("m.bin").WithContext(-1),
	} {
		if err := Validate(&opt); !errors.Is(err, ErrOption) {
			t.Errorf("case %d: got %v, want %v", i, err, ErrOption)
		}
	}
}
