package internal

import (
	"bytes"
	"context"
	"errors"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"testing"

	"github.com/thebagchi/jexp/nn/nanogpt_go/internal/must"
)

// EnvRef is the variable with the folder of the reference files of TestReference: the
// files of nanoGPT's prepare.py (shakespeare_char/ and shakespeare/ with train.bin and
// val.bin) and of tools/export.py vocab (vocab/gpt2.bin, gpt4.bin, shakespeare_char.bin).
//
// Revisions:
//   - 2026-12-30 14:41: initial creation
const (
	EnvRef = "NANOGPT_PREPARE_REF"
)

// TestTextLines checks TextLines: "\r\n" and "\r" become "\n", as Python reads a text.
//
// Revisions:
//   - 2026-12-30 14:41: initial creation
func TestTextLines(t *testing.T) {
	t.Parallel()

	for in, want := range map[string]string{
		"a\nb":       "a\nb",
		"a\r\nb\rc":  "a\nb\nc",
		"\r\r\n\n":   "\n\n\n",
		"no newline": "no newline",
	} {
		if got := TextLines(in); got != want {
			t.Errorf("%q: %q, want %q", in, got, want)
		}
	}
}

// TestSplitText checks SplitText: the cut at 90 % of the characters, not of the bytes.
//
// Revisions:
//   - 2026-12-30 14:41: initial creation
func TestSplitText(t *testing.T) {
	t.Parallel()

	var (
		text       = strings.Repeat("é", 9) + "abcdefghijk" // 20 characters, 29 bytes
		train, val = SplitText(text)
	)

	if train != strings.Repeat("é", 9)+"abcdefghi" || val != "jk" {
		t.Errorf("%q | %q", train, val)
	}

	if a, b := SplitText(""); a != "" || b != "" {
		t.Errorf("empty: %q | %q", a, b)
	}
}

// TestCharTokens checks CharTokens: each character one time, in the order of the code
// points.
//
// Revisions:
//   - 2026-12-30 14:41: initial creation
func TestCharTokens(t *testing.T) {
	t.Parallel()

	var (
		got  = CharTokens("bé a\nab")
		want = [][]byte{[]byte("\n"), []byte(" "), []byte("a"), []byte("b"), []byte("é")}
	)

	if !slices.EqualFunc(got, want, bytes.Equal) {
		t.Errorf("%q, want %q", got, want)
	}
}

// TestAppendTokens checks AppendTokens: little-endian uint16, ErrData below 0 and above
// 65535.
//
// Revisions:
//   - 2026-12-30 14:41: initial creation
func TestAppendTokens(t *testing.T) {
	t.Parallel()

	got := must.Get(AppendTokens(nil, []int32{1, 258, 65535})).Of(t)
	if !bytes.Equal(got, []byte{1, 0, 2, 1, 255, 255}) {
		t.Errorf("%v", got)
	}

	for _, id := range []int32{-1, 65536} {
		if _, err := AppendTokens(nil, []int32{id}); !errors.Is(err, ErrData) {
			t.Errorf("%d: %v, want ErrData", id, err)
		}
	}
}

// TestWriteSplits checks WriteSplits with a character encoder: train.bin and val.bin of the
// 90 % cut, and the log.
//
// Revisions:
//   - 2026-12-30 14:41: initial creation
func TestWriteSplits(t *testing.T) {
	t.Parallel()

	var (
		dir    = t.TempDir()
		log    strings.Builder
		o      = NewOptions(DatasetChars).WithLog(&log)
		encode = func(s string) ([]int32, error) {
			ids := make([]int32, 0, len(s))
			for _, r := range s {
				ids = append(ids, r-'a')
			}

			return ids, nil
		}
	)

	if err := WriteSplits(dir, &o, "abcdefghij", encode); err != nil {
		t.Fatal(err)
	}

	var (
		train = must.Get(os.ReadFile(filepath.Join(dir, TrainFile))).Of(t)
		val   = must.Get(os.ReadFile(filepath.Join(dir, ValFile))).Of(t)
	)

	if len(train) != 18 || train[16] != 8 || !bytes.Equal(val, []byte{9, 0}) {
		t.Errorf("train %v, val %v", train, val)
	}

	if !strings.Contains(log.String(), "train has 9 tokens") {
		t.Errorf("log %q", log.String())
	}
}

// TestOptions checks Validate and ParseOptions: a wrong data set, files below 0, threads
// below 1, an argument that is not a flag, the zero Options; the flags give the options.
//
// Revisions:
//   - 2026-12-30 14:41: initial creation
func TestOptions(t *testing.T) {
	t.Parallel()

	for name, args := range map[string][]string{
		"no dataset":   {},
		"wrong":        {"--dataset=tiny"},
		"files":        {"--dataset=openwebtext", "--files=-1"},
		"threads":      {"--dataset=openwebtext", "--threads=0"},
		"argument":     {"--dataset=shakespeare", "extra"},
		"empty folder": {"--dataset=shakespeare", "--data_root="},
	} {
		o, err := ParseOptions(args)
		if err == nil {
			err = Validate(&o)
		}

		if !errors.Is(err, ErrOption) {
			t.Errorf("%s: %v, want ErrOption", name, err)
		}
	}

	var (
		args = []string{
			"--dataset=openwebtext",
			"--files=2",
			"--threads=3",
			"--data_root=d",
			"--vocab_dir=v",
			"--cache=c",
		}
		o    = must.Get(ParseOptions(args)).Of(t)
		want = NewOptions(DatasetOWT).WithFiles(2).WithThreads(3).WithDataRoot("d").
			WithVocabDir("v").WithCache("c")
	)

	if o != want {
		t.Errorf("%+v, want %+v", o, want)
	}

	var zero Options
	if err := Run(context.Background(), zero); !errors.Is(err, ErrOption) {
		t.Errorf("zero Options: %v, want ErrOption", err)
	}
}

// TestReference makes the vocabulary files and the Shakespeare data sets (with the
// downloads) and compares them with the files of Python in the folder of EnvRef. It skips
// without EnvRef.
//
// Revisions:
//   - 2026-12-30 14:41: initial creation
func TestReference(t *testing.T) {
	t.Parallel()

	ref := os.Getenv(EnvRef)
	if ref == "" {
		t.Skip("set " + EnvRef + " to the folder of the reference files")
	}

	var (
		dir   = t.TempDir()
		ctx   = context.Background()
		cache = filepath.Join(dir, "cache")
		vocab = filepath.Join(dir, DefaultVocabDir)
	)

	for _, src := range []Source{SourceGPT2, SourceGPT4} {
		o := NewVocabOptions(src).WithCache(cache).WithLog(nil).
			WithOut(filepath.Join(vocab, string(src)+".bin"))
		must.OK(t, RunVocab(ctx, o))
	}

	for _, ds := range []string{DatasetChars, DatasetShakespeare} {
		o := NewOptions(ds).WithDataRoot(dir).WithVocabDir(vocab).WithCache(cache).
			WithLog(nil)
		must.OK(t, Run(ctx, o))
	}

	for _, name := range []string{
		"vocab/gpt2.bin",
		"vocab/gpt4.bin",
		"vocab/shakespeare_char.bin",
		"shakespeare_char/train.bin",
		"shakespeare_char/val.bin",
		"shakespeare/train.bin",
		"shakespeare/val.bin",
	} {
		var (
			refPath = filepath.Join(ref, name)
			got     = must.Get(os.ReadFile(filepath.Join(dir, name))).Of(t)
			want    = must.Get(os.ReadFile(refPath)).Of(t) //nolint:gosec // EnvRef
		)

		if !bytes.Equal(got, want) {
			t.Errorf("%s: %d bytes, not the %d bytes of the reference", name, len(got),
				len(want))
		}
	}
}

// BenchmarkTextLines measures TextLines on a text with "\r\n" line ends.
//
// Revisions:
//   - 2026-12-30 14:41: initial creation
func BenchmarkTextLines(b *testing.B) {
	text := strings.Repeat("First Citizen:\r\nBefore we proceed any further.\r\n", 1<<12)

	b.SetBytes(int64(len(text)))

	for b.Loop() {
		_ = TextLines(text)
	}
}

// BenchmarkSplitText measures SplitText on 256 KiB of text.
//
// Revisions:
//   - 2026-12-30 14:41: initial creation
func BenchmarkSplitText(b *testing.B) {
	text := strings.Repeat("Before we proceed any further, hear me speak. ", 1<<13)

	b.SetBytes(int64(len(text)))

	for b.Loop() {
		_, _ = SplitText(text)
	}
}

// BenchmarkCharTokens measures CharTokens on 256 KiB of text.
//
// Revisions:
//   - 2026-12-30 14:41: initial creation
func BenchmarkCharTokens(b *testing.B) {
	text := strings.Repeat("Before we proceed any further, hear me speak. ", 1<<13)

	b.SetBytes(int64(len(text)))

	for b.Loop() {
		_ = CharTokens(text)
	}
}

// BenchmarkAppendTokens measures AppendTokens on 64 Ki token ids.
//
// Revisions:
//   - 2026-12-30 14:41: initial creation
func BenchmarkAppendTokens(b *testing.B) {
	var (
		ids = make([]int32, 1<<16)
		dst = make([]byte, 0, TokenBytes*len(ids))
	)

	for i := range ids {
		ids[i] = int32(i)
	}

	b.SetBytes(int64(len(dst)))

	for b.Loop() {
		_ = must.Get(AppendTokens(dst[:0], ids)).Of(b)
	}
}
