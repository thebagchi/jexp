package internal

import (
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"io"
	"os"
	"path/filepath"
	"runtime"
	"slices"
	"strconv"
	"strings"
	"testing"

	"github.com/thebagchi/jexp/nn/nanogpt_go/internal/download"
	"github.com/thebagchi/jexp/nn/nanogpt_go/internal/must"
	"github.com/thebagchi/jexp/nn/nanogpt_go/internal/parquet"
	"github.com/thebagchi/jexp/nn/nanogpt_go/simd/algo"
	"github.com/thebagchi/jexp/nn/nanogpt_go/tokenizer"
)

// The test files of OpenWebText: the Parquet test file of internal/parquet and its texts.
// EnvOWT is the variable with the first file of OpenWebText (train-00000-of-00080.parquet)
// for TestOWTReference; EnvOWTRef has the folder of train.bin and val.bin of
// prepare_by_file.py, EnvGPT2 the path of gpt2.bin.
//
// Revisions:
//   - 2026-12-30 15:01: initial creation
const (
	TestParquet = "../../internal/parquet/testdata/snappy_plain_v2.parquet"
	TestTexts   = "../../internal/parquet/testdata/texts.json"
	EnvOWT      = "NANOGPT_OWT_FILE"
	EnvOWTRef   = "NANOGPT_OWT_REF"
	EnvGPT2     = "NANOGPT_GPT2"
)

// TestState checks LoadState and SaveState: no state, ErrData for a .bin file without a
// state, the text of json.dump(state, f, indent=1) of Python, and the state again.
//
// Revisions:
//   - 2026-12-30 15:01: initial creation
func TestState(t *testing.T) {
	t.Parallel()

	dir := t.TempDir()

	st := must.Get(LoadState(dir)).Of(t)
	if st.Done == nil || len(st.Done) != 0 || st.Tokens.Train != 0 {
		t.Errorf("no state: %+v", st)
	}

	must.OK(t, SaveState(dir, &st))

	if got := must.Get(os.ReadFile(filepath.Join(dir, StateFile))).Of(t); string(got) !=
		"{\n \"done\": [],\n \"tokens\": {\n  \"train\": 0,\n  \"val\": 0\n }\n}" {
		t.Errorf("empty state file %q", got)
	}

	st.Done, st.Tokens = append(st.Done, OWTName(0)), StateTokens{Train: 7, Val: 2}
	must.OK(t, SaveState(dir, &st))

	want := "{\n \"done\": [\n  \"plain_text/train-00000-of-00080.parquet\"\n ],\n" +
		" \"tokens\": {\n  \"train\": 7,\n  \"val\": 2\n }\n}"
	if got := must.Get(os.ReadFile(filepath.Join(dir, StateFile))).Of(t); string(got) != want {
		t.Errorf("state file %q, want %q", got, want)
	}

	if got := must.Get(LoadState(dir)).Of(t); !slices.Equal(got.Done, st.Done) ||
		got.Tokens != st.Tokens {
		t.Errorf("state %+v, want %+v", got, st)
	}

	bare := t.TempDir()
	must.OK(t, os.WriteFile(filepath.Join(bare, ValFile), nil, FileMode))

	if _, err := LoadState(bare); !errors.Is(err, ErrData) {
		t.Errorf("val.bin without a state: %v, want ErrData", err)
	}

	must.OK(t, os.WriteFile(filepath.Join(bare, StateFile), []byte(`{"tokens":{}}`), FileMode))

	if _, err := LoadState(bare); !errors.Is(err, ErrData) {
		t.Errorf("no list of files: %v, want ErrData", err)
	}
}

// TestCutBins checks CutBins: new empty files, a cut to the tokens of the state (and a log
// line), ErrData for a file with fewer tokens.
//
// Revisions:
//   - 2026-12-30 15:01: initial creation
func TestCutBins(t *testing.T) {
	t.Parallel()

	var (
		dir = t.TempDir()
		log strings.Builder
		st  = State{Done: []string{}, Tokens: StateTokens{Train: 0, Val: 0}}
	)

	must.OK(t, CutBins(dir, &st, &log))

	for _, name := range []string{TrainFile, ValFile} {
		if info, err := os.Stat(filepath.Join(dir, name)); err != nil || info.Size() != 0 {
			t.Errorf("%s: %v, %v", name, info, err)
		}
	}

	must.OK(t, os.WriteFile(filepath.Join(dir, TrainFile), []byte("0123456789"), FileMode))

	st.Tokens.Train = 3
	must.OK(t, CutBins(dir, &st, &log))

	if got := must.Get(os.ReadFile(filepath.Join(dir, TrainFile))).Of(t); string(got) !=
		"012345" || !strings.Contains(log.String(), "cut from 10 to 6 bytes") {
		t.Errorf("train.bin %q, log %q", got, log.String())
	}

	st.Tokens.Val = 1
	if err := CutBins(dir, &st, &log); !errors.Is(err, ErrData) {
		t.Errorf("short val.bin: %v, want ErrData", err)
	}
}

// TestTodo checks Todo and OWTName: the files that are not done, in order, and the limit.
//
// Revisions:
//   - 2026-12-30 15:01: initial creation
func TestTodo(t *testing.T) {
	t.Parallel()

	st := State{Done: []string{OWTName(0), OWTName(2)}, Tokens: StateTokens{Train: 0, Val: 0}}

	if got := Todo(&st, 0); len(got) != OWTFiles-2 || got[0] != 1 || got[1] != 3 {
		t.Errorf("all: %v", got)
	}

	if got := Todo(&st, 2); !slices.Equal(got, []int{1, 3}) {
		t.Errorf("2 files: %v", got)
	}

	if got := OWTName(79); got != "plain_text/train-00079-of-00080.parquet" {
		t.Errorf("name %q", got)
	}
}

// TestRemoveDownload checks RemoveDownload: the file, its stamp and the empty folders go,
// the folder of the data set and a folder with another file stay.
//
// Revisions:
//   - 2026-12-30 15:01: initial creation
//   - 2026-12-30 21:10: the stamp file
func TestRemoveDownload(t *testing.T) {
	t.Parallel()

	var (
		dir  = t.TempDir()
		sub  = filepath.Join(dir, DownloadDir, "plain_text")
		path = filepath.Join(sub, "a.parquet")
	)

	must.OK(t, os.MkdirAll(sub, DirMode))
	must.OK(t, os.WriteFile(path, nil, FileMode))
	must.OK(t, os.WriteFile(path+download.StampSuffix, nil, FileMode))
	must.OK(t, RemoveDownload(dir, path))

	if _, err := os.Stat(filepath.Join(dir, DownloadDir)); !errors.Is(err, os.ErrNotExist) {
		t.Errorf("download folder: %v", err)
	}

	if _, err := os.Stat(dir); err != nil {
		t.Errorf("data folder: %v", err)
	}

	must.OK(t, os.MkdirAll(sub, DirMode))
	must.OK(t, os.WriteFile(path, nil, FileMode))
	must.OK(t, os.WriteFile(filepath.Join(sub, "keep"), nil, FileMode))
	must.OK(t, RemoveDownload(dir, path))

	if _, err := os.Stat(filepath.Join(sub, "keep")); err != nil {
		t.Errorf("other file: %v", err)
	}
}

// TestEncodeBatch checks EncodeBatch: an end-of-text token after each document, each
// document in its file, the counts.
//
// Revisions:
//   - 2026-12-30 15:01: initial creation
//   - 2026-12-30 18:32: the kernels (AppendTokens)
func TestEncodeBatch(t *testing.T) {
	t.Parallel()

	var (
		v = must.Get(tokenizer.NewVocab(tokenizer.KindChars, CharTokens("abc"))).Of(t)
		b = NewBatch(3)
	)

	b.texts, b.picks = []string{"ab", "c", "ba"}, []bool{false, true, false}
	must.OK(t, EncodeBatch(algo.AllKernels()[0], v, &b))

	var (
		eot   = []byte{GPT2EndOfText & 0xff, GPT2EndOfText >> 8}
		train = slices.Concat([]byte{0, 0, 1, 0}, eot, []byte{1, 0, 0, 0}, eot)
		val   = slices.Concat([]byte{2, 0}, eot)
	)

	if !bytes.Equal(b.train, train) || !bytes.Equal(b.val, val) || b.docs != 3 ||
		b.bytes != 5 || b.texts != nil {
		t.Errorf("train %v, val %v, %d documents, %d bytes", b.train, b.val, b.docs,
			b.bytes)
	}

	b = NewBatch(1)
	b.texts, b.picks = []string{"x"}, []bool{false}

	if err := EncodeBatch(algo.AllKernels()[0], v, &b); err == nil {
		t.Error("a character that is not in the vocabulary: no error")
	}
}

// TestFileJob checks FileJob.Encode on the Parquet test file against a plain loop over its
// texts: the split of numpy's default_rng([2357, index]) (an index whose split has val
// documents), the order of the parts over 3 goroutines with 2 documents in each, and a
// stopped context.
//
// Revisions:
//   - 2026-12-30 15:01: initial creation
//   - 2026-12-30 18:32: the kernels (AppendTokens)
func TestFileJob(t *testing.T) {
	t.Parallel()

	var (
		texts = TextList(t)
		v     = must.Get(tokenizer.NewVocab(tokenizer.KindChars,
			CharTokens(strings.Join(texts, "")))).Of(t)
		index         = ValIndex(len(texts))
		train, val, c = PlainSplit(t, v, texts, index)
		p             = must.Get(parquet.Open(TestParquet)).Of(t)
		o             = NewOptions(DatasetOWT).WithThreads(3).WithLog(nil)
		got           [2]bytes.Buffer
		j             = FileJob{
			work: WorkOf(&o, v, ""), file: p, index: index, batch: 2, train: &got[0],
			val: &got[1],
		}
	)

	must.Close(t, p)

	counts := must.Get(j.Encode(t.Context())).Of(t)
	if !bytes.Equal(got[0].Bytes(), train) || !bytes.Equal(got[1].Bytes(), val) ||
		counts != c || c.val == 0 {
		t.Errorf("index %d: %d and %d bytes, %+v; want %d and %d bytes, %+v", index,
			got[0].Len(), got[1].Len(), counts, len(train), len(val), c)
	}

	if _, err := j.Encode(must.Canceled(t)); !errors.Is(err, must.ErrStop) {
		t.Errorf("stopped: %v, want ErrStop", err)
	}
}

// WorkOf gives the work of the tests: o, v, the folder dir and the best kernel set.
//
// No benchmark: a test helper.
//
// Revisions:
//   - 2026-12-30 18:32: initial creation
func WorkOf(o *Options, v *tokenizer.Vocab, dir string) OWTWork {
	return OWTWork{opt: o, vocab: v, dir: dir, kernels: algo.AllKernels()[0]}
}

// TextList gives the texts of the Parquet test file.
//
// No benchmark: a test helper.
//
// Revisions:
//   - 2026-12-30 15:01: initial creation
func TextList(tb testing.TB) []string {
	tb.Helper()

	var texts []string

	must.OK(tb, json.Unmarshal(must.Get(os.ReadFile(TestTexts)).Of(tb), &texts))

	return texts
}

// ValIndex gives the first index whose split of n documents has a document in val.bin.
//
// No benchmark: a test helper.
//
// Revisions:
//   - 2026-12-30 15:01: initial creation
func ValIndex(n int) int {
	for index := 0; ; index++ {
		rng := SplitRNG(index)
		for range n {
			if rng.Random() < OWTValPart {
				return index
			}
		}
	}
}

// PlainSplit gives train.bin, val.bin and the counts of the texts of file index, with one
// loop: the reference of FileJob.
//
// No benchmark: a test helper.
//
// Revisions:
//   - 2026-12-30 15:01: initial creation
//   - 2026-12-30 18:32: AppendTokens with the go kernels
func PlainSplit(tb testing.TB, v *tokenizer.Vocab, texts []string, index int) ([]byte,
	[]byte, Counts,
) {
	tb.Helper()

	var (
		rng        = SplitRNG(index)
		k          = algo.GoKernels()
		train, val []byte
		c          Counts
	)

	for _, text := range texts {
		var (
			ids = append(must.Get(v.EncodeOrdinary(text)).Of(tb), GPT2EndOfText)
			n   = int64(len(ids))
		)

		if rng.Random() < OWTValPart {
			val, c.val = must.Get(AppendTokens(k, val, ids)).Of(tb), c.val+n
		} else {
			train, c.train = must.Get(AppendTokens(k, train, ids)).Of(tb), c.train+n
		}

		c.docs, c.bytes = c.docs+1, c.bytes+int64(len(text))
	}

	return train, val, c
}

// TestOWTReference compares the tokens of the first file of OpenWebText (EnvOWT) with the
// start of train.bin and val.bin of prepare_by_file.py (EnvOWTRef), with the vocabulary
// of EnvGPT2. It is skipped when a variable is not set.
//
// Revisions:
//   - 2026-12-30 15:01: initial creation
//   - 2026-12-30 18:32: the kernels (AppendTokens)
func TestOWTReference(t *testing.T) {
	t.Parallel()

	var (
		path = os.Getenv(EnvOWT)
		ref  = os.Getenv(EnvOWTRef)
		gpt2 = os.Getenv(EnvGPT2)
	)

	if path == "" || ref == "" || gpt2 == "" {
		t.Skip(EnvOWT + ", " + EnvOWTRef + " and " + EnvGPT2 + " are not all set")
	}

	var (
		dir = t.TempDir()
		o   = NewOptions(DatasetOWT).WithLog(os.Stdout)
		v   = must.Get(tokenizer.LoadVocab(gpt2)).Of(t)
		c   = must.Get(AppendFile(t.Context(), WorkOf(&o, v, dir), path, 0)).Of(t)
	)

	t.Logf("%+v", c)

	for _, name := range []string{TrainFile, ValFile} {
		var (
			got  = must.Get(os.ReadFile(filepath.Join(dir, name))).Of(t)
			bin  = filepath.Join(ref, name)
			want = make([]byte, len(got))
		)

		f := must.Get(os.Open(bin)).Of(t) //nolint:gosec // the folder of EnvOWTRef
		must.Close(t, f)

		if _, err := io.ReadFull(f, want); err != nil || !bytes.Equal(got, want) {
			t.Errorf("%s: not the start of %s (%v)", name, bin, err)
		}
	}
}

// BenchmarkEncodeBatch measures EncodeBatch on the texts of the Parquet test file, with a
// vocabulary of their characters.
//
// Revisions:
//   - 2026-12-30 15:01: initial creation
//   - 2026-12-30 18:32: the kernels (AppendTokens)
func BenchmarkEncodeBatch(b *testing.B) {
	var (
		texts = TextList(b)
		v     = must.Get(tokenizer.NewVocab(tokenizer.KindChars,
			CharTokens(strings.Join(texts, "")))).Of(b)
		k    = algo.AllKernels()[0]
		size = 0
	)

	for _, text := range texts {
		size += len(text)
	}

	b.SetBytes(int64(size))

	for b.Loop() {
		batch := NewBatch(len(texts))
		batch.texts, batch.picks = texts, make([]bool, len(texts))

		must.OK(b, EncodeBatch(k, v, &batch))
	}
}

// BenchmarkFileJob measures FileJob.Encode on the Parquet test file, or on the file of
// EnvOWT with the vocabulary of EnvGPT2 when both are set, with 1, 2, 4 and all CPUs of
// goroutines of the tokenizer.
//
// Revisions:
//   - 2026-12-30 15:01: initial creation
//   - 2026-12-30 18:31: the numbers of goroutines
//   - 2026-12-30 18:32: the kernels (AppendTokens)
func BenchmarkFileJob(b *testing.B) {
	var (
		path = TestParquet
		v    *tokenizer.Vocab
	)

	if os.Getenv(EnvOWT) != "" && os.Getenv(EnvGPT2) != "" {
		path = os.Getenv(EnvOWT)
		v = must.Get(tokenizer.LoadVocab(os.Getenv(EnvGPT2))).Of(b)
	} else {
		v = must.Get(tokenizer.NewVocab(tokenizer.KindChars,
			CharTokens(strings.Join(TextList(b), "")))).Of(b)
	}

	p := must.Get(parquet.Open(path)).Of(b)
	must.Close(b, p)

	for _, threads := range slices.Compact([]int{1, 2, 4, runtime.NumCPU()}) {
		b.Run("threads="+strconv.Itoa(threads), func(b *testing.B) {
			o := NewOptions(DatasetOWT).WithLog(nil).WithThreads(threads)

			for b.Loop() {
				j := FileJob{
					work: WorkOf(&o, v, ""), file: p, index: 0,
					batch: BatchDocs, train: io.Discard, val: io.Discard,
				}

				c := must.Get(j.Encode(context.Background())).Of(b)
				b.SetBytes(c.bytes)
			}
		})
	}
}
