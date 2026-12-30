package parquet

import (
	"context"
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"errors"
	"os"
	"path/filepath"
	"slices"
	"strconv"
	"testing"
	"time"

	"github.com/thebagchi/jexp/nn/nanogpt_go/internal/must"
)

// TestDir is the folder of the test files of tools/parquet_testdata.py; TestColumn is the
// column of the texts.
//
// Revisions:
//   - 2026-12-30 14:50: initial creation
const (
	TestDir    = "testdata"
	TestColumn = "text"
)

// ErrStopTest is the error of the fn of CheckStops.
//
// Revisions:
//   - 2026-12-30 14:50: initial creation
var (
	ErrStopTest = errors.New("stop")
)

// FileNames gives the test files with the texts of texts.json, one for each codec,
// dictionary on and off, data page v1 and v2, REQUIRED and OPTIONAL.
//
// No benchmark: a list of names.
//
// Revisions:
//   - 2026-12-30 14:50: initial creation
func FileNames() []string {
	return []string{
		"none_plain_v1",
		"snappy_dict_v1",
		"snappy_plain_v2",
		"gzip_dict_v2",
		"gzip_plain_v1",
		"snappy_dict_v2",
		"two_columns",
	}
}

// EnvParquet is the environment variable with the path of the first OpenWebText file
// (Skylion007/openwebtext, plain_text/train-00000-of-00080.parquet) for TestRealFile; the
// Real values are those of pyarrow (python tools/parquet_testdata.py --reference FILE).
//
// Revisions:
//   - 2026-12-30 14:50: initial creation
const (
	EnvParquet = "NANOGPT_PARQUET"
	RealRows   = 100173
	RealSum    = "4b5aa0b4377dbbf041d5664fd93af9f7fe2e79c071691da93a8917d248d46878"
	RealFirst  = "5518 9afd10fde249643544e7464acd5010eb48f9cc311abbe890c356110ac5208661"
	RealLast   = "21331 59ac3a08302b5ef0608c0a8550eb937c95dfb8616a82dae2bf9c4137af0b803e"
)

// LoadTexts gives the texts of texts.json.
//
// No benchmark: a test helper.
//
// Revisions:
//   - 2026-12-30 14:50: initial creation
func LoadTexts(tb testing.TB) []string {
	tb.Helper()

	var texts []string

	raw := must.Get(os.ReadFile(filepath.Join(TestDir, "texts.json"))).Of(tb)
	must.OK(tb, json.Unmarshal(raw, &texts))

	return texts
}

// ReadAll gives the texts of the column of a test file.
//
// No benchmark: a test helper.
//
// Revisions:
//   - 2026-12-30 14:50: initial creation
func ReadAll(tb testing.TB, name, column string) ([]string, error) {
	tb.Helper()

	f := must.Get(Open(filepath.Join(TestDir, name+".parquet"))).Of(tb)
	must.Close(tb, f)

	var out []string

	err := f.Strings(context.Background(), column, func(text string) error {
		out = append(out, text)

		return nil
	})

	return out, err
}

// TestStrings checks that each test file gives the texts of texts.json, with the number of
// rows of the metadata.
//
// Revisions:
//   - 2026-12-30 14:50: initial creation
func TestStrings(t *testing.T) {
	t.Parallel()

	want := LoadTexts(t)

	for _, name := range FileNames() {
		got, err := ReadAll(t, name, TestColumn)
		if err != nil || !slices.Equal(got, want) {
			t.Errorf("%s: %d texts, %v; want %d texts", name, len(got), err, len(want))
		}

		f := must.Get(Open(filepath.Join(TestDir, name+".parquet"))).Of(t)
		if n := f.NumRows(); n != int64(len(want)) {
			t.Errorf("%s: %d rows, want %d", name, n, len(want))
		}

		must.OK(t, f.Close())
	}
}

// TestErrors checks the errors: a null, ZSTD, a column of another type, no column, a file
// that is not Parquet, a cut file, an error of fn, a stopped context, and Close.
//
// Revisions:
//   - 2026-12-30 14:50: initial creation
func TestErrors(t *testing.T) {
	t.Parallel()

	cases := []struct {
		name, column string
		want         error
	}{
		{"null", TestColumn, ErrNull},
		{"zstd", TestColumn, ErrUnsupported},
		{"two_columns", "id", ErrUnsupported},
		{"two_columns", "nope", ErrColumn},
	}

	for _, c := range cases {
		if _, err := ReadAll(t, c.name, c.column); !errors.Is(err, c.want) {
			t.Errorf("%s %s: %v, want %v", c.name, c.column, err, c.want)
		}
	}

	CheckBadFiles(t)
	CheckStops(t)
}

// CheckBadFiles checks ErrFormat for a file that is not Parquet and for cut files.
//
// No benchmark: a test helper.
//
// Revisions:
//   - 2026-12-30 14:50: initial creation
func CheckBadFiles(t *testing.T) {
	t.Helper()

	var (
		dir  = t.TempDir()
		src  = filepath.Join(TestDir, "snappy_dict_v1.parquet")
		good = must.Get(os.ReadFile(src)).Of(t)
		bad  = map[string][]byte{
			"json":  []byte(`["not parquet"]`),
			"empty": nil,
			"head":  good[:len(good)/2],
		}
		tail = filepath.Join(dir, "tail")
	)

	for name, data := range bad {
		path := filepath.Join(dir, name)
		must.OK(t, os.WriteFile(path, data, FileModeTest))

		if f, err := Open(path); !errors.Is(err, ErrFormat) {
			_ = f.Close()

			t.Errorf("%s: %v, want ErrFormat", name, err)
		}
	}

	// The footer is correct, the pages are not there: Open works, Strings does not.
	data := append([]byte(Magic), good[len(good)/2:]...)
	must.OK(t, os.WriteFile(tail, data, FileModeTest)) //nolint:gosec // a path in TempDir

	f := must.Get(Open(tail)).Of(t)
	must.Close(t, f)

	if err := f.Strings(context.Background(), TestColumn, func(string) error {
		return nil
	}); !errors.Is(err, ErrFormat) {
		t.Errorf("tail: %v, want ErrFormat", err)
	}

	if _, err := Open(filepath.Join(dir, "missing")); err == nil {
		t.Error("a missing file: no error")
	}
}

// CheckStops checks the error of fn, a stopped context, and the calls after Close.
//
// No benchmark: a test helper.
//
// Revisions:
//   - 2026-12-30 14:50: initial creation
func CheckStops(t *testing.T) {
	t.Helper()

	var (
		f = must.Get(Open(filepath.Join(TestDir, "snappy_dict_v1.parquet"))).Of(t)
		n = 0
	)

	err := f.Strings(context.Background(), TestColumn, func(string) error {
		n++

		return ErrStopTest
	})
	if !errors.Is(err, ErrStopTest) || n != 1 {
		t.Errorf("fn error: %v after %d texts", err, n)
	}

	if err := f.Strings(must.Canceled(t), TestColumn, func(string) error {
		return nil
	}); !errors.Is(err, must.ErrStop) {
		t.Errorf("stopped context: %v, want ErrStop", err)
	}

	must.OK(t, f.Close())
	must.OK(t, f.Close())

	if err := f.Strings(context.Background(), TestColumn, nil); !errors.Is(err, ErrClosed) {
		t.Errorf("after Close: %v, want ErrClosed", err)
	}

	if f.NumRows() != 0 {
		t.Error("NumRows after Close is not 0")
	}
}

// FileModeTest is the mode of the files of the tests.
//
// Revisions:
//   - 2026-12-30 14:50: initial creation
const (
	FileModeTest = 0o600
)

// TestRealFile reads the OpenWebText file of EnvParquet and checks the rows, the SHA-256 of
// all texts (each with "\n" after it) and the first and the last text against pyarrow. It
// is skipped when EnvParquet is not set.
//
//nolint:paralleltest // one large file, alone
func TestRealFile(t *testing.T) {
	path := os.Getenv(EnvParquet)
	if path == "" {
		t.Skip(EnvParquet + " is not set")
	}

	var (
		f       = must.Get(Open(path)).Of(t)
		total   = sha256.New()
		rows    = 0
		bytes   = 0
		first   = ""
		last    = ""
		started = time.Now()
	)

	must.Close(t, f)

	must.OK(t, f.Strings(context.Background(), TestColumn, func(text string) error {
		if rows == 0 {
			first = text
		}

		total.Write([]byte(text))
		total.Write([]byte("\n"))

		last, rows, bytes = text, rows+1, bytes+len(text)

		return nil
	}))

	var (
		took = time.Since(started)
		got  = []string{
			strconv.Itoa(rows),
			hex.EncodeToString(total.Sum(nil)),
			SumText(first),
			SumText(last),
		}
		want = []string{strconv.Itoa(RealRows), RealSum, RealFirst, RealLast}
	)

	t.Logf("%d rows, %d bytes of text in %v (%.0f MB/s)", rows, bytes, took,
		float64(bytes)/took.Seconds()/1e6)

	if !slices.Equal(got, want) || f.NumRows() != int64(rows) {
		t.Errorf("got  %q\nwant %q (NumRows %d)", got, want, f.NumRows())
	}
}

// SumText gives the length and the SHA-256 of a text, as tools/parquet_testdata.py prints
// them.
//
// Revisions:
//   - 2026-12-30 14:50: initial creation
func SumText(text string) string {
	sum := sha256.Sum256([]byte(text))

	return strconv.Itoa(len(text)) + " " + hex.EncodeToString(sum[:])
}

// BenchmarkStrings measures Strings on each test file, and on the file of EnvParquet when
// it is set. The bytes are those of the texts.
//
// Revisions:
//   - 2026-12-30 14:50: initial creation
func BenchmarkStrings(b *testing.B) {
	paths := map[string]string{}
	for _, name := range FileNames() {
		paths[name] = filepath.Join(TestDir, name+".parquet")
	}

	if path := os.Getenv(EnvParquet); path != "" {
		paths["real"] = path
	}

	for name, path := range paths {
		b.Run(name, func(b *testing.B) {
			var (
				f         = must.Get(Open(path)).Of(b)
				size      = 0
				countText = func(text string) error {
					size += len(text)

					return nil
				}
			)

			must.Close(b, f)

			for b.Loop() {
				size = 0

				must.OK(b, f.Strings(context.Background(), TestColumn, countText))
				b.SetBytes(int64(size))
			}
		})
	}
}

// BenchmarkPages measures the steps of Strings for each page of the text chunks of a test
// file, without the reads of the file: NextPage (the page headers), the dictionary, and
// ReadValues of each data page; for snappy_dict_v1 (REQUIRED, dictionary, v1) Dict of each
// data page too.
//
// Revisions:
//   - 2026-12-30 14:50: initial creation
func BenchmarkPages(b *testing.B) {
	for _, name := range []string{"snappy_dict_v1", "snappy_plain_v2", "none_plain_v1"} {
		b.Run(name, func(b *testing.B) {
			var (
				path      = filepath.Join(TestDir, name+".parquet")
				f         = must.Get(Open(path)).Of(b)
				size      = 0
				countText = func(text string) error {
					size += len(text)

					return nil
				}
			)

			must.Close(b, f)

			col, def, err := FindColumn(f.meta.schema, TestColumn)
			must.OK(b, err)

			for b.Loop() {
				size = 0

				for _, g := range f.meta.groups {
					r := NewChunkReader(f, g.chunks[col], def)
					for r.done < r.chunk.values {
						must.OK(b, PageStep(r, countText))
					}
				}

				b.SetBytes(int64(size))
			}
		})
	}
}

// PageStep reads the next page of r with NextPage and decodes it with ReadDict, Dict (a
// REQUIRED dictionary page v1) or ReadDataV1 and ReadDataV2 (which call ReadValues).
//
// No benchmark: a benchmark helper.
//
// Revisions:
//   - 2026-12-30 14:50: initial creation
func PageStep(r *ChunkReader, fn func(string) error) error {
	h, data, err := r.NextPage()
	if err != nil {
		return err
	}

	switch {
	case h.typ == PageDict:
		return r.ReadDict(h, data)
	case h.typ == PageData && r.maxDef == 0 && h.encoding != EncPlain:
		raw, err := Decompress(r.chunk.codec, data, r.raw, h.rawSize)
		if err != nil {
			return err
		}

		r.done += h.values

		return r.Dict(raw, int(h.values), fn)
	case h.typ == PageData:
		return r.ReadDataV1(h, data, fn)
	}

	if h.typ != PageDataV2 {
		return nil
	}

	raw, err := Decompress(r.chunk.codec, data[h.defBytes:], r.raw, h.rawSize-h.defBytes)
	if err != nil {
		return err
	}

	return r.ReadValues(h, data[:h.defBytes], raw, fn)
}
