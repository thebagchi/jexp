package parquet

import (
	"bytes"
	"compress/gzip"
	"context"
	"errors"
	"math"
	"os"
	"path/filepath"
	"testing"

	"github.com/thebagchi/jexp/nn/nanogpt_go/internal/must"
)

// FuzzValues is the largest number of texts that CheckParquet reads from a column: a small page
// can have very many equal values.
//
// Revisions:
//   - 2027-01-02 12:58: initial creation
const (
	FuzzValues = 1 << 12
)

// TestPageValues checks that ReadValues gives an error, before it makes a buffer, for a number
// of values that a page cannot have.
//
// Revisions:
//   - 2027-01-02 12:58: initial creation
func TestPageValues(t *testing.T) {
	t.Parallel()

	var (
		c = Chunk{
			typ:      PhysByteArray,
			codec:    CodecNone,
			values:   math.MaxInt64,
			size:     0,
			dataPage: 0,
			dictPage: 0,
		}
		h PageHeader
	)

	for _, n := range []int64{-1, MaxValues + 1, 1 << 60} {
		for _, maxDef := range []int{0, 1} {
			h.values, h.encoding = n, EncRLEDict

			r := NewChunkReader(new(File), c, maxDef)
			if err := r.ReadValues(h, nil, nil, nil); err == nil {
				t.Errorf("%d values, level %d: no error", n, maxDef)
			}
		}
	}
}

// TestInflateLimit checks that Decompress reads a page with the largest ratio of gzip (zeros),
// and ErrFormat for a size that a small page cannot give.
//
// Revisions:
//   - 2027-01-02 12:58: initial creation
func TestInflateLimit(t *testing.T) {
	t.Parallel()

	var (
		want = make([]byte, 8<<20)
		page bytes.Buffer
		z    = must.Get(gzip.NewWriterLevel(&page, gzip.BestCompression)).Of(t)
	)

	must.Get(z.Write(want)).Of(t)
	must.OK(t, z.Close())

	got := must.Get(Decompress(CodecGzip, page.Bytes(), nil, int64(len(want)))).Of(t)
	if !bytes.Equal(got, want) {
		t.Error("the zeros are not the same")
	}

	for _, codec := range []int64{CodecGzip, CodecSnappy} {
		_, err := Decompress(codec, []byte{1}, nil, MaxPage)
		if !errors.Is(err, ErrFormat) {
			t.Errorf("codec %d: %v, want ErrFormat", codec, err)
		}
	}
}

// FuzzFile checks that a damaged Parquet file gives an error, and no panic (CheckParquet). The
// seeds are the test files.
//
// Revisions:
//   - 2027-01-02 12:58: initial creation
func FuzzFile(f *testing.F) {
	for _, path := range must.Get(filepath.Glob(filepath.Join(TestDir, "*.parquet"))).Of(f) {
		f.Add(must.Get(os.ReadFile(path)).Of(f))
	}

	f.Fuzz(CheckParquet)
}

// CheckParquet opens the file data and reads at most FuzzValues texts of each column.
//
// No benchmark: a test helper.
//
// Revisions:
//   - 2027-01-02 12:58: initial creation
func CheckParquet(t *testing.T, data []byte) {
	path := filepath.Join(t.TempDir(), "file.parquet")
	must.OK(t, os.WriteFile(path, data, FileModeTest))

	p, err := Open(path)
	if err != nil {
		return
	}

	must.Close(t, p)

	for _, s := range p.meta.schema {
		n := 0

		// An error is correct, a panic is not.
		_ = p.Strings(context.Background(), s.name, func(string) error {
			if n++; n == FuzzValues {
				return ErrStopTest
			}

			return nil
		})
	}
}

// FuzzMeta checks that damaged metadata and a damaged page header give ErrFormat or
// ErrUnsupported, and no panic. The seeds are the footers of the test files.
//
// Revisions:
//   - 2027-01-02 12:58: initial creation
func FuzzMeta(f *testing.F) {
	for _, name := range FileNames() {
		f.Add(Footer(f, name))
	}

	f.Fuzz(func(t *testing.T, buf []byte) {
		_, err1 := ReadMeta(buf)
		_, err2 := ReadPageHeader(NewDecoder(buf))

		for _, err := range []error{err1, err2} {
			if err == nil || errors.Is(err, ErrFormat) ||
				errors.Is(err, ErrUnsupported) {
				continue
			}

			t.Errorf("%v, want ErrFormat or ErrUnsupported", err)
		}
	})
}
