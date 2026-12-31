package internal

// The two files of a data set (--out_dir): Encode writes all tokens into train.bin; then
// SplitVal moves the last part into val.bin, from a start token on, so that no document is
// in both files.

import (
	"fmt"
	"io"
	"os"

	"github.com/thebagchi/jexp/nn/nanogpt_go/data"
	"github.com/thebagchi/jexp/nn/nanogpt_go/internal/fileio"
)

// TrainFile and ValFile are the names of the token files in --out_dir, as in the data sets
// of prepare.
//
// Revisions:
//   - 2026-12-31 23:48: initial creation
const (
	TrainFile = "train.bin"
	ValFile   = "val.bin"
)

// DefValPart is the default part of the tokens in val.bin, as the 10% of prepare.py of
// shakespeare.
//
// Revisions:
//   - 2026-12-31 23:48: initial creation
const (
	DefValPart = 0.1
)

// NoStart is Job.bos for a text without documents: SplitVal then cuts at a token.
//
// Revisions:
//   - 2026-12-31 23:48: initial creation
const (
	NoStart = -1
)

// SplitVal moves the last part of the token file train into the file val: from the first
// start token bos at or after (1 - part) of the tokens, or from that token if bos is
// negative (a text without documents). It gives the tokens of the two files, and ErrOption
// if one of them would be empty.
//
// No benchmark: one search and one copy of a file (io.Copy).
//
// Revisions:
//   - 2026-12-31 23:48: initial creation
func SplitVal(train, val string, part float64, bos int32) (int, int, error) {
	cut, n, err := ValStart(train, part, bos)
	if err != nil {
		return 0, 0, err
	}

	f, err := os.Open(train)
	if err != nil {
		return 0, 0, fmt.Errorf("split: %w", err)
	}

	defer func() {
		_ = f.Close()
	}()

	if _, err := f.Seek(int64(cut)*TokenBytes, io.SeekStart); err != nil {
		return 0, 0, fmt.Errorf("split: %w", err)
	}

	err = fileio.WriteFile(val, FileMode, func(w io.Writer) error {
		_, err := io.Copy(w, f)

		return err //nolint:wrapcheck // WriteFile adds the file name
	})
	if err != nil {
		return 0, 0, fmt.Errorf("split: %w", err)
	}

	if err := os.Truncate(train, int64(cut)*TokenBytes); err != nil {
		return 0, 0, fmt.Errorf("split: %w", err)
	}

	return cut, n - cut, nil
}

// ValStart gives the first token of val.bin for SplitVal, and the number of tokens of train.
//
// No benchmark: one search with IndexToken (BenchmarkIndexToken).
//
// Revisions:
//   - 2026-12-31 23:48: initial creation
func ValStart(train string, part float64, bos int32) (int, int, error) {
	tokens, err := data.OpenTokens(train)
	if err != nil {
		return 0, 0, fmt.Errorf("split: %w", err)
	}

	defer func() {
		_ = tokens.Close()
	}()

	var (
		n   = tokens.Len()
		cut = int(float64(n) * (1 - part))
	)

	if bos >= 0 && cut < n {
		cut = tokens.IndexToken(uint16(bos), cut) //nolint:gosec // Run checks MaxTokens
	}

	if cut <= 0 || cut >= n {
		return 0, 0, fmt.Errorf("%w: val_part %g: no start of val.bin in %d tokens (one "+
			"document?)", ErrOption, part, n)
	}

	return cut, n, nil
}
