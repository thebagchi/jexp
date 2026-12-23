package core

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"io/fs"
	"os"
	"path/filepath"
)

// Where the data files come from: the Intel Intrinsics Guide (a release with a version
// in its name, thus a fixed SHA-256) and the intrinsics site of Arm (no version: Arm
// changes the files, so the generator checks only that they are JSON).
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
const (
	IntelDataURL = "https://www.intel.com/content/dam/develop/public/us/en/include/" +
		"intrinsics-guide/data-3-6-9.xml"
	IntelDataSum = "048b2430d73c3ebf518fa067749d619c0f86e3ac1d50372f6a83821a5a18aff1"
	ArmDataURL   = "https://developer.arm.com/architectures/instruction-sets/intrinsics/" +
		"data/intrinsics.json"
	ArmOpsURL = "https://developer.arm.com/architectures/instruction-sets/intrinsics/" +
		"data/operations.json"
	DataPart = ".download"
)

// DataFile is one data file of the generator: its path, its URL and its SHA-256 ("" for
// a JSON file without a fixed SHA-256).
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
type DataFile struct {
	path string
	url  string
	sum  string
}

// NewDataFile gives the data file at path, which comes from url.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func NewDataFile(path, url, sum string) DataFile {
	return DataFile{path: path, url: url, sum: sum}
}

// DataFiles gives the data files that a run with the options reads.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func DataFiles(o Options) []DataFile {
	var files []DataFile

	if o.ISA() == ISAIntel || o.ISA() == ISAAll {
		files = append(files, NewDataFile(o.Intel(), IntelDataURL, IntelDataSum))
	}

	if o.ISA() == ISAArm || o.ISA() == ISAAll {
		files = append(files,
			NewDataFile(o.Arm(), ArmDataURL, ""),
			NewDataFile(o.Ops(), ArmOpsURL, ""),
		)
	}

	return files
}

// FetchData downloads each data file of the run that is not there yet.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func FetchData(ctx context.Context, log io.Writer, o Options) error {
	for _, f := range DataFiles(o) {
		if err := f.Fetch(ctx, log); err != nil {
			return err
		}
	}

	return nil
}

// Fetch downloads the data file when it is not there. The sites can refuse a program
// (HTTP 403) or move the file (Arm moved its site in 2026: 404); then the error tells the
// user to save the file with a web browser or to copy it from an earlier download.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func (f DataFile) Fetch(ctx context.Context, log io.Writer) error {
	_, err := os.Stat(f.path)
	if err == nil {
		return nil
	}

	if !errors.Is(err, fs.ErrNotExist) {
		return fmt.Errorf("data file: %w", err)
	}

	_, _ = fmt.Fprintf(log, "data: download %s into %s\n", f.url, f.path)

	if err := f.Download(ctx); err != nil {
		return fmt.Errorf(
			"%w: %w; save the file as %s: open %s in a web browser, or copy the file "+
				"from an earlier download",
			ErrNoData, err, f.path, f.url,
		)
	}

	return nil
}

// Download writes the file at the URL into the path: first into a part file, which it
// checks (the SHA-256, or valid JSON), then it renames the part file.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func (f DataFile) Download(ctx context.Context) error {
	if err := MakeDir(filepath.Dir(f.path)); err != nil {
		return err
	}

	part := f.path + DataPart

	if err := Download(ctx, f.url, part, f.sum); err != nil {
		return err
	}

	if f.sum == "" {
		if err := CheckJSON(part); err != nil {
			_ = os.Remove(part)

			return err
		}
	}

	if err := os.Rename(part, f.path); err != nil {
		return fmt.Errorf("download: %w", err)
	}

	return nil
}

// CheckJSON gives an error when the file is not valid JSON, for example an HTML page.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func CheckJSON(path string) error {
	data, err := os.ReadFile(path)
	if err != nil {
		return fmt.Errorf("data file: %w", err)
	}

	if !json.Valid(data) {
		return fmt.Errorf("%w: %s is not JSON", ErrBadData, path)
	}

	return nil
}
