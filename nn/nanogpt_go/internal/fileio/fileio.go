// Package fileio writes the output files of the packages of the module. A file goes into a
// temporary file in the same directory first, then the temporary file gets the name of the
// file. Thus a reader never sees a part of a file, and an error does not change the old
// file.
//
// Revisions:
//   - 2026-12-28 08:00: initial creation (from gguf Builder.Write and GPT.Save)
package fileio

import (
	"fmt"
	"io"
	"io/fs"
	"os"
	"path/filepath"
)

// The mode of an output file, and the pattern of the name of the temporary file (os.CreateTemp
// puts a random number at the "*").
//
// Revisions:
//   - 2026-12-28 08:00: initial creation
const (
	FileMode   = 0o644
	TempSuffix = ".tmp*"
)

// MaxInflate is the largest ratio of the size after the decompression to the size before it
// of the deflate format (gzip, zip): 258 bytes for 2 bits. The ratio of snappy is at most
// 64/3. A file that tells a larger size is damaged; a reader checks this before it makes a
// buffer of that size.
//
// Revisions:
//   - 2027-01-02 12:56: initial creation
const (
	MaxInflate = 1032
)

// WriteFile writes the file path with write. write writes into a temporary file in the
// directory of path. When write and Close give no error, the temporary file gets the mode
// perm and the name path. Else WriteFile removes the temporary file, and path does not
// change.
//
// Example:
//
//	err := fileio.WriteFile("out/x.bin", fileio.FileMode, func(w io.Writer) error {
//		_, err := w.Write(data)
//
//		return err
//	})
//
// Revisions:
//   - 2026-12-28 08:00: initial creation (from gguf Builder.Write and GPT.Save)
func WriteFile(path string, perm fs.FileMode, write func(w io.Writer) error) error {
	tmp, err := os.CreateTemp(filepath.Dir(path), filepath.Base(path)+TempSuffix)
	if err != nil {
		return fmt.Errorf("write %s: %w", path, err)
	}

	defer func() {
		_ = os.Remove(tmp.Name()) // after the rename, there is no file of this name
	}()

	err = write(tmp)
	if closeErr := tmp.Close(); err == nil {
		err = closeErr
	}

	if err == nil {
		err = os.Chmod(tmp.Name(), perm)
	}

	if err == nil {
		err = os.Rename(tmp.Name(), path)
	}

	if err != nil {
		return fmt.Errorf("write %s: %w", path, err)
	}

	return nil
}

// WriteBytes writes data into the file path with the mode perm, as WriteFile.
//
// Example:
//
//	err := fileio.WriteBytes("vocab/x.bin", fileio.FileMode, v.Bytes())
//
// Revisions:
//   - 2026-12-28 08:00: initial creation
func WriteBytes(path string, perm fs.FileMode, data []byte) error {
	return WriteFile(path, perm, func(w io.Writer) error {
		_, err := w.Write(data)

		return err //nolint:wrapcheck // WriteFile wraps it
	})
}
