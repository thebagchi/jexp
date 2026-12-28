package fileio

import (
	"errors"
	"io"
	"os"
	"path/filepath"
	"testing"
)

// ErrTest is the error of the write function of TestWriteFileError.
//
// Revisions:
//   - 2026-12-28 08:00: initial creation
var (
	ErrTest = errors.New("test error")
)

// TestWriteFile checks that WriteBytes writes a new file and replaces an old one with the
// mode FileMode, and leaves no temporary file.
//
// Revisions:
//   - 2026-12-28 08:00: initial creation
func TestWriteFile(t *testing.T) {
	t.Parallel()

	var (
		dir  = t.TempDir()
		path = filepath.Join(dir, "x.bin")
	)

	for _, text := range []string{"old text", "new"} {
		if err := WriteBytes(path, FileMode, []byte(text)); err != nil {
			t.Fatal(err)
		}

		CheckFile(t, path, text)
	}

	info, err := os.Stat(path)
	if err != nil {
		t.Fatal(err)
	}

	if info.Mode().Perm() != FileMode {
		t.Errorf("mode %v, want %v", info.Mode().Perm(), os.FileMode(FileMode))
	}

	CheckOneFile(t, dir)
}

// TestWriteFileError checks that an error of the write function, after a part of the file,
// gives the error and does not change the old file, and leaves no temporary file.
//
// Revisions:
//   - 2026-12-28 08:00: initial creation
func TestWriteFileError(t *testing.T) {
	t.Parallel()

	var (
		dir  = t.TempDir()
		path = filepath.Join(dir, "x.bin")
	)

	if err := WriteBytes(path, FileMode, []byte("old text")); err != nil {
		t.Fatal(err)
	}

	err := WriteFile(path, FileMode, func(w io.Writer) error {
		if _, err := w.Write([]byte("a part")); err != nil {
			return err //nolint:wrapcheck // the test
		}

		return ErrTest
	})
	if !errors.Is(err, ErrTest) {
		t.Fatalf("error %v, want %v", err, ErrTest)
	}

	CheckFile(t, path, "old text")
	CheckOneFile(t, dir)

	if err := WriteBytes(filepath.Join(dir, "none", "x.bin"), FileMode, nil); err == nil {
		t.Error("no error for a directory that does not exist")
	}
}

// CheckFile checks that the file path has the text want.
//
// Revisions:
//   - 2026-12-28 08:00: initial creation
func CheckFile(t *testing.T, path, want string) {
	t.Helper()

	got, err := os.ReadFile(path)
	if err != nil {
		t.Fatal(err)
	}

	if string(got) != want {
		t.Errorf("%s: %q, want %q", path, got, want)
	}
}

// CheckOneFile checks that dir has one file: no temporary file stays.
//
// Revisions:
//   - 2026-12-28 08:00: initial creation
func CheckOneFile(t *testing.T, dir string) {
	t.Helper()

	files, err := os.ReadDir(dir)
	if err != nil {
		t.Fatal(err)
	}

	if len(files) != 1 {
		t.Errorf("%d files in %s, want 1: %v", len(files), dir, files)
	}
}
