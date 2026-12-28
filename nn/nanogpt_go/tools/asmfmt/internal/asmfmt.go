// Package internal is the code of the command asmfmt: the files of the command line and
// the format of each file with package simd/asmfmt.
//
// No benchmark: a tool of the developers, not a part of the models.
package internal

import (
	"bytes"
	"errors"
	"flag"
	"fmt"
	"io"
	"io/fs"
	"os"
	"path/filepath"
	"strings"

	"github.com/thebagchi/jexp/nn/nanogpt_go/internal/fileio"
	"github.com/thebagchi/jexp/nn/nanogpt_go/internal/safe"
	"github.com/thebagchi/jexp/nn/nanogpt_go/simd/asmfmt"
)

// The exit codes: ExitOK when all goes well, ExitDiff when -l lists a file, ExitError when
// a file cannot be read, written or formatted.
//
// Revisions:
//   - 2026-12-23 23:53: initial creation
const (
	ExitOK    = 0
	ExitDiff  = 1
	ExitError = 2
)

// The files: the mode of a file that asmfmt writes, the start of the folders that asmfmt
// does not read, and the folder of a run without paths.
//
// Revisions:
//   - 2026-12-23 23:53: initial creation
const (
	FileMode   = 0o644
	HiddenMark = "."
	CurrentDir = "."
)

// Options is what the command line asks: Paths are the files and the folders (none: the
// current folder), Tab the columns of a tab, List writes the names of the files that
// change, Write writes the files.
//
// Revisions:
//   - 2026-12-23 23:53: initial creation
type Options struct {
	paths []string
	tab   int
	list  bool
	write bool
}

// Result is the format of one file: its path, its new text, and whether the text is not
// the text of the file.
//
// Revisions:
//   - 2026-12-23 23:53: initial creation
type Result struct {
	Path    string
	Text    []byte
	Changed bool
}

// NewOptions gives the options of a run without flags: the formatted text of the files
// of the current folder to the output.
//
//	opt := NewOptions()
//
// Revisions:
//   - 2026-12-23 23:53: initial creation
//   - 2026-12-28 08:00: lowercase fields, NewOptions, the flags in ParseOptions
func NewOptions() Options {
	return Options{
		paths: nil,
		tab:   asmfmt.DefaultTab,
		list:  false,
		write: false,
	}
}

// ParseOptions gives the options of the flags in args, with the defaults of NewOptions.
// fs writes the usage to errOut for -h and for a wrong flag.
//
//	opt, err := ParseOptions(os.Stderr, os.Args[1:])
//
// Revisions:
//   - 2026-12-28 08:00: initial creation (from main)
func ParseOptions(errOut io.Writer, args []string) (Options, error) {
	var (
		def = NewOptions()
		fs  = flag.NewFlagSet("asmfmt", flag.ContinueOnError)
	)

	fs.SetOutput(errOut)

	// The flags, with the defaults of NewOptions.
	var (
		list  = fs.Bool("l", def.list, "list the files that change (exit code 1)")
		write = fs.Bool("w", def.write, "write the format to the files")
		tab   = fs.Int("tab", def.tab, "the columns of a tab")
	)

	if err := fs.Parse(args); err != nil {
		return def, fmt.Errorf("asmfmt: %w", err)
	}

	return Options{
		paths: fs.Args(),
		tab:   *tab,
		list:  *list,
		write: *write,
	}, nil
}

// Main parses the flags in args and runs the command. It gives the exit code of Run,
// ExitOK for -h and ExitError for a wrong flag.
//
//	os.Exit(Main(os.Stdout, os.Stderr, os.Args[1:]))
//
// Revisions:
//   - 2026-12-28 08:00: initial creation (from main)
//   - 2026-12-28 11:00: a panic gives ExitPanic (safe.Main)
func Main(out, errOut io.Writer, args []string) int {
	return safe.Main(errOut, func() int {
		opt, err := ParseOptions(errOut, args)

		switch {
		case errors.Is(err, flag.ErrHelp):
			return ExitOK
		case err != nil:
			return ExitError
		}

		return Run(out, opt)
	})
}

// Run formats the files of o.paths and gives the exit code.
//
//	os.Exit(Run(os.Stdout, opt))
//
// Revisions:
//   - 2026-12-23 23:53: initial creation
func Run(out io.Writer, o Options) int {
	files, err := Files(o.paths)
	if err != nil {
		_, _ = fmt.Fprintln(os.Stderr, "asmfmt:", err)

		return ExitError
	}

	code := ExitOK

	for _, f := range files {
		changed, err := FormatFile(out, f, o)

		switch {
		case err != nil:
			_, _ = fmt.Fprintf(os.Stderr, "asmfmt: %s: %v\n", f, err)
			code = ExitError
		case changed && o.list && code == ExitOK:
			code = ExitDiff
		}
	}

	return code
}

// Files gives the assembly files of paths: a file as it is, a folder with the .s and .h
// files below it (FolderFiles).
//
//	files, err := Files([]string{"."})
//
// Revisions:
//   - 2026-12-23 23:53: initial creation
func Files(paths []string) ([]string, error) {
	if len(paths) == 0 {
		paths = []string{CurrentDir}
	}

	var files []string

	for _, p := range paths {
		info, err := os.Stat(p)
		if err != nil {
			return nil, fmt.Errorf("read %s: %w", p, err)
		}

		if !info.IsDir() {
			files = append(files, p)

			continue
		}

		more, err := FolderFiles(p)
		if err != nil {
			return nil, err
		}

		files = append(files, more...)
	}

	return files, nil
}

// FolderFiles gives the .s and .h files below the folder dir, without the folders that
// start with a dot.
//
//	files, err := FolderFiles("simd")
//
// Revisions:
//   - 2026-12-23 23:53: initial creation
func FolderFiles(dir string) ([]string, error) {
	var files []string

	err := filepath.WalkDir(dir, func(path string, d fs.DirEntry, err error) error {
		switch {
		case err != nil:
			return err
		case d.IsDir() && path != dir && strings.HasPrefix(d.Name(), HiddenMark):
			return filepath.SkipDir
		case !d.IsDir() && asmfmt.IsAsm(path):
			files = append(files, path)
		}

		return nil
	})
	if err != nil {
		return nil, fmt.Errorf("read %s: %w", dir, err)
	}

	return files, nil
}

// FormatFile formats the file path as o asks (Output) and reports whether its format
// changes.
//
//	changed, err := FormatFile(os.Stdout, "quant_arm64.s", opt)
//
// Revisions:
//   - 2026-12-23 23:53: initial creation
func FormatFile(out io.Writer, path string, o Options) (bool, error) {
	src, err := os.ReadFile(path)
	if err != nil {
		return false, fmt.Errorf("read: %w", err)
	}

	dst, err := asmfmt.Format(src, o.tab)
	if err != nil {
		return false, fmt.Errorf("format: %w", err)
	}

	r := Result{Path: path, Text: dst, Changed: !bytes.Equal(src, dst)}

	return r.Changed, Output(out, r, o)
}

// Output writes the result of one file as o asks: with List its name to out when it
// changes, with Write the new text to the file when it changes, else the new text to out.
//
//	err := Output(os.Stdout, r, opt)
//
// Revisions:
//   - 2026-12-23 23:53: initial creation
//   - 2026-12-28 08:00: the file through a temporary file (fileio)
func Output(out io.Writer, r Result, o Options) error {
	if o.list && r.Changed {
		if _, err := fmt.Fprintln(out, r.Path); err != nil {
			return fmt.Errorf("write the name: %w", err)
		}
	}

	if o.write && r.Changed {
		err := fileio.WriteBytes(r.Path, FileMode, r.Text)
		if err != nil {
			return fmt.Errorf("write: %w", err)
		}
	}

	if !o.list && !o.write {
		if _, err := out.Write(r.Text); err != nil {
			return fmt.Errorf("write the text: %w", err)
		}
	}

	return nil
}
