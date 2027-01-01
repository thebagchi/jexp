package internal

import (
	"bytes"
	"encoding/binary"
	"errors"
	"io"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"testing"

	"github.com/thebagchi/jexp/nn/nanogpt_go/internal/must"
	"github.com/thebagchi/jexp/nn/nanogpt_go/internal/progress"
	"github.com/thebagchi/jexp/nn/nanogpt_go/tokenizer"
)

// TestDocCut checks the end of a part of documents: after the last separator (found from the
// start, as strings.Split), and without one before the last new line that is len(sep)-1
// bytes or more before the end.
//
// Revisions:
//   - 2026-12-31 23:48: initial creation
func TestDocCut(t *testing.T) {
	t.Parallel()

	tests := []struct {
		text, sep string
		cut       int
		ends      bool
	}{
		{text: "ab\n\ncd\n\nef", sep: "\n\n", cut: 8, ends: true},
		{text: "ab\n\n", sep: "\n\n", cut: 4, ends: true},
		{text: "ab\n\n\ncd", sep: "\n\n", cut: 4, ends: true}, // as strings.Split
		{text: "ab\n\n\n\ncd", sep: "\n\n", cut: 6, ends: true},
		{text: "ab\ncd\n", sep: "\n\n", cut: 3, ends: false}, // \n can start a sep
		{text: "ab\ncd\ne", sep: "\n\n", cut: 6, ends: false},
		{text: "abc", sep: "<doc>", cut: 2, ends: false},
		{text: "x<doc>y", sep: "<doc>", cut: 6, ends: true},
	}

	for _, test := range tests {
		cut, ends := DocCut([]byte(test.text), test.sep)
		if cut != test.cut || ends != test.ends {
			t.Errorf("%q, %q: %d %v, want %d %v",
				test.text, test.sep, cut, ends, test.cut, test.ends)
		}
	}
}

// SepDocs gives a text of documents with the separator "\n\n" (the paragraphs of DocVocabs,
// a document longer than MinChunk, empty documents), and its documents that are not empty
// (the parts between the separators; README.md also has the text <|bos|>).
//
// No benchmark: test setup.
//
// Revisions:
//   - 2026-12-31 23:48: initial creation
func SepDocs(docs []string) (string, []string) {
	var (
		long = strings.Repeat("a long line\n", 3*MinChunk/10)
		text = strings.Join(slices.Concat(docs, []string{"", long}, docs), "\n\n")
	)

	return text, slices.DeleteFunc(strings.Split(text, "\n\n"), func(d string) bool {
		return d == ""
	})
}

// EncodeSep runs Encode with the separator "\n\n" on a text and gives the token ids.
//
// No benchmark: test setup.
//
// Revisions:
//   - 2026-12-31 23:48: initial creation
func EncodeSep(t *testing.T, vocab *tokenizer.Vocab, text string, opt Options) []int32 {
	t.Helper()

	var (
		out    bytes.Buffer
		bos, _ = vocab.DocumentStart()
		j      = Job{
			vocab: vocab,
			in:    strings.NewReader(text),
			docs:  nil,
			bos:   bos,
			out:   &out,
			log:   io.Discard,
			total: 0,
			opt:   opt.WithDocSep("\n\n"),
		}
	)

	s, err := Encode(t.Context(), j)
	if err != nil {
		t.Fatal(err)
	}

	if s.bytes != int64(len(text)) {
		t.Errorf("stats %+v; want %d bytes", s, len(text))
	}

	return ReadIDs(out.Bytes())
}

// TestEncodeTextDocs encodes the documents of SepDocs with several part sizes: the text
// between two start tokens must be a document, in order. With one part the tokens must be
// the ones of each document alone (WantDocs).
//
// Revisions:
//   - 2026-12-31 23:48: initial creation
func TestEncodeTextDocs(t *testing.T) {
	t.Parallel()

	var (
		_, vocab, docs = DocVocabs(t)
		text, want     = SepDocs(docs)
		bos, _         = vocab.DocumentStart()
	)

	for _, chunk := range []int{MinChunk, 3000, DefChunk} {
		var (
			opt = NewOptions("v", "in", "out").WithChunk(chunk).WithWorkers(3)
			all = EncodeSep(t, vocab, text, opt)
			ids = all
		)

		var got []string

		for len(ids) > 0 {
			end := slices.Index(ids[1:], bos) + 1
			if end == 0 {
				end = len(ids)
			}

			got, ids = append(got, vocab.Decode(ids[1:end])), ids[end:]
		}

		if !slices.Equal(got, want) || all[0] != bos {
			t.Errorf("chunk %d: %d documents, want %d", chunk, len(got), len(want))
		}

		if chunk == DefChunk && !slices.Equal(all, WantDocs(t, vocab, want, 0)) {
			t.Errorf("chunk %d: not the tokens of each document", chunk)
		}
	}
}

// TestRunOutDir runs the command with --doc_sep and --out_dir: train.bin and val.bin must be
// the token file of --out in two parts, and val.bin must start with the start token after
// 80% of the tokens. Without --doc_sep the cut is at 80% of the tokens.
//
// Revisions:
//   - 2026-12-31 23:48: initial creation
func TestRunOutDir(t *testing.T) {
	t.Parallel()

	var (
		_, vocab, docs = DocVocabs(t)
		text, _        = SepDocs(docs)
		dir            = t.TempDir()
		vocabPath      = filepath.Join(dir, "vocab.bin")
		in             = filepath.Join(dir, "in.txt")
		bos, _         = vocab.DocumentStart()
	)

	must.OK(t, vocab.Save(vocabPath))
	must.OK(t, os.WriteFile(in, []byte(text), 0o600))

	for _, sep := range []string{`--doc_sep=\n\n`, "--doc_sep="} {
		var (
			full = filepath.Join(dir, "full.bin")
			set  = filepath.Join(dir, "set")
			args = []string{"--vocab=" + vocabPath, "--input=" + in, sep}
		)

		must.OK(t, RunArgs(t.Context(), append(args, "--out="+full)))
		must.OK(t, RunArgs(t.Context(), append(args, "--out_dir="+set, "--val_part=0.2")))

		var (
			whole = must.Get(os.ReadFile(full)).Of(t)
			train = must.Get(os.ReadFile(filepath.Join(set, TrainFile))).Of(t)
			val   = must.Get(os.ReadFile(filepath.Join(set, ValFile))).Of(t)
			cut   = len(whole) / TokenBytes * 8 / 10
		)

		if !bytes.Equal(append(slices.Clone(train), val...), whole) {
			t.Errorf("%s: train.bin and val.bin are not the token file", sep)
		}

		first := int32(binary.LittleEndian.Uint16(val))

		switch n := len(train) / TokenBytes; {
		case sep != "--doc_sep=" && (first != bos || n < cut):
			t.Errorf("%s: val.bin starts at %d with %d, want a start token from %d",
				sep, n, first, cut)
		case sep == "--doc_sep=" && n != cut:
			t.Errorf("%s: val.bin starts at %d, want %d", sep, n, cut)
		}
	}
}

// TestRunLog runs the command with a writer of the log: the log must have the lines of the
// token files, WithLog(nil) must write no log, and options without NewOptions must give
// ErrOption.
//
// Revisions:
//   - 2027-01-01 00:10: initial creation
func TestRunLog(t *testing.T) {
	t.Parallel()

	var (
		_, vocab, docs = DocVocabs(t)
		text, _        = SepDocs(docs)
		dir            = t.TempDir()
		vocabPath      = filepath.Join(dir, "vocab.bin")
		in             = filepath.Join(dir, "in.txt")
		log            strings.Builder
	)

	must.OK(t, vocab.Save(vocabPath))
	must.OK(t, os.WriteFile(in, []byte(text), 0o600))

	opt := NewOptions(vocabPath, in, "").WithDocSep(EmptyLine).
		WithOutDir(filepath.Join(dir, "set"), DefValPart)
	must.OK(t, Run(t.Context(), opt.WithLog(&log)))

	for _, want := range []string{"wrote ", "split: "} {
		if !strings.Contains(log.String(), want) {
			t.Errorf("log %q has no %q", log.String(), want)
		}
	}

	must.OK(t, Run(t.Context(), opt.WithLog(nil)))

	var zero Options

	if err := Run(t.Context(), zero); !errors.Is(err, ErrOption) {
		t.Errorf("Run of the zero Options: %v, want ErrOption", err)
	}
}

// CheckBytes checks the progress values of an encoding of size bytes of text: 3 or more, the
// bytes grow, the total is size, and the last value is the full text.
//
// No benchmark: a test helper.
//
// Revisions:
//   - 2027-01-01 07:21: initial creation
func CheckBytes(t *testing.T, got []progress.Progress, size int64) {
	t.Helper()

	if n := len(got); n < 3 || got[n-1].Done() != size || got[n-1].Fraction() != 1 {
		t.Fatalf("values %v; want 3 or more, the last %d bytes", got, size)
	}

	for i, p := range got[:len(got)-1] {
		if p.Step() != progress.StepEncode || p.Total() != size ||
			(i > 0 && p.Done() <= got[i-1].Done()) {
			t.Errorf("value %d: %v after %v", i, p, got[max(0, i-1)])
		}
	}
}

// TestRunProgress encodes a text in parts with a progress function: the bytes must grow, the
// total must be the size of the file, and the last value must be the full text. A function
// that panics must give ErrPanic and no token file.
//
// Revisions:
//   - 2027-01-01 07:21: initial creation
func TestRunProgress(t *testing.T) {
	t.Parallel()

	var (
		_, vocab, docs = DocVocabs(t)
		text, _        = SepDocs(docs)
		dir            = t.TempDir()
		vocabPath      = filepath.Join(dir, "vocab.bin")
		in             = filepath.Join(dir, "in.txt")
		out            = filepath.Join(dir, "out.bin")
		got            []progress.Progress
	)

	must.OK(t, vocab.Save(vocabPath))
	must.OK(t, os.WriteFile(in, []byte(text), 0o600))

	opt := NewOptions(vocabPath, in, out).WithChunk(MinChunk).WithWorkers(3).WithLog(nil)
	must.OK(t, Run(t.Context(), opt.WithProgress(func(p progress.Progress) {
		got = append(got, p)
	})))

	CheckBytes(t, got, int64(len(text)))

	must.OK(t, os.Remove(out))

	err := Run(t.Context(), opt.WithProgress(func(progress.Progress) {
		panic("a bad progress function")
	}))
	if !errors.Is(err, progress.ErrPanic) {
		t.Errorf("panic: %v, want ErrPanic", err)
	}

	if _, err := os.Stat(out); !errors.Is(err, os.ErrNotExist) {
		t.Errorf("a token file after the panic: %v", err)
	}
}

// TestOutDirErrors checks ErrOption for --val_part without --out_dir, --out with --out_dir,
// a val_part of 1 or more, a wrong escape, --doc_sep with --input_tokens, and --doc_sep with
// a vocabulary without a start token.
//
// Revisions:
//   - 2026-12-31 23:48: initial creation
func TestOutDirErrors(t *testing.T) {
	t.Parallel()

	var (
		dir   = t.TempDir()
		plain = filepath.Join(dir, "plain.bin")
		in    = filepath.Join(dir, "in.txt")
		v     = "--vocab=" + plain
	)

	must.OK(t, must.Get(tokenizer.Train(tokenizer.KindBytes, "a cat. a mat.", 260)).Of(t).
		Save(plain))
	must.OK(t, os.WriteFile(in, []byte("a cat.\n\na mat.\n"), 0o600))

	for _, bad := range [][]string{
		{v, "--input=" + in, "--out=x", "--val_part=0.2"},
		{v, "--input=" + in, "--out=x", "--out_dir=" + dir},
		{v, "--input=" + in, "--out_dir=" + dir, "--val_part=1"},
		{v, "--input=" + in, "--out=x", `--doc_sep=\q`},
		{v, "--input_tokens=" + in, "--out=x", `--doc_sep=\n\n`},
		{v, "--input=" + in, "--out=x", `--doc_sep=\n\n`},
	} {
		if err := RunArgs(t.Context(), bad); !errors.Is(err, ErrOption) {
			t.Errorf("%v: %v, want ErrOption", bad, err)
		}
	}
}
