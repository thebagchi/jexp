package internal

// The two Shakespeare data sets of nanoGPT, from the same text (tiny shakespeare of
// char-rnn): shakespeare_char with a token for each character (data/shakespeare_char/
// prepare.py), and shakespeare with the GPT-2 tokens (data/shakespeare/prepare.py). Both
// split the text at 90 % of its characters, and give the same files as the scripts.

import (
	"context"
	"fmt"
	"math"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"unicode/utf8"

	"github.com/thebagchi/jexp/nn/nanogpt_go/internal/download"
	"github.com/thebagchi/jexp/nn/nanogpt_go/internal/fileio"
	"github.com/thebagchi/jexp/nn/nanogpt_go/internal/progress"
	"github.com/thebagchi/jexp/nn/nanogpt_go/simd/algo"
	"github.com/thebagchi/jexp/nn/nanogpt_go/tokenizer"
)

// The text of the Shakespeare data sets, as prepare.py downloads it, and its SHA-256.
//
// Revisions:
//   - 2026-12-30 14:41: initial creation
const (
	ShakespeareURL = "https://raw.githubusercontent.com/karpathy/char-rnn/master/data/" +
		"tinyshakespeare/input.txt"
	ShakespeareSum = "86c4e6aa9db7c042ec79f339dcb96d42b0075e16b8fc2e86bf0ca57e2dc565ed"
)

// TrainPart is the part of the characters of the text in train.bin; TokenBytes the bytes
// of a token in train.bin and val.bin (uint16).
//
// Revisions:
//   - 2026-12-30 14:41: initial creation
const (
	TrainPart  = 0.9
	TokenBytes = 2
)

// PrepareChars writes the data set shakespeare_char: a token for each character of the text
// (the characters in the order of their code points), train.bin, val.bin and the
// vocabulary file shakespeare_char.bin.
//
// Revisions:
//   - 2026-12-30 14:41: initial creation
func PrepareChars(ctx context.Context, o *Options) error {
	dir, text, err := ShakespeareText(ctx, o)
	if err != nil {
		return err
	}

	tokens := CharTokens(text)
	_, _ = fmt.Fprintf(o.log, "length of dataset in characters: %d\nvocab size: %d\n",
		utf8.RuneCountInString(text), len(tokens))

	v, err := tokenizer.NewVocab(tokenizer.KindChars, tokens)
	if err != nil {
		return fmt.Errorf("prepare: %w", err)
	}

	if err := SaveVocab(o, v, DatasetChars); err != nil {
		return err
	}

	return WriteSplits(dir, o, text, v.Encode)
}

// PrepareShakespeare writes the data set shakespeare: the GPT-2 tokens of the text
// (encode_ordinary of tiktoken), train.bin and val.bin. It makes vocab_dir/gpt2.bin first,
// when it is not there.
//
// Revisions:
//   - 2026-12-30 14:41: initial creation
func PrepareShakespeare(ctx context.Context, o *Options) error {
	v, err := GPT2Vocab(ctx, o)
	if err != nil {
		return err
	}

	dir, text, err := ShakespeareText(ctx, o)
	if err != nil {
		return err
	}

	return WriteSplits(dir, o, text, v.EncodeOrdinary)
}

// ShakespeareText gives the folder of the data set of o and the text: data_root/<dataset>/
// input.txt, downloaded when it is not there, with the line ends of Python (TextLines).
//
// Revisions:
//   - 2026-12-30 14:41: initial creation
//   - 2027-01-01 07:21: the progress values of the download
func ShakespeareText(ctx context.Context, o *Options) (string, string, error) {
	dir, err := DataDir(o)
	if err != nil {
		return "", "", err
	}

	var (
		path = filepath.Join(dir, InputFile)
		req  = download.NewRequest(ShakespeareURL, path).WithSum(ShakespeareSum).
			WithLog(o.log).WithProgress(progress.NewReporter(o.prog))
	)

	if err := download.Get(ctx, req); err != nil {
		return "", "", fmt.Errorf("prepare: %w", err)
	}

	raw, err := os.ReadFile(path)
	if err != nil {
		return "", "", fmt.Errorf("prepare: %w", err)
	}

	return dir, TextLines(string(raw)), nil
}

// TextLines gives text with each "\r\n" and each "\r" as "\n", as Python reads a text file
// (universal newlines).
//
// Benchmark: BenchmarkTextLines.
//
// Revisions:
//   - 2026-12-30 14:41: initial creation
func TextLines(text string) string {
	if !strings.Contains(text, "\r") {
		return text
	}

	return strings.ReplaceAll(strings.ReplaceAll(text, "\r\n", "\n"), "\r", "\n")
}

// SplitText gives the first TrainPart of the characters of text and the rest, as
// data[:int(n*0.9)] of prepare.py (n is the number of characters, not of bytes).
//
// Benchmark: BenchmarkSplitText.
//
// Revisions:
//   - 2026-12-30 14:41: initial creation
func SplitText(text string) (string, string) {
	var (
		cut   = int(float64(utf8.RuneCountInString(text)) * TrainPart)
		index = 0
	)

	for range cut {
		_, size := utf8.DecodeRuneInString(text[index:])
		index += size
	}

	return text[:index], text[index:]
}

// CharTokens gives a token for each different character of text, in the order of the code
// points (sorted(set(data)) of prepare.py).
//
// Benchmark: BenchmarkCharTokens.
//
// Revisions:
//   - 2026-12-30 14:41: initial creation
func CharTokens(text string) [][]byte {
	seen := map[rune]bool{}
	for _, r := range text {
		seen[r] = true
	}

	var (
		chars = slices.Sorted(func(yield func(rune) bool) {
			for r := range seen {
				if !yield(r) {
					return
				}
			}
		})
		tokens = make([][]byte, 0, len(chars))
	)

	for _, r := range chars {
		tokens = append(tokens, utf8.AppendRune(nil, r))
	}

	return tokens
}

// WriteSplits splits text (SplitText), encodes each part with encode and writes train.bin
// and val.bin into dir.
//
// No benchmark: two files; the work is in AppendTokens.
//
// Revisions:
//   - 2026-12-30 14:41: initial creation
func WriteSplits(dir string, o *Options, text string, encode func(string) ([]int32,
	error),
) error {
	train, val := SplitText(text)

	for _, part := range []struct {
		name string
		text string
	}{{TrainFile, train}, {ValFile, val}} {
		ids, err := encode(part.text)
		if err != nil {
			return fmt.Errorf("prepare: %w", err)
		}

		path := filepath.Join(dir, part.name)
		if err := WriteTokens(path, ids); err != nil {
			return err
		}

		_, _ = fmt.Fprintf(o.log, "%s has %d tokens: %s\n", strings.TrimSuffix(part.name,
			".bin"), len(ids), path)
	}

	return nil
}

// WriteTokens writes the token ids as uint16 values (little-endian, as numpy tofile on
// x86 and ARM); ErrData for an id above 65535.
//
// Revisions:
//   - 2026-12-30 14:41: initial creation
//   - 2026-12-30 18:32: the NarrowU16 kernel (AppendTokens)
func WriteTokens(path string, ids []int32) error {
	raw, err := AppendTokens(algo.AllKernels()[0], make([]byte, 0, TokenBytes*len(ids)), ids)
	if err != nil {
		return err
	}

	if err := fileio.WriteBytes(path, FileMode, raw); err != nil {
		return fmt.Errorf("prepare: %w", err)
	}

	return nil
}

// AppendTokens adds the token ids to dst as uint16 values (little-endian) with the
// NarrowU16 kernel of k; ErrData for an id below 0 or above 65535 (the first such id is
// in the error).
//
// Benchmark: BenchmarkAppendTokens.
//
// Revisions:
//   - 2026-12-30 14:41: initial creation
//   - 2026-12-30 18:32: the NarrowU16 kernel
func AppendTokens(k *algo.Kernels, dst []byte, ids []int32) ([]byte, error) {
	n := len(dst)

	dst = slices.Grow(dst, TokenBytes*len(ids))[:n+TokenBytes*len(ids)]
	if k.NarrowU16(dst[n:], ids) {
		return dst, nil
	}

	return nil, BadToken(ids)
}

// BadToken gives the ErrData of the first id of ids below 0 or above 65535 (the error of
// AppendTokens), or ErrData without an id.
//
// No benchmark: only after an error of the kernel.
//
// Revisions:
//   - 2026-12-30 18:32: initial creation
func BadToken(ids []int32) error {
	for _, id := range ids {
		if id < 0 || id > math.MaxUint16 {
			return fmt.Errorf("%w: token id %d is not a uint16", ErrData, id)
		}
	}

	return fmt.Errorf("%w: a token id is not a uint16", ErrData)
}

// SaveVocab writes v as vocab_dir/<name>.bin.
//
// Revisions:
//   - 2026-12-30 14:41: initial creation
func SaveVocab(o *Options, v *tokenizer.Vocab, name string) error {
	if err := os.MkdirAll(o.vocabDir, DirMode); err != nil {
		return fmt.Errorf("prepare: %w", err)
	}

	path := filepath.Join(o.vocabDir, name+".bin")
	if err := v.Save(path); err != nil {
		return fmt.Errorf("prepare: %w", err)
	}

	_, _ = fmt.Fprintf(o.log, "wrote %s: %d tokens\n", path, v.Size())

	return nil
}
