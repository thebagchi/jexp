package internal

// The command vocab: the vocabulary files of GPT-2 and GPT-4 from the BPE files of
// tiktoken (r50k_base, which has the ranks of gpt2, and cl100k_base), and of a byte-level
// BPE tokenizer.json of Hugging Face (Llama 3, Qwen). The files are the same as those of
// "tools/export.py vocab". The token id is the merge rank, thus the file has no merges.

import (
	"bytes"
	"context"
	"encoding/base64"
	"encoding/json"
	"flag"
	"fmt"
	"io"
	"os"
	"path/filepath"
	"strconv"
	"strings"

	"github.com/thebagchi/jexp/nn/nanogpt_go/internal/download"
	"github.com/thebagchi/jexp/nn/nanogpt_go/internal/progress"
	"github.com/thebagchi/jexp/nn/nanogpt_go/tokenizer"
)

// Source is the origin of a vocabulary: SourceGPT2, SourceGPT4 or SourceFile (a
// tokenizer.json).
//
// Revisions:
//   - 2026-12-30 14:41: initial creation
type Source string

// The sources of the command vocab.
//
// Revisions:
//   - 2026-12-30 14:41: initial creation
const (
	SourceGPT2 Source = "gpt2"
	SourceGPT4 Source = "gpt4"
	SourceFile Source = "file"
)

// The BPE files of tiktoken and their SHA-256 (tiktoken_ext/openai_public.py).
//
// Revisions:
//   - 2026-12-30 14:41: initial creation
const (
	R50kURL   = "https://openaipublic.blob.core.windows.net/encodings/r50k_base.tiktoken"
	R50kSum   = "306cd27f03c1a714eca7108e03d66b7dc042abe8c258b44c199a7ed9838dd930"
	Cl100kURL = "https://openaipublic.blob.core.windows.net/encodings/cl100k_base.tiktoken"
	Cl100kSum = "223921b76ee99bde995b7ff738513eef100fb51d18c93597a113bcffe865b2a7"
	EndOfText = "<|endoftext|>"
)

// GPT2EndOfText is the id of the token after each document of GPT-2 (prepare.py of
// openwebtext). The other special tokens of tiktoken come from specials.txt of package
// tokenizer (TiktokenSpecials); TestGPT2EndOfText checks that the file has this id.
//
// Revisions:
//   - 2026-12-30 14:41: initial creation
//   - 2026-12-31 15:21: the other ids from specials.txt
const (
	GPT2EndOfText = 50256
)

// The parts of the split pattern of a tokenizer.json that only one kind has (SPLIT_KINDS
// of tools/export.py): GPT-4 and Llama 3, Qwen 2 and 3, Qwen 3.5.
//
// Revisions:
//   - 2026-12-30 14:41: initial creation
const (
	SplitGPT4   = `\p{L}+|\p{N}{1,3}| ?[^\s\p{L}\p{N}]+`
	SplitQwen2  = `\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+`
	SplitQwen35 = `[\p{L}\p{M}]+|\p{N}| ?[^\s\p{L}\p{M}\p{N}]+`
	ModelBPE    = "BPE"
)

// The ranges of the bytes that bytes_to_unicode of GPT-2 keeps as their own character; the
// other bytes get the characters from ByteShift on.
//
// Revisions:
//   - 2026-12-30 14:41: initial creation
const (
	ByteFirst  = 33
	ByteLast   = 126
	LatinFirst = 161
	LatinSoft  = 173
	LatinLast  = 255
	ByteShift  = 256
)

// VocabOptions are the settings of the command vocab: the source, the tokenizer.json of
// SourceFile, the output file ("" for vocab/gpt2.bin or vocab/gpt4.bin), the folder of the
// downloads, the log, and the function of the progress values. NewVocabOptions makes them.
//
// Revisions:
//   - 2026-12-30 14:41: initial creation
//   - 2027-01-01 07:21: the progress values (prog)
type VocabOptions struct {
	source Source
	file   string
	out    string
	cache  string
	log    io.Writer
	prog   progress.Func
}

// NewVocabOptions gives the options of a vocabulary of the source: the output file in
// DefaultVocabDir, the downloads in DefaultCache, the log on standard output, no progress
// values.
//
// Revisions:
//   - 2026-12-30 14:41: initial creation
//   - 2027-01-01 07:21: no progress values
func NewVocabOptions(source Source) VocabOptions {
	return VocabOptions{
		source: source,
		file:   "",
		out:    "",
		cache:  DefaultCache(),
		log:    os.Stdout,
		prog:   nil,
	}
}

// WithProgress gives o with the function of the progress values: StepDownload, the bytes of
// the download; nil for none.
//
// Revisions:
//   - 2027-01-01 07:21: initial creation
func (o VocabOptions) WithProgress(f progress.Func) VocabOptions {
	o.prog = f

	return o
}

// WithFile gives o with the tokenizer.json of SourceFile.
//
// Revisions:
//   - 2026-12-30 14:41: initial creation
func (o VocabOptions) WithFile(path string) VocabOptions {
	o.file = path

	return o
}

// WithOut gives o with the output file.
//
// Revisions:
//   - 2026-12-30 14:41: initial creation
func (o VocabOptions) WithOut(path string) VocabOptions {
	o.out = path

	return o
}

// WithCache gives o with the folder of the downloads.
//
// Revisions:
//   - 2026-12-30 14:41: initial creation
func (o VocabOptions) WithCache(dir string) VocabOptions {
	o.cache = dir

	return o
}

// WithLog gives o with the writer of the log; nil for no log.
//
// Revisions:
//   - 2026-12-30 14:41: initial creation
func (o VocabOptions) WithLog(w io.Writer) VocabOptions {
	if w == nil {
		w = io.Discard
	}

	o.log = w

	return o
}

// ValidateVocab checks the options: a known source, a file only for SourceFile (and an
// output file for it), a cache folder.
//
// Revisions:
//   - 2026-12-30 14:41: initial creation
func ValidateVocab(o *VocabOptions) error {
	switch {
	case o.source != SourceGPT2 && o.source != SourceGPT4 && o.source != SourceFile:
		return fmt.Errorf("%w: source %q; give --gpt2, --gpt4 or --tokenizer=FILE",
			ErrOption, o.source)
	case (o.source == SourceFile) != (o.file != ""):
		return fmt.Errorf("%w: a tokenizer.json is only for the source %s, which needs "+
			"one", ErrOption, SourceFile)
	case o.source == SourceFile && o.out == "":
		return fmt.Errorf("%w: --tokenizer needs --out=FILE", ErrOption)
	case o.cache == "" || o.log == nil:
		return fmt.Errorf("%w: make the options with NewVocabOptions", ErrOption)
	}

	return nil
}

// RunVocab writes the vocabulary file of o. It stops when ctx ends.
//
// Revisions:
//   - 2026-12-30 14:41: initial creation
func RunVocab(ctx context.Context, o VocabOptions) error {
	if err := ValidateVocab(&o); err != nil {
		return err
	}

	kind, tokens, err := SourceTokens(ctx, &o)
	if err != nil {
		return err
	}

	v, err := tokenizer.NewVocab(kind, tokens)
	if err != nil {
		return fmt.Errorf("vocab: %w", err)
	}

	out := o.out
	if out == "" {
		out = filepath.Join(DefaultVocabDir, string(o.source)+".bin")
	}

	if err := os.MkdirAll(filepath.Dir(out), DirMode); err != nil {
		return fmt.Errorf("vocab: %w", err)
	}

	if err := v.Save(out); err != nil {
		return fmt.Errorf("vocab: %w", err)
	}

	_, _ = fmt.Fprintf(o.log, "wrote %s: %d tokens\n", out, v.Size())

	return nil
}

// VocabArgs is RunVocab for the command line: args are the options of the command vocab.
//
// Revisions:
//   - 2026-12-30 14:41: initial creation
func VocabArgs(ctx context.Context, args []string) error {
	opt, err := ParseVocab(args)
	if err != nil {
		return err
	}

	return RunVocab(ctx, opt)
}

// ParseVocab reads the options of the command vocab: one of --gpt2, --gpt4 and
// --tokenizer=FILE, and --out=FILE and --cache=DIR.
//
// Revisions:
//   - 2026-12-30 14:41: initial creation
func ParseVocab(args []string) (VocabOptions, error) {
	var (
		fs  = flag.NewFlagSet("vocab", flag.ContinueOnError)
		def = NewVocabOptions("")
	)

	// The flags: the source, then the files.
	var (
		gpt2  = fs.Bool("gpt2", false, "the GPT-2 vocabulary (tiktoken r50k_base)")
		gpt4  = fs.Bool("gpt4", false, "the GPT-4 vocabulary (tiktoken cl100k_base)")
		file  = fs.String("tokenizer", "", "a byte-level BPE tokenizer.json")
		out   = fs.String("out", "", "output file (default vocab/<gpt2 or gpt4>.bin)")
		cache = fs.String("cache", def.cache, "folder of the downloads")
	)

	if err := fs.Parse(args); err != nil {
		return def, fmt.Errorf("vocab: %w", err)
	}

	if fs.NArg() > 0 {
		return def, fmt.Errorf("%w: unexpected argument %q", ErrOption, fs.Arg(0))
	}

	source := PickSource(map[Source]bool{
		SourceGPT2: *gpt2,
		SourceGPT4: *gpt4,
		SourceFile: *file != "",
	})

	return NewVocabOptions(source).WithFile(*file).WithOut(*out).WithCache(*cache), nil
}

// PickSource gives the one source that the flags select; "" for none or more than one.
//
// No benchmark: three flags, one time.
//
// Revisions:
//   - 2026-12-30 14:41: initial creation
func PickSource(picked map[Source]bool) Source {
	var (
		source Source
		count  = 0
	)

	for s, on := range picked {
		if on {
			source = s
			count++
		}
	}

	if count != 1 {
		return ""
	}

	return source
}

// SourceTokens gives the kind and the tokens of the source of o.
//
// Revisions:
//   - 2026-12-30 14:41: initial creation
//   - 2026-12-31 15:21: the special tokens from specials.txt (TiktokenSpecials)
//   - 2027-01-01 07:21: the progress values of the download
func SourceTokens(ctx context.Context, o *VocabOptions) (tokenizer.Kind, [][]byte, error) {
	if o.source == SourceFile {
		data, err := os.ReadFile(o.file)
		if err != nil {
			return 0, nil, fmt.Errorf("vocab: %w", err)
		}

		return JSONTokens(data)
	}

	var (
		url, sum = R50kURL, R50kSum
		kind     = tokenizer.KindBytes
		family   = tokenizer.FamilyGPT2
	)

	if o.source == SourceGPT4 {
		url, sum = Cl100kURL, Cl100kSum
		kind, family = tokenizer.KindGPT4, tokenizer.FamilyGPT4
	}

	specials := TiktokenSpecials(family)

	var (
		path = filepath.Join(o.cache, filepath.Base(url))
		req  = download.NewRequest(url, path).WithSum(sum).WithLog(o.log).
			WithProgress(progress.NewReporter(o.prog))
	)

	if err := download.Get(ctx, req); err != nil {
		return 0, nil, fmt.Errorf("vocab: %w", err)
	}

	data, err := os.ReadFile(path)
	if err != nil {
		return 0, nil, fmt.Errorf("vocab: %w", err)
	}

	tokens, err := TiktokenTokens(data, specials)

	return kind, tokens, err
}

// TiktokenSpecials gives the special tokens of family f with a fixed id (specials.txt of
// package tokenizer) as id: text, for TiktokenTokens.
//
// No benchmark: a few tokens.
//
// Revisions:
//   - 2026-12-31 15:21: initial creation
func TiktokenSpecials(f tokenizer.Family) map[int]string {
	specials := map[int]string{}

	for _, s := range tokenizer.FamilySpecials(f) {
		if id, ok := s.ID(); ok {
			specials[int(id)] = s.Text()
		}
	}

	return specials
}

// TiktokenTokens gives the tokens of a BPE file of tiktoken (a line "<base64 bytes> <rank>"
// for each token) and of the special tokens (id: text), in the order of the ids. An id with
// no token gives an empty token, as token_list of tools/export.py.
//
// Benchmark: BenchmarkTiktokenTokens.
//
// Revisions:
//   - 2026-12-30 14:41: initial creation
func TiktokenTokens(data []byte, specials map[int]string) ([][]byte, error) {
	table := make(map[int][]byte, len(specials))

	for n, line := range bytes.Split(bytes.TrimSpace(data), []byte("\n")) {
		text, rank, ok := bytes.Cut(line, []byte(" "))
		id, err := strconv.Atoi(string(rank))

		tok, decErr := base64.StdEncoding.DecodeString(string(text))
		if !ok || err != nil || decErr != nil || id < 0 {
			return nil, fmt.Errorf("%w: tiktoken line %d: %q", ErrData, n+1, line)
		}

		table[id] = tok
	}

	for id, text := range specials {
		table[id] = []byte(text)
	}

	return TokenList(table), nil
}

// TokenList gives the tokens of a table of id and bytes in the order of the ids, from 0 to
// the largest id; an id with no token gives an empty token.
//
// Benchmark: BenchmarkTiktokenTokens.
//
// Revisions:
//   - 2026-12-30 14:41: initial creation
func TokenList(table map[int][]byte) [][]byte {
	last := -1
	for id := range table {
		last = max(last, id)
	}

	tokens := make([][]byte, last+1)
	for id, tok := range table {
		tokens[id] = tok
	}

	for i, tok := range tokens {
		if tok == nil {
			tokens[i] = []byte{}
		}
	}

	return tokens
}

// TokenizerJSON is the part of a tokenizer.json of Hugging Face that the command reads.
// The JSON names are those of the file.
//
// Revisions:
//   - 2026-12-30 14:41: initial creation
//
//nolint:tagliatelle // the names of tokenizer.json
type TokenizerJSON struct {
	Model struct {
		Type  string           `json:"type"`
		Vocab map[string]int32 `json:"vocab"`
	} `json:"model"`
	PreTokenizer json.RawMessage `json:"pre_tokenizer"`
	AddedTokens  []struct {
		ID      int    `json:"id"`
		Content string `json:"content"`
	} `json:"added_tokens"`
}

// JSONTokens gives the kind and the tokens of a byte-level BPE tokenizer.json: the split
// pattern in pre_tokenizer gives the kind (SplitGPT4, SplitQwen2, SplitQwen35), the
// characters of bytes_to_unicode give the bytes of a token, and the added tokens are their
// text.
//
// Benchmark: BenchmarkJSONTokens.
//
// Revisions:
//   - 2026-12-30 14:41: initial creation
func JSONTokens(data []byte) (tokenizer.Kind, [][]byte, error) {
	var tj TokenizerJSON
	if err := json.Unmarshal(data, &tj); err != nil {
		return 0, nil, fmt.Errorf("%w: tokenizer.json: %w", ErrData, err)
	}

	kind, ok := SplitKind(tj.PreTokenizer)
	if tj.Model.Type != ModelBPE || !ok {
		return 0, nil, fmt.Errorf("%w: tokenizer.json: not a BPE with a split pattern of "+
			"Llama 3 or Qwen", ErrData)
	}

	var (
		chars = ByteChars()
		table = make(map[int][]byte, len(tj.Model.Vocab)+len(tj.AddedTokens))
	)

	for text, id := range tj.Model.Vocab {
		tok, ok := CharBytes(chars, text)
		if !ok || id < 0 {
			return 0, nil, fmt.Errorf("%w: tokenizer.json: token %q", ErrData, text)
		}

		table[int(id)] = tok
	}

	for _, t := range tj.AddedTokens {
		table[t.ID] = []byte(t.Content)
	}

	return kind, TokenList(table), nil
}

// SplitKind gives the kind of the split pattern in the pre_tokenizer of a tokenizer.json:
// the kind whose part (SplitGPT4, ...) is in one of its strings; false for none or more
// than one.
//
// Benchmark: BenchmarkJSONTokens.
//
// Revisions:
//   - 2026-12-30 14:41: initial creation
func SplitKind(raw json.RawMessage) (tokenizer.Kind, bool) {
	var (
		tree  any
		kinds []tokenizer.Kind
		texts = []string{SplitGPT4, SplitQwen2, SplitQwen35}
		all   = []tokenizer.Kind{
			tokenizer.KindGPT4,
			tokenizer.KindQwen2,
			tokenizer.KindQwen35,
		}
	)

	if json.Unmarshal(raw, &tree) != nil {
		return 0, false
	}

	strs := Strings(tree, nil)

	for i, text := range texts {
		for _, s := range strs {
			if strings.Contains(s, text) {
				kinds = append(kinds, all[i])

				break
			}
		}
	}

	if len(kinds) != 1 {
		return 0, false
	}

	return kinds[0], true
}

// Strings adds all strings of a decoded JSON value to dst.
//
// Benchmark: BenchmarkJSONTokens.
//
// Revisions:
//   - 2026-12-30 14:41: initial creation
func Strings(v any, dst []string) []string {
	switch x := v.(type) {
	case string:
		dst = append(dst, x)
	case []any:
		for _, e := range x {
			dst = Strings(e, dst)
		}
	case map[string]any:
		for _, e := range x {
			dst = Strings(e, dst)
		}
	}

	return dst
}

// ByteChars gives the byte of each character of bytes_to_unicode of GPT-2: the bytes
// ByteFirst..ByteLast, LatinFirst..LatinLast without LatinSoft are their own character,
// the other bytes are ByteShift, ByteShift+1, ... in the order of the bytes.
//
// Benchmark: BenchmarkJSONTokens.
//
// Revisions:
//   - 2026-12-30 14:41: initial creation
func ByteChars() map[rune]byte {
	var (
		chars = make(map[rune]byte, ByteShift)
		next  = rune(ByteShift)
	)

	for b := range ByteShift {
		own := (b >= ByteFirst && b <= ByteLast) || (b >= LatinFirst && b <= LatinLast &&
			b != LatinSoft)
		if own {
			chars[rune(b)] = byte(b)

			continue
		}

		chars[next] = byte(b)
		next++
	}

	return chars
}

// CharBytes gives the bytes of a token text of a byte-level tokenizer.json; false for a
// character that is not in chars.
//
// Benchmark: BenchmarkJSONTokens.
//
// Revisions:
//   - 2026-12-30 14:41: initial creation
func CharBytes(chars map[rune]byte, text string) ([]byte, bool) {
	tok := make([]byte, 0, len(text))

	for _, r := range text {
		b, ok := chars[r]
		if !ok {
			return nil, false
		}

		tok = append(tok, b)
	}

	return tok, true
}

// GPT2Vocab gives the GPT-2 vocabulary of vocab_dir/gpt2.bin; it writes the file first
// when it is not there.
//
// Revisions:
//   - 2026-12-30 14:41: initial creation
//   - 2027-01-01 07:21: the progress values
func GPT2Vocab(ctx context.Context, o *Options) (*tokenizer.Vocab, error) {
	path := filepath.Join(o.vocabDir, string(SourceGPT2)+".bin")

	if _, err := os.Stat(path); err != nil {
		vo := NewVocabOptions(SourceGPT2).WithOut(path).WithCache(o.cache).WithLog(o.log).
			WithProgress(o.prog)
		if err := RunVocab(ctx, vo); err != nil {
			return nil, err
		}
	}

	v, err := tokenizer.LoadVocab(path)
	if err != nil {
		return nil, fmt.Errorf("prepare: %w", err)
	}

	return v, nil
}
