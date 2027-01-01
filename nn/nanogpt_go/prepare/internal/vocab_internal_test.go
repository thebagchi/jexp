package internal

import (
	"bytes"
	"context"
	"encoding/base64"
	"errors"
	"fmt"
	"maps"
	"reflect"
	"slices"
	"strings"
	"testing"

	"github.com/thebagchi/jexp/nn/nanogpt_go/internal/must"
	"github.com/thebagchi/jexp/nn/nanogpt_go/tokenizer"
)

// LlamaJSON is a small byte-level tokenizer.json with the split pattern of Llama 3:
// the tokens " " (Ġ), "a", " a", "é" (Ã©) and the added token "<|end|>" at id 5 (id 4 has
// no token). QwenJSON has the pattern of Qwen 2.
//
// Revisions:
//   - 2026-12-30 14:41: initial creation
const (
	LlamaJSON = `{"model": {"type": "BPE", "vocab": {"Ġ": 0, "a": 1, "Ġa": 2, "Ã©": 3}},
	"pre_tokenizer": {"type": "Sequence", "pretokenizers": [{"type": "Split", "pattern":
	{"Regex": "[^\\r\\n\\p{L}\\p{N}]?\\p{L}+|\\p{N}{1,3}| ?[^\\s\\p{L}\\p{N}]+` +
		`[\\r\\n]*|\\s+"}}, {"type": "ByteLevel"}]},
	"added_tokens": [{"id": 5, "content": "<|end|>"}]}`
	QwenJSON = `{"model": {"type": "BPE", "vocab": {"a": 0}}, "pre_tokenizer": {"type":
	"Split", "pattern": {"Regex": "[^\\r\\n\\p{L}\\p{N}]?\\p{L}+|\\p{N}| ` +
		`?[^\\s\\p{L}\\p{N}]+"}}, "added_tokens": []}`
)

// TestTiktokenTokens checks TiktokenTokens: the tokens in the order of the ranks, the
// special tokens, an empty token for an id without a token, ErrData for a bad line.
//
// Revisions:
//   - 2026-12-30 14:41: initial creation
func TestTiktokenTokens(t *testing.T) {
	t.Parallel()

	var (
		enc  = base64.StdEncoding.EncodeToString
		data = fmt.Sprintf("%s 1\n%s 0\n", enc([]byte("ab")), enc([]byte{0xff}))
		got  = must.Get(TiktokenTokens([]byte(data), map[int]string{3: EndOfText})).Of(t)
		want = [][]byte{{0xff}, []byte("ab"), {}, []byte(EndOfText)}
	)

	if !slices.EqualFunc(got, want, bytes.Equal) {
		t.Errorf("%q, want %q", got, want)
	}

	for _, bad := range []string{"YQ==", "YQ== x", "!!! 0", "YQ== -1"} {
		if _, err := TiktokenTokens([]byte(bad), nil); !errors.Is(err, ErrData) {
			t.Errorf("%q: %v, want ErrData", bad, err)
		}
	}
}

// TestTiktokenSpecials checks the special tokens of tiktoken from specials.txt: the ids of
// tiktoken_ext/openai_public.py, and GPT2EndOfText.
//
// Revisions:
//   - 2026-12-31 15:21: initial creation
func TestTiktokenSpecials(t *testing.T) {
	t.Parallel()

	var (
		gpt2 = TiktokenSpecials(tokenizer.FamilyGPT2)
		gpt4 = TiktokenSpecials(tokenizer.FamilyGPT4)
		want = map[int]string{
			100257: EndOfText,
			100258: "<|fim_prefix|>",
			100259: "<|fim_middle|>",
			100260: "<|fim_suffix|>",
			100276: "<|endofprompt|>",
		}
	)

	if len(gpt2) != 1 || gpt2[GPT2EndOfText] != EndOfText {
		t.Errorf("gpt2: got %v", gpt2)
	}

	if !maps.Equal(gpt4, want) {
		t.Errorf("gpt4: got %v", gpt4)
	}
}

// TestJSONTokens checks JSONTokens: the kind of the split pattern, the bytes of the
// characters of bytes_to_unicode, the added tokens, and ErrData for a model that is not a
// BPE, an unknown pattern and a character outside bytes_to_unicode.
//
// Revisions:
//   - 2026-12-30 14:41: initial creation
func TestJSONTokens(t *testing.T) {
	t.Parallel()

	kind, got, err := JSONTokens([]byte(LlamaJSON))
	want := [][]byte{
		[]byte(" "),
		[]byte("a"),
		[]byte(" a"),
		[]byte("é"),
		{},
		[]byte("<|end|>"),
	}

	if err != nil || kind != tokenizer.KindGPT4 || !slices.EqualFunc(got, want, bytes.Equal) {
		t.Errorf("Llama: %v, %d, %q", err, kind, got)
	}

	if kind, _, err := JSONTokens([]byte(QwenJSON)); err != nil ||
		kind != tokenizer.KindQwen2 {
		t.Errorf("Qwen: %v, %d", err, kind)
	}

	for name, data := range map[string]string{
		"not BPE":   strings.Replace(LlamaJSON, `"BPE"`, `"Unigram"`, 1),
		"pattern":   strings.Replace(LlamaJSON, `{1,3}`, `{1,4}`, 1),
		"character": strings.Replace(LlamaJSON, `"a": 1`, `"\u4e00": 1`, 1),
		"json":      "{",
	} {
		if _, _, err := JSONTokens([]byte(data)); !errors.Is(err, ErrData) {
			t.Errorf("%s: %v, want ErrData", name, err)
		}
	}
}

// TestByteChars checks ByteChars: 256 characters for the 256 bytes, the own character of
// "a", and Ġ (U+0120) for the space, Ā (U+0100) for the byte 0, as bytes_to_unicode.
//
// Revisions:
//   - 2026-12-30 14:41: initial creation
func TestByteChars(t *testing.T) {
	t.Parallel()

	var (
		chars = ByteChars()
		seen  = map[byte]bool{}
	)

	for _, b := range chars {
		seen[b] = true
	}

	if len(chars) != ByteShift || len(seen) != ByteShift || chars['a'] != 'a' ||
		chars['\u0120'] != ' ' || chars['\u0100'] != 0 || chars['\u00ad'] != 0 {
		t.Errorf("%d characters, %d bytes; a %d, Ġ %d, Ā %d", len(chars), len(seen),
			chars['a'], chars['\u0120'], chars['\u0100'])
	}
}

// TestVocabOptions checks ParseVocab and ValidateVocab: one source, --out for
// --tokenizer, no other argument, the zero VocabOptions; the flags give the options.
//
// Revisions:
//   - 2026-12-30 14:41: initial creation
//   - 2027-01-01 07:21: reflect.DeepEqual (the options have a function)
func TestVocabOptions(t *testing.T) {
	t.Parallel()

	for name, args := range map[string][]string{
		"none":     {},
		"two":      {"--gpt2", "--gpt4"},
		"file+gpt": {"--gpt2", "--tokenizer=t.json"},
		"no out":   {"--tokenizer=t.json"},
		"argument": {"--gpt2", "x"},
	} {
		o, err := ParseVocab(args)
		if err == nil {
			err = ValidateVocab(&o)
		}

		if !errors.Is(err, ErrOption) {
			t.Errorf("%s: %v, want ErrOption", name, err)
		}
	}

	var (
		args = []string{"--tokenizer=t.json", "--out=v.bin", "--cache=c"}
		o    = must.Get(ParseVocab(args)).Of(t)
		want = NewVocabOptions(SourceFile).WithFile("t.json").WithOut("v.bin").
			WithCache("c")
		gpt2 = NewVocabOptions(SourceGPT2).WithFile("t.json")
	)

	if !reflect.DeepEqual(o, want) {
		t.Errorf("%+v, want %+v", o, want)
	}

	if err := RunVocab(context.Background(), gpt2); !errors.Is(err, ErrOption) {
		t.Errorf("WithFile for gpt2: %v, want ErrOption", err)
	}

	var zero VocabOptions
	if err := RunVocab(context.Background(), zero); !errors.Is(err, ErrOption) {
		t.Errorf("zero VocabOptions: %v, want ErrOption", err)
	}
}

// BenchmarkTiktokenTokens measures TiktokenTokens on 64 Ki lines.
//
// Revisions:
//   - 2026-12-30 14:41: initial creation
func BenchmarkTiktokenTokens(b *testing.B) {
	var sb strings.Builder

	for i := range 1 << 16 {
		fmt.Fprintf(&sb, "%s %d\n", base64.StdEncoding.EncodeToString(fmt.Appendf(nil,
			"tok%d", i)), i)
	}

	data := []byte(sb.String())
	b.SetBytes(int64(len(data)))

	for b.Loop() {
		_ = must.Get(TiktokenTokens(data, nil)).Of(b)
	}
}

// BenchmarkJSONTokens measures JSONTokens on a tokenizer.json of 64 Ki tokens.
//
// Revisions:
//   - 2026-12-30 14:41: initial creation
func BenchmarkJSONTokens(b *testing.B) {
	var sb strings.Builder

	sb.WriteString(`{"model": {"type": "BPE", "vocab": {`)

	for i := range 1 << 16 {
		if i > 0 {
			sb.WriteString(", ")
		}

		fmt.Fprintf(&sb, `"Ġtok%d": %d`, i, i)
	}

	_, rest, _ := strings.Cut(LlamaJSON, `"Ã©": 3}`)
	sb.WriteString("}" + rest)

	data := []byte(sb.String())
	b.SetBytes(int64(len(data)))

	for b.Loop() {
		if _, _, err := JSONTokens(data); err != nil {
			b.Fatal(err)
		}
	}
}
