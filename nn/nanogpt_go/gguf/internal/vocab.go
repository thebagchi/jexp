package internal

// The vocabulary in a GGUF file. llama.cpp reads the byte-level BPE kinds of package
// tokenizer as tokenizer.ggml.model "gpt2": the text of each token in the byte-to-unicode
// form of GPT-2, and the merge rules. The other kinds get "none": llama.cpp cannot encode
// text with them. The key nanogpt_go.vocab has the vocabulary file of each kind, for Load.

import (
	"fmt"
	"strings"
	"unicode/utf8"

	"github.com/thebagchi/jexp/nn/nanogpt_go/tokenizer"
)

// The keys of the vocabulary.
//
// Revisions:
//   - 2026-12-19 00:19: initial creation
const (
	KeyTokModel   = "tokenizer.ggml.model"
	KeyTokPre     = "tokenizer.ggml.pre"
	KeyTokens     = "tokenizer.ggml.tokens"     //nolint:gosec // a key name, no password
	KeyTokenTypes = "tokenizer.ggml.token_type" //nolint:gosec // a key name, no password
	KeyMerges     = "tokenizer.ggml.merges"
	KeyBOS        = "tokenizer.ggml.bos_token_id"
	KeyEOS        = "tokenizer.ggml.eos_token_id"
	KeyAddBOS     = "tokenizer.ggml.add_bos_token"
)

// The values of tokenizer.ggml.model: TokBPE for a byte-level BPE, TokNone for a vocabulary
// that llama.cpp cannot use.
//
// Revisions:
//   - 2026-12-19 00:19: initial creation
const (
	TokBPE  = "gpt2"
	TokNone = "none"
)

// TokenRoom is the start capacity of the token buffer of TokenList: the longest token of
// GPT-2 has 128 bytes, so that the buffer does not grow.
//
// Revisions:
//   - 2026-12-29 09:00: initial creation
const (
	TokenRoom = 128
)

// The token types of llama.cpp (llama_token_type).
//
// Revisions:
//   - 2026-12-19 00:19: initial creation
const (
	TokenNormal  int32 = 1
	TokenControl int32 = 3
	TokenUnused  int32 = 5
)

// EndOfText is the token between two documents; PadFormat is the text of the tokens that
// fill the vocabulary up to vocab_size.
//
// Revisions:
//   - 2026-12-19 00:19: initial creation
const (
	EndOfText = "<|endoftext|>"
	PadFormat = "[PAD%d]"
)

// The byte-to-unicode form of GPT-2: the bytes PrintFirst..PrintLast, LatinFirst..
// LatinMid and LatinNext..LatinLast are their own character; the other bytes are the
// characters from ByteShift on, in the order of the bytes.
//
// Revisions:
//   - 2026-12-19 00:19: initial creation
const (
	PrintFirst = '!'
	PrintLast  = '~'
	LatinFirst = '¡'
	LatinMid   = '¬'
	LatinNext  = '®'
	LatinLast  = 'ÿ'
	ByteShift  = 256
	ByteCount  = 256
)

// RuneCount is more than each character of the byte-to-unicode form: 68 bytes are not their
// own character. NoByte is the mark of a character that is not in the form.
//
// Revisions:
//   - 2026-12-21 06:37: initial creation
const (
	RuneCount = ByteShift + 68
	NoByte    = -1
)

// PreNames gives tokenizer.ggml.pre for each byte-level BPE kind.
//
// Revisions:
//   - 2026-12-19 00:19: initial creation
func PreNames() map[tokenizer.Kind]string {
	return map[tokenizer.Kind]string{
		tokenizer.KindBytes:  "gpt-2",
		tokenizer.KindGPT4:   "llama-bpe",
		tokenizer.KindQwen2:  "qwen2",
		tokenizer.KindQwen35: "qwen35",
	}
}

// PreKinds gives the kind of each tokenizer.ggml.pre that Load can use without the key
// nanogpt_go.vocab.
//
// Revisions:
//   - 2026-12-19 00:19: initial creation
func PreKinds() map[string]tokenizer.Kind {
	return map[string]tokenizer.Kind{
		"gpt-2":     tokenizer.KindBytes,
		"default":   tokenizer.KindBytes,
		"llama-bpe": tokenizer.KindGPT4,
		"llama3":    tokenizer.KindGPT4,
		"llama-v3":  tokenizer.KindGPT4,
		"qwen2":     tokenizer.KindQwen2,
		"qwen35":    tokenizer.KindQwen35,
	}
}

// ByteRunes gives the character of each byte in the byte-to-unicode form of GPT-2.
//
// Benchmark: BenchmarkVocab.
//
// Revisions:
//   - 2026-12-19 00:19: initial creation
//   - 2026-12-19 21:41: a benchmark for each function, convention check
func ByteRunes() [ByteCount]rune {
	var runes [ByteCount]rune

	next := rune(ByteShift)

	for b := range ByteCount {
		r := rune(b)

		if (r >= PrintFirst && r <= PrintLast) || (r >= LatinFirst && r <= LatinMid) ||
			(r >= LatinNext && r <= LatinLast) {
			runes[b] = r

			continue
		}

		runes[b] = next
		next++
	}

	return runes
}

// RuneBytes gives the byte of each character of the byte-to-unicode form, or NoByte.
//
// Benchmark: BenchmarkVocab.
//
// Revisions:
//   - 2026-12-19 00:19: initial creation
//   - 2026-12-19 21:41: a benchmark for each function, convention check
//   - 2026-12-21 06:37: read and write the vocabulary of GGUF files faster
func RuneBytes() [RuneCount]int16 {
	var bytes [RuneCount]int16

	for r := range bytes {
		bytes[r] = NoByte
	}

	for b, r := range ByteRunes() {
		bytes[r] = int16(b)
	}

	return bytes
}

// AppendUnicode adds the byte-to-unicode form of the bytes of a token to buf.
//
// Benchmark: BenchmarkVocab.
//
// Revisions:
//   - 2026-12-19 00:19: initial creation
//   - 2026-12-19 21:41: a benchmark for each function, convention check
//   - 2026-12-21 06:37: read and write the vocabulary of GGUF files faster
func AppendUnicode(buf []byte, runes *[ByteCount]rune, tok []byte) []byte {
	for _, c := range tok {
		buf = utf8.AppendRune(buf, runes[c])
	}

	return buf
}

// AppendBytes adds the bytes of a token in the byte-to-unicode form to buf; false if a
// character is not in the form.
//
// Benchmark: BenchmarkVocab.
//
// Revisions:
//   - 2026-12-21 06:37: initial creation
func AppendBytes(buf []byte, bytes *[RuneCount]int16, s string) ([]byte, bool) {
	for _, r := range s {
		if r >= RuneCount || bytes[r] == NoByte {
			return buf, false
		}

		buf = append(buf, byte(bytes[r])) //nolint:gosec // 0 to 255
	}

	return buf, true
}

// SetVocabKeys sets the keys of the vocabulary, with tokens up to vocabSize (the padding
// tokens of a model with a larger vocab_size).
//
// The start of a document (Vocab.DocumentStart) is the BOS token, the special token with
// RoleDocEnd the EOS token (both <|endoftext|> for GPT-2).
//
// Revisions:
//   - 2026-12-19 00:19: initial creation
//   - 2026-12-21 06:37: read and write the vocabulary of GGUF files faster
//   - 2026-12-31 16:04: BOS and EOS from the special tokens of the vocabulary
func SetVocabKeys(b *Builder, vocab *tokenizer.Vocab, vocabSize int) {
	b.Set(KeyNanoVocab, vocab.Bytes())

	pre, ok := PreNames()[vocab.Kind()]
	if !ok {
		b.Set(KeyTokModel, TokNone)

		return
	}

	tokens, types := TokenList(vocab, vocabSize)

	b.Set(KeyTokModel, TokBPE)
	b.Set(KeyTokPre, pre)
	b.Set(KeyTokens, tokens)
	b.Set(KeyTokenTypes, types)
	b.Set(KeyMerges, Merges(vocab, tokens))
	b.Set(KeyAddBOS, false)

	if id, ok := vocab.DocumentStart(); ok {
		b.Set(KeyBOS, uint32(id)) //nolint:gosec // a token id
	}

	if id, ok := vocab.Special(tokenizer.RoleDocEnd); ok {
		b.Set(KeyEOS, uint32(id)) //nolint:gosec // a token id
	}
}

// TokenList gives the text and the type of each token id below vocabSize.
//
// Benchmark: BenchmarkVocab.
//
// Revisions:
//   - 2026-12-19 00:19: initial creation
//   - 2026-12-19 10:31: quantized matrices, Q1_0, SWAR decoders, var blocks
//   - 2026-12-19 21:41: a benchmark for each function, convention check
//   - 2026-12-21 06:37: read and write the vocabulary of GGUF files faster
//   - 2026-12-28 15:00: the tokens through AppendToken (one buffer)
//   - 2026-12-29 09:00: the buffer with TokenRoom (no growth)
//   - 2026-12-31 16:04: each special token is a control token
func TokenList(vocab *tokenizer.Vocab, vocabSize int) ([]string, []int32) {
	var (
		runes = ByteRunes()
		list  = NewTextList(vocabSize)
		types = make([]int32, vocabSize)
		tok   = make([]byte, 0, TokenRoom)
		ok    bool
	)

	for id := range vocabSize {
		tok, ok = vocab.AppendToken(tok[:0], id)

		switch {
		case !ok:
			list.buf, types[id] = fmt.Appendf(list.buf, PadFormat, id), TokenUnused
		case vocab.IsSpecial(id):
			list.buf, types[id] = append(list.buf, tok...), TokenControl
		default:
			list.buf = AppendUnicode(list.buf, &runes, tok)
			types[id] = TokenNormal
		}

		list.End()
	}

	return list.Strings(), types
}

// Merges gives the merge rules "left right" in the order of the token ids: each pair of
// tokens that makes a token, as the encoder of package tokenizer joins them. names has the
// text of each token (TokenList).
//
// Benchmark: BenchmarkVocab.
//
// Revisions:
//   - 2026-12-19 00:19: initial creation
//   - 2026-12-19 10:31: quantized matrices, Q1_0, SWAR decoders, var blocks
//   - 2026-12-19 21:41: a benchmark for each function, convention check
//   - 2026-12-21 06:37: read and write the vocabulary of GGUF files faster
//   - 2026-12-31 16:04: no merge for a special token
func Merges(vocab *tokenizer.Vocab, names []string) []string {
	var (
		merges = vocab.Merges()
		list   = NewTextList(len(merges))
	)

	for _, m := range merges {
		if vocab.IsSpecial(m.Made()) {
			continue
		}

		list.buf = append(list.buf, names[m.Left()]...)
		list.buf = append(list.buf, ' ')
		list.buf = append(list.buf, names[m.Right()]...)
		list.End()
	}

	return list.Strings()
}

// LoadVocab gives the vocabulary of an open GGUF file: the key nanogpt_go.vocab, or the
// tokens of a byte-level BPE whose token ids are in the order of the merge rules.
//
// Revisions:
//   - 2026-12-19 00:19: initial creation
//   - 2026-12-29 09:00: the values without a copy (ValueOf, StringsOf)
func LoadVocab(g *File) (*tokenizer.Vocab, error) {
	if v, ok := ValueOf(g, KeyNanoVocab); ok {
		raw, ok := v.([]uint8)
		if !ok {
			return nil, fmt.Errorf(
				"%w: key %s is not a byte array",
				ErrFormat,
				KeyNanoVocab,
			)
		}

		vocab, err := tokenizer.ParseVocab(raw)
		if err != nil {
			return nil, fmt.Errorf("key %s: %w", KeyNanoVocab, err)
		}

		return vocab, nil
	}

	return BPEVocab(g)
}

// BPEVocab makes the vocabulary from the tokens of a byte-level BPE.
//
// Revisions:
//   - 2026-12-19 00:19: initial creation
//   - 2026-12-29 09:00: the values without a copy (ValueOf, StringsOf)
func BPEVocab(g *File) (*tokenizer.Vocab, error) {
	model, _ := g.String(KeyTokModel)
	pre, _ := g.String(KeyTokPre)

	kind, ok := PreKinds()[pre]
	if model != TokBPE || !ok {
		return nil, fmt.Errorf("%w: tokenizer %q, pre-tokenizer %q", ErrModel, model, pre)
	}

	names, ok := StringsOf(g, KeyTokens)
	if !ok {
		return nil, fmt.Errorf("%w: key %s", ErrMissing, KeyTokens)
	}

	tokens, err := TokenBytes(g, names)
	if err != nil {
		return nil, err
	}

	if err := CheckMergeOrder(g, names); err != nil {
		return nil, err
	}

	vocab, err := tokenizer.NewVocab(kind, tokens)
	if err != nil {
		return nil, fmt.Errorf("make the vocabulary: %w", err)
	}

	return vocab, nil
}

// TokenBytes gives the bytes of each token. A control token keeps its text; an unused token
// has no text.
//
// Benchmark: BenchmarkVocab.
//
// Revisions:
//   - 2026-12-19 00:19: initial creation
//   - 2026-12-19 10:31: quantized matrices, Q1_0, SWAR decoders, var blocks
//   - 2026-12-19 21:41: a benchmark for each function, convention check
//   - 2026-12-21 06:37: read and write the vocabulary of GGUF files faster
//   - 2026-12-29 09:00: the values without a copy (ValueOf, StringsOf)
func TokenBytes(g *File, names []string) ([][]byte, error) {
	types, _ := ValueOf(g, KeyTokenTypes)
	typeOf, _ := types.([]int32)

	size := 0
	for _, name := range names {
		size += len(name)
	}

	var (
		bytes  = RuneBytes()
		tokens = make([][]byte, len(names))
		buf    = make([]byte, 0, size) // a token has not more bytes than its name
	)

	for id, name := range names {
		typ := TokenNormal
		if id < len(typeOf) {
			typ = typeOf[id]
		}

		at, ok := len(buf), true

		switch typ {
		case TokenUnused:
			continue
		case TokenControl:
			buf = append(buf, name...)
		default:
			buf, ok = AppendBytes(buf, &bytes, name)
		}

		if !ok {
			return nil, fmt.Errorf(
				"%w: token %d %q is not in the byte-to-unicode form",
				ErrModel,
				id,
				name,
			)
		}

		// The capacity ends at the token: an append to it does not change the next one.
		tokens[id] = buf[at:len(buf):len(buf)]
	}

	return tokens, nil
}

// CheckMergeOrder makes sure that the merge rules make tokens in the order of their ids:
// package tokenizer uses the token id as the rank of a pair. Thus the token of a rule is the
// token of the rule before it, or a later one, and one pass over names finds all of them.
//
// Benchmark: BenchmarkVocab.
//
// Revisions:
//   - 2026-12-19 00:19: initial creation
//   - 2026-12-19 21:41: a benchmark for each function, convention check
//   - 2026-12-21 06:37: read and write the vocabulary of GGUF files faster
//   - 2026-12-29 09:00: the values without a copy (ValueOf, StringsOf)
func CheckMergeOrder(g *File, names []string) error {
	merges, _ := StringsOf(g, KeyMerges)
	made := 0

	for rank, merge := range merges {
		left, right, ok := strings.Cut(merge, " ")
		for ok && made < len(names) && !IsJoin(names[made], left, right) {
			made++
		}

		if !ok || made == len(names) {
			return fmt.Errorf(
				"%w: merge rule %d %q is not in the order of the token ids",
				ErrModel,
				rank,
				merge,
			)
		}
	}

	return nil
}

// IsJoin tells if name is left and then right.
//
// Revisions:
//   - 2026-12-21 06:37: initial creation
func IsJoin(name, left, right string) bool {
	return len(name) == len(left)+len(right) && strings.HasPrefix(name, left) &&
		strings.HasSuffix(name, right)
}
