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
const (
	TokBPE  = "gpt2"
	TokNone = "none"
)

// The token types of llama.cpp (llama_token_type).
const (
	TokenNormal  int32 = 1
	TokenControl int32 = 3
	TokenUnused  int32 = 5
)

// EndOfText is the token between two documents; PadFormat is the text of the tokens that
// fill the vocabulary up to vocab_size.
const (
	EndOfText = "<|endoftext|>"
	PadFormat = "[PAD%d]"
)

// The byte-to-unicode form of GPT-2: the bytes PrintFirst..PrintLast, LatinFirst..
// LatinMid and LatinNext..LatinLast are their own character; the other bytes are the
// characters from ByteShift on, in the order of the bytes.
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

// PreNames gives tokenizer.ggml.pre for each byte-level BPE kind.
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

// RuneBytes gives the byte of each character of the byte-to-unicode form.
//
// Benchmark: BenchmarkVocab.
func RuneBytes() map[rune]byte {
	bytes := make(map[rune]byte, ByteCount)

	for b, r := range ByteRunes() {
		bytes[r] = byte(b)
	}

	return bytes
}

// ToUnicode gives the byte-to-unicode form of the bytes of a token.
//
// Benchmark: BenchmarkVocab.
func ToUnicode(runes *[ByteCount]rune, tok []byte) string {
	var b strings.Builder

	for _, c := range tok {
		b.WriteRune(runes[c])
	}

	return b.String()
}

// FromUnicode gives the bytes of a token in the byte-to-unicode form; false if a character
// is not in the form.
//
// Benchmark: BenchmarkVocab.
func FromUnicode(bytes map[rune]byte, s string) ([]byte, bool) {
	out := make([]byte, 0, utf8.RuneCountInString(s))

	for _, r := range s {
		c, ok := bytes[r]
		if !ok {
			return nil, false
		}

		out = append(out, c)
	}

	return out, true
}

// SetVocabKeys sets the keys of the vocabulary, with tokens up to vocabSize (the padding
// tokens of a model with a larger vocab_size).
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
	b.Set(KeyMerges, Merges(vocab))
	b.Set(KeyAddBOS, false)

	for id, tok := range tokens {
		if tok == EndOfText {
			b.Set(KeyBOS, uint32(id))
			b.Set(KeyEOS, uint32(id))
		}
	}
}

// TokenList gives the text and the type of each token id below vocabSize.
//
// Benchmark: BenchmarkVocab.
func TokenList(vocab *tokenizer.Vocab, vocabSize int) ([]string, []int32) {
	var (
		runes  = ByteRunes()
		tokens = make([]string, vocabSize)
		types  = make([]int32, vocabSize)
	)

	for id := range vocabSize {
		switch {
		case id >= vocab.Size():
			tokens[id], types[id] = fmt.Sprintf(PadFormat, id), TokenUnused
		case string(vocab.Token(id)) == EndOfText:
			tokens[id], types[id] = EndOfText, TokenControl
		default:
			tokens[id], types[id] = ToUnicode(&runes, vocab.Token(id)), TokenNormal
		}
	}

	return tokens, types
}

// Merges gives the merge rules "left right" in the order of the token ids: each pair of
// tokens that makes a token, as the encoder of package tokenizer joins them.
//
// Benchmark: BenchmarkVocab.
func Merges(vocab *tokenizer.Vocab) []string {
	var (
		runes = ByteRunes()
		index = make(map[string]bool, vocab.Size())
	)

	for id := range vocab.Size() {
		index[string(vocab.Token(id))] = true
	}

	var merges []string

	for id := range vocab.Size() {
		tok := vocab.Token(id)
		if string(tok) == EndOfText {
			continue
		}

		for cut := 1; cut < len(tok); cut++ {
			if index[string(tok[:cut])] && index[string(tok[cut:])] {
				merges = append(merges, ToUnicode(&runes, tok[:cut])+" "+
					ToUnicode(&runes, tok[cut:]))
			}
		}
	}

	return merges
}

// LoadVocab gives the vocabulary of an open GGUF file: the key nanogpt_go.vocab, or the
// tokens of a byte-level BPE whose token ids are in the order of the merge rules.
func LoadVocab(g *File) (*tokenizer.Vocab, error) {
	if v, ok := g.Value(KeyNanoVocab); ok {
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
func BPEVocab(g *File) (*tokenizer.Vocab, error) {
	model, _ := g.String(KeyTokModel)
	pre, _ := g.String(KeyTokPre)

	kind, ok := PreKinds()[pre]
	if model != TokBPE || !ok {
		return nil, fmt.Errorf("%w: tokenizer %q, pre-tokenizer %q", ErrModel, model, pre)
	}

	names, ok := g.Strings(KeyTokens)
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
func TokenBytes(g *File, names []string) ([][]byte, error) {
	types, _ := g.Value(KeyTokenTypes)
	typeOf, _ := types.([]int32)

	var (
		bytes  = RuneBytes()
		tokens = make([][]byte, len(names))
	)

	for id, name := range names {
		typ := TokenNormal
		if id < len(typeOf) {
			typ = typeOf[id]
		}

		switch typ {
		case TokenUnused:
			tokens[id] = nil
		case TokenControl:
			tokens[id] = []byte(name)
		default:
			tok, ok := FromUnicode(bytes, name)
			if !ok {
				return nil, fmt.Errorf(
					"%w: token %d %q is not in the byte-to-unicode form",
					ErrModel,
					id,
					name,
				)
			}

			tokens[id] = tok
		}
	}

	return tokens, nil
}

// CheckMergeOrder makes sure that the merge rules make tokens in the order of their ids:
// package tokenizer uses the token id as the rank of a pair.
//
// Benchmark: BenchmarkVocab.
func CheckMergeOrder(g *File, names []string) error {
	merges, _ := g.Strings(KeyMerges)
	id := make(map[string]int, len(names))

	for i, name := range names {
		id[name] = i
	}

	last := -1

	for rank, merge := range merges {
		left, right, ok := strings.Cut(merge, " ")
		made, known := id[left+right]

		if !ok || !known || made < last {
			return fmt.Errorf(
				"%w: merge rule %d %q is not in the order of the token ids",
				ErrModel,
				rank,
				merge,
			)
		}

		last = made
	}

	return nil
}
