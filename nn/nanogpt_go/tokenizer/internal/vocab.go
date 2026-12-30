// Package internal is the code of package tokenizer.
package internal

// The vocabulary file (from Train or from tools/export.py vocab), little-endian:
//
//	int32 magic, int32 version, int32 kind, int32 count
//	for each token: uint16 length, then the bytes of the token text
//	for KindUnigram, KindWordPiece and KindSuperBPE: for each token float32 value
//
// The kinds of vocabulary:
//
//   - KindChars: each token is one character (meta.pkl of a character data set).
//   - KindBytes: the byte-level BPE of GPT-2 (bpe.go). A token is a sequence of bytes, not
//     always a full UTF-8 character. The tokens are in the order of their merge ranks.
//   - KindSentenceBPE: the BPE of SentencePiece (bpe.go). It joins characters.
//   - KindUnigram: the Unigram model of SentencePiece (unigram.go). The value of a token is
//     the logarithm of its probability.
//   - KindWordPiece: the WordPiece of BERT (wordpiece.go). The value is 1 for a token that
//     is only for the inside of a word ("##" in BERT).
//   - KindSuperBPE: the SuperBPE of Liu et al. (sbpe.go). The value is 1 for a token of
//     stage 2, which can have more than one word.
//   - KindGPT4, KindQwen2 and KindQwen35: the BPE of KindBytes with different rules for the
//     split into pieces (split_gpt4.go): GPT-4 and Llama 3, Qwen 2 and 3, and Qwen 3.5.
//
// All kinds other than KindChars have the 256 bytes as their first tokens, thus they can
// encode all texts.

import (
	"bytes"
	"encoding/binary"
	"errors"
	"fmt"
	"io"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"unicode/utf8"

	"github.com/thebagchi/jexp/nn/nanogpt_go/internal/fileio"
)

// The kinds of vocabulary.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
//   - 2026-12-18 00:17: Add SuperBPE and the GPT-4 and Qwen split rules
const (
	KindChars Kind = iota
	KindBytes
	KindSentenceBPE
	KindUnigram
	KindWordPiece
	KindSuperBPE
	KindGPT4
	KindQwen2
	KindQwen35
)

// VocabMagic and VocabVersion are the first two values of a vocabulary file.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
const (
	VocabMagic   = 20261212
	VocabVersion = 1
)

// ErrVocabFile is the error for a file that is not a vocabulary file of this version.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
var (
	ErrVocabFile = errors.New("not a nanogpt_go vocabulary file")
)

// ErrUnknownChar is the error for a character or a byte that is not in the vocabulary;
// ErrEmpty for the encoder of a Vocab that LoadVocab, ParseVocab, NewVocab or Train did not
// make (the zero Vocab).
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
//   - 2026-12-28 15:00: ErrEmpty
var (
	ErrUnknownChar = errors.New("character is not in the vocabulary")
	ErrEmpty       = errors.New("empty vocabulary: make it with LoadVocab or Train")
)

// Kind is the kind of tokens of a vocabulary.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
type Kind int32

// Model is the encoder of a kind of vocabulary.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
type Model interface {
	// Append adds the token ids of a text to ids.
	Append(ids []int32, text string) ([]int32, error)
}

// Vocab is a vocabulary: the text of each token id, and for some kinds its value.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
type Vocab struct {
	tokens [][]byte
	values []float32
	index  map[string]int32
	kind   Kind
	model  Model
}

// VocabHeaderLen is the number of int32 values in the header of a vocabulary file.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
const (
	VocabHeaderLen = 4
)

// TokenLenBytes is the number of bytes of the length before each token in a vocabulary file.
//
// Revisions:
//   - 2026-12-20 20:26: initial creation
const (
	TokenLenBytes = 2
)

// VocabDir is the folder of the vocabulary files; Gpt2Vocab is the name of the vocabulary of
// a data set without its own vocabulary file.
//
// Revisions:
//   - 2026-12-19 00:19: initial creation
const (
	VocabDir  = "vocab"
	Gpt2Vocab = "gpt2"
)

// VocabMode is the mode of a new vocabulary file.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
const (
	VocabMode = 0o644
)

// VocabHeader is the start of a vocabulary file.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
type VocabHeader struct {
	magic, version int32
	kind           Kind
	count          int32
}

// LoadVocab reads a vocabulary file.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
//   - 2026-12-20 20:26: faster char encode, decode and vocabulary file
func LoadVocab(path string) (*Vocab, error) {
	data, err := os.ReadFile(path)
	if err != nil {
		return nil, fmt.Errorf("load the vocabulary: %w", err)
	}

	v, err := ReadVocab(data)
	if err != nil {
		return nil, fmt.Errorf("%s: %w", path, err)
	}

	return v, nil
}

// ParseVocab reads a vocabulary from the content of a vocabulary file. The vocabulary has a
// copy of data.
//
// Revisions:
//   - 2026-12-19 00:19: initial creation
//   - 2026-12-20 20:26: faster char encode, decode and vocabulary file
func ParseVocab(data []byte) (*Vocab, error) {
	return ReadVocab(bytes.Clone(data))
}

// ReadVocab reads the content of a vocabulary file. The tokens are parts of data, thus data
// must not change after this.
//
// Benchmark: BenchmarkVocabFile.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
//   - 2026-12-19 21:41: a benchmark for each function, convention check
//   - 2026-12-20 20:26: faster char encode, decode and vocabulary file
func ReadVocab(data []byte) (*Vocab, error) {
	var raw [VocabHeaderLen]int32

	n, err := binary.Decode(data, binary.LittleEndian, &raw)
	if err != nil {
		return nil, fmt.Errorf("read the header: %w", io.ErrUnexpectedEOF)
	}

	h := VocabHeader{magic: raw[0], version: raw[1], kind: Kind(raw[2]), count: raw[3]}

	if h.magic != VocabMagic || h.version != VocabVersion || h.count < 0 {
		return nil, ErrVocabFile
	}

	tokens, rest, err := SplitTokens(data[n:], int(h.count))
	if err != nil {
		return nil, err
	}

	var values []float32

	if h.kind.HasValues() {
		values = make([]float32, h.count)
		if _, err := binary.Decode(rest, binary.LittleEndian, values); err != nil {
			return nil, fmt.Errorf("read the values: %w", io.ErrUnexpectedEOF)
		}
	}

	return NewVocab(h.kind, tokens, values)
}

// SplitTokens gives the tokens at the start of data, and the data after them. Each token has
// its length before it. The tokens are parts of data.
//
// Benchmark: BenchmarkVocabFile.
//
// Revisions:
//   - 2026-12-20 20:26: initial creation
func SplitTokens(data []byte, count int) ([][]byte, []byte, error) {
	// A damaged file can have a very large count: do not make a list for it.
	if count > len(data)/TokenLenBytes {
		return nil, nil, fmt.Errorf("%d tokens: %w", count, io.ErrUnexpectedEOF)
	}

	tokens := make([][]byte, count)

	for i := range tokens {
		if len(data) < TokenLenBytes {
			return nil, nil, fmt.Errorf("token %d: read the length: %w", i,
				io.ErrUnexpectedEOF)
		}

		end := TokenLenBytes + int(binary.LittleEndian.Uint16(data))
		if len(data) < end {
			return nil, nil, fmt.Errorf("token %d: read the bytes: %w", i,
				io.ErrUnexpectedEOF)
		}

		// The capacity ends at the token: an append to it does not change the next one.
		tokens[i], data = data[TokenLenBytes:end:end], data[end:]
	}

	return tokens, data, nil
}

// HasValues tells if each token of this kind has a value.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
//   - 2026-12-18 00:17: Add SuperBPE and the GPT-4 and Qwen split rules
func (k Kind) HasValues() bool {
	return k == KindUnigram || k == KindWordPiece || k == KindSuperBPE
}

// IsBytes tells if the kind is a byte-level BPE in one stage.
//
// Revisions:
//   - 2026-12-18 00:17: initial creation
func (k Kind) IsBytes() bool {
	return k == KindBytes || RuleOf(k).Modern()
}

// NewTokens makes a vocabulary without its encoder.
//
// Benchmark: BenchmarkNewVocab.
//
// Revisions:
//   - 2026-12-20 20:39: initial creation
func NewTokens(kind Kind, tokens [][]byte, values []float32) *Vocab {
	v := &Vocab{
		tokens: tokens,
		values: values,
		index:  make(map[string]int32, len(tokens)),
		kind:   kind,
		model:  nil,
	}

	for i, text := range Texts(tokens) {
		v.index[text] = int32(i)
	}

	return v
}

// NewVocab makes a vocabulary and its encoder from the tokens, and from their values if
// the kind has values.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
//   - 2026-12-18 00:17: Add SuperBPE and the GPT-4 and Qwen split rules
//   - 2026-12-20 20:26: faster char encode, decode and vocabulary file
//   - 2026-12-20 20:39: build the vocabulary faster
func NewVocab(kind Kind, tokens [][]byte, values []float32) (*Vocab, error) {
	var (
		v   = NewTokens(kind, tokens, values)
		err error
	)

	switch kind {
	case KindChars:
		v.model = NewChars(v.index)
	case KindBytes, KindSentenceBPE, KindGPT4, KindQwen2, KindQwen35:
		v.model, err = NewBPE(v)
	case KindUnigram:
		v.model, err = NewUnigram(v)
	case KindWordPiece:
		v.model, err = NewWordPiece(v)
	case KindSuperBPE:
		v.model, err = NewSuperBPE(v)
	default:
		err = fmt.Errorf("%w: kind %d", ErrVocabFile, kind)
	}

	if err != nil {
		return nil, err
	}

	return v, nil
}

// Save writes a vocabulary file.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
//   - 2026-12-19 00:19: GGUF export and inference
//   - 2026-12-28 08:00: the file through a temporary file (fileio)
func (v *Vocab) Save(path string) error {
	if err := fileio.WriteBytes(path, VocabMode, v.Bytes()); err != nil {
		return fmt.Errorf("save the vocabulary: %w", err)
	}

	return nil
}

// Bytes gives the content of the vocabulary file.
//
// Benchmark: BenchmarkVocabFile.
//
// Revisions:
//   - 2026-12-19 00:19: initial creation
//   - 2026-12-20 20:26: faster char encode, decode and vocabulary file
func (v *Vocab) Bytes() []byte {
	header := []int32{
		VocabMagic,
		VocabVersion,
		int32(v.kind),
		int32(len(v.tokens)), //nolint:gosec // less than IDMask tokens
	}

	size := binary.Size(header) + binary.Size(v.values)
	for _, tok := range v.tokens {
		size += TokenLenBytes + len(tok)
	}

	// The only error of binary.Append is for a type without a fixed size.
	b, _ := binary.Append(make([]byte, 0, size), binary.LittleEndian, header)

	for _, tok := range v.tokens {
		b = binary.LittleEndian.AppendUint16(b, uint16(len(tok))) //nolint:gosec // short
		b = append(b, tok...)
	}

	b, _ = binary.Append(b, binary.LittleEndian, v.values)

	return b
}

// VocabPath gives the vocabulary file of a model: path if it is set, else
// vocab/<dataset>.bin if that file exists, else vocab/gpt2.bin.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
//   - 2026-12-19 00:19: GGUF export and inference
func VocabPath(path, dataset string) string {
	if path != "" {
		return path
	}

	name := filepath.Join(VocabDir, dataset+".bin")
	if _, err := os.Stat(name); dataset != "" && err == nil {
		return name
	}

	return filepath.Join(VocabDir, Gpt2Vocab+".bin")
}

// Size gives the number of tokens; 0 for a nil Vocab.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
//   - 2026-12-28 15:00: 0 for a nil Vocab
func (v *Vocab) Size() int {
	if v == nil {
		return 0
	}

	return len(v.tokens)
}

// Token gives a copy of the text of a token id; ok is false for an id outside 0..Size-1.
// AppendToken needs no new memory for each token.
//
// Revisions:
//   - 2026-12-19 00:19: initial creation
//   - 2026-12-28 15:00: a copy and ok, not the bytes of the vocabulary
func (v *Vocab) Token(id int) ([]byte, bool) {
	return v.AppendToken(nil, id)
}

// AppendToken adds the text of a token id to dst and gives the longer slice; ok is false
// (and dst is the same) for an id outside 0..Size-1.
//
// Revisions:
//   - 2026-12-28 15:00: initial creation (from Token)
func (v *Vocab) AppendToken(dst []byte, id int) ([]byte, bool) {
	if id < 0 || id >= v.Size() {
		return dst, false
	}

	return append(dst, v.tokens[id]...), true
}

// TokenBytes gives the number of bytes of the text of each token, as token_bytes of nanochat.
// The special token <|endoftext|> is not a part of the text: it has 0 bytes.
//
// Revisions:
//   - 2026-12-18 17:32: initial creation
func (v *Vocab) TokenBytes() []int {
	n := make([]int, len(v.tokens))

	for i, tok := range v.tokens {
		if string(tok) != EndOfText {
			n[i] = len(tok)
		}
	}

	return n
}

// Kind gives the kind of tokens.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func (v *Vocab) Kind() Kind {
	return v.kind
}

// Decode gives the text of a token sequence. An id that is not in the vocabulary (the
// padding ids of a model with vocab_size 50304) gives no text. The first loop adds the
// lengths, thus the text needs only one heap object. A token of one byte needs no copy call:
// most tokens of KindChars have one byte.
//
// Benchmark: BenchmarkDecode.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
//   - 2026-12-20 20:26: faster char encode, decode and vocabulary file
//   - 2026-12-22 00:51: decode tokens of one byte faster
func (v *Vocab) Decode(ids []int32) string {
	var (
		b    strings.Builder
		size = 0
	)

	for _, id := range ids {
		if id >= 0 && int(id) < len(v.tokens) {
			size += len(v.tokens[id])
		}
	}

	b.Grow(size)

	for _, id := range ids {
		if id < 0 || int(id) >= len(v.tokens) {
			continue
		}

		if tok := v.tokens[id]; len(tok) == 1 {
			b.WriteByte(tok[0])
		} else {
			b.Write(tok)
		}
	}

	return b.String()
}

// Encode gives the token ids of a text; ErrEmpty for a nil or zero Vocab.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
//   - 2026-12-28 15:00: ErrEmpty for the zero Vocab, not a panic
func (v *Vocab) Encode(text string) ([]int32, error) {
	if v == nil || v.model == nil {
		return nil, ErrEmpty
	}

	return v.model.Append(make([]int32, 0, len(text)/TokenBytes+1), text)
}

// EncodeOrdinary gives the token ids of a text as Encode, but the text "<|endoftext|>" is
// ordinary text, as encode_ordinary of tiktoken (prepare.py of nanoGPT); ErrEmpty for a nil
// or zero Vocab. Only the byte-level BPE kinds have the special token.
//
// Example:
//
//	ids, err := v.EncodeOrdinary("a <|endoftext|> b") // the bytes of "<|endoftext|>" too
//
// Benchmark: BenchmarkEncode.
//
// Revisions:
//   - 2026-12-30 14:41: initial creation
//   - 2026-12-30 20:29: give the cache of the pieces back
func (v *Vocab) EncodeOrdinary(text string) ([]int32, error) {
	if v == nil || v.model == nil {
		return nil, ErrEmpty
	}

	ids := make([]int32, 0, len(text)/TokenBytes+1)

	p, ok := v.model.(*BPE)
	if !ok {
		return v.model.Append(ids, text)
	}

	e := p.NewEncoder(ids)
	defer e.Release()

	if err := e.AddText(text); err != nil {
		return nil, err
	}

	return e.out, nil
}

// Chars is the encoder of KindChars: a character is a token. ascii has the id of each ASCII
// character, or NoToken; index has the other characters.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
//   - 2026-12-20 20:26: faster char encode, decode and vocabulary file
type Chars struct {
	ascii [utf8.RuneSelf]int32
	index map[string]int32
}

// NewChars makes the encoder of the tokens of index.
//
// Benchmark: BenchmarkNewVocab.
//
// Revisions:
//   - 2026-12-20 20:26: initial creation
func NewChars(index map[string]int32) *Chars {
	c := &Chars{ascii: [utf8.RuneSelf]int32{}, index: index}

	for b := range utf8.RuneSelf {
		id, ok := index[string(rune(b))]
		if !ok {
			id = NoToken
		}

		c.ascii[b] = id
	}

	return c
}

// Append adds the token ids of a text to ids. An ASCII character needs no map lookup. A byte
// that is not UTF-8 is the character U+FFFD, as in a range loop over the text. A text has at
// most one character for each byte, thus ids grows only one time.
//
// Benchmark: BenchmarkEncodeKind.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
//   - 2026-12-20 20:26: faster char encode, decode and vocabulary file
func (c *Chars) Append(ids []int32, text string) ([]int32, error) {
	ids = slices.Grow(ids, len(text))

	for i := 0; i < len(text); {
		if b := text[i]; b < utf8.RuneSelf {
			id := c.ascii[b]
			if id == NoToken {
				return nil, fmt.Errorf("%w: %q", ErrUnknownChar, rune(b))
			}

			ids = append(ids, id)
			i++

			continue
		}

		r, size := utf8.DecodeRuneInString(text[i:])

		key := text[i : i+size]
		if r == utf8.RuneError && size == 1 {
			key = string(r)
		}

		id, ok := c.index[key]
		if !ok {
			return nil, fmt.Errorf("%w: %q", ErrUnknownChar, r)
		}

		ids = append(ids, id)
		i += size
	}

	return ids, nil
}
