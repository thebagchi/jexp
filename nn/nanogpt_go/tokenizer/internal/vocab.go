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
	"bufio"
	"bytes"
	"encoding/binary"
	"errors"
	"fmt"
	"io"
	"os"
	"path/filepath"
	"strings"
)

// The kinds of vocabulary.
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
const (
	VocabMagic   = 20261212
	VocabVersion = 1
)

// ErrVocabFile is the error for a file that is not a vocabulary file of this version.
var (
	ErrVocabFile = errors.New("not a nanogpt_go vocabulary file")
)

// ErrUnknownChar is the error for a character or a byte that is not in the vocabulary.
var (
	ErrUnknownChar = errors.New("character is not in the vocabulary")
)

// Kind is the kind of tokens of a vocabulary.
type Kind int32

// Model is the encoder of a kind of vocabulary.
type Model interface {
	// Append adds the token ids of a text to ids.
	Append(ids []int32, text string) ([]int32, error)
}

// Vocab is a vocabulary: the text of each token id, and for some kinds its value.
type Vocab struct {
	tokens [][]byte
	values []float32
	index  map[string]int32
	kind   Kind
	model  Model
}

// VocabHeaderLen is the number of int32 values in the header of a vocabulary file.
const (
	VocabHeaderLen = 4
)

// VocabDir is the folder of the vocabulary files; Gpt2Vocab is the name of the vocabulary of
// a data set without its own vocabulary file.
const (
	VocabDir  = "vocab"
	Gpt2Vocab = "gpt2"
)

// VocabMode is the mode of a new vocabulary file.
const (
	VocabMode = 0o644
)

// VocabHeader is the start of a vocabulary file.
type VocabHeader struct {
	magic, version int32
	kind           Kind
	count          int32
}

// LoadVocab reads a vocabulary file.
func LoadVocab(path string) (*Vocab, error) {
	f, err := os.Open(path)
	if err != nil {
		return nil, fmt.Errorf("load the vocabulary: %w", err)
	}

	defer func() {
		_ = f.Close()
	}()

	v, err := ReadVocab(bufio.NewReader(f))
	if err != nil {
		return nil, fmt.Errorf("%s: %w", path, err)
	}

	return v, nil
}

// ReadVocab reads the content of a vocabulary file.
//
// Benchmark: BenchmarkVocabFile.
func ReadVocab(r io.Reader) (*Vocab, error) {
	var raw [VocabHeaderLen]int32
	if err := binary.Read(r, binary.LittleEndian, &raw); err != nil {
		return nil, fmt.Errorf("read the header: %w", err)
	}

	h := VocabHeader{magic: raw[0], version: raw[1], kind: Kind(raw[2]), count: raw[3]}

	if h.magic != VocabMagic || h.version != VocabVersion || h.count < 0 {
		return nil, ErrVocabFile
	}

	tokens := make([][]byte, h.count)

	for i := range tokens {
		tok, err := ReadToken(r)
		if err != nil {
			return nil, fmt.Errorf("token %d: %w", i, err)
		}

		tokens[i] = tok
	}

	var values []float32

	if h.kind.HasValues() {
		values = make([]float32, h.count)
		if err := binary.Read(r, binary.LittleEndian, values); err != nil {
			return nil, fmt.Errorf("read the values: %w", err)
		}
	}

	return NewVocab(h.kind, tokens, values)
}

// HasValues tells if each token of this kind has a value.
func (k Kind) HasValues() bool {
	return k == KindUnigram || k == KindWordPiece || k == KindSuperBPE
}

// IsBytes tells if the kind is a byte-level BPE in one stage.
func (k Kind) IsBytes() bool {
	return k == KindBytes || RuleOf(k).Modern()
}

// NewVocab makes a vocabulary and its encoder from the tokens, and from their values if
// the kind has values.
func NewVocab(kind Kind, tokens [][]byte, values []float32) (*Vocab, error) {
	v := &Vocab{
		tokens: tokens,
		values: values,
		index:  make(map[string]int32, len(tokens)),
		kind:   kind,
		model:  nil,
	}

	for i, tok := range tokens {
		v.index[string(tok)] = int32(i)
	}

	var err error

	switch kind {
	case KindChars:
		v.model = &Chars{index: v.index}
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
func (v *Vocab) Save(path string) error {
	if err := os.WriteFile(path, v.Bytes(), VocabMode); err != nil { //nolint:gosec // any file
		return fmt.Errorf("save the vocabulary: %w", err)
	}

	return nil
}

// Bytes gives the content of the vocabulary file.
func (v *Vocab) Bytes() []byte {
	var b bytes.Buffer

	header := []int32{
		VocabMagic,
		VocabVersion,
		int32(v.kind),
		int32(len(v.tokens)), //nolint:gosec // less than IDMask tokens
	}

	for _, x := range header {
		_ = binary.Write(&b, binary.LittleEndian, x)
	}

	for _, tok := range v.tokens {
		_ = binary.Write(&b, binary.LittleEndian, uint16(len(tok))) //nolint:gosec // short
		b.Write(tok)
	}

	_ = binary.Write(&b, binary.LittleEndian, v.values)

	return b.Bytes()
}

// ParseVocab reads a vocabulary from the content of a vocabulary file.
func ParseVocab(data []byte) (*Vocab, error) {
	return ReadVocab(bytes.NewReader(data))
}

// VocabPath gives the vocabulary file of a model: path if it is set, else
// vocab/<dataset>.bin if that file exists, else vocab/gpt2.bin.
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

// Size gives the number of tokens.
func (v *Vocab) Size() int {
	return len(v.tokens)
}

// Token gives the text of a token id. The caller must not change the bytes.
func (v *Vocab) Token(id int) []byte {
	return v.tokens[id]
}

// TokenBytes gives the number of bytes of the text of each token, as token_bytes of nanochat.
// The special token <|endoftext|> is not a part of the text: it has 0 bytes.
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
func (v *Vocab) Kind() Kind {
	return v.kind
}

// Decode gives the text of a token sequence. An id that is not in the vocabulary (the
// padding ids of a model with vocab_size 50304) gives no text.
func (v *Vocab) Decode(ids []int32) string {
	var b strings.Builder

	for _, id := range ids {
		if id >= 0 && int(id) < len(v.tokens) {
			b.Write(v.tokens[id])
		}
	}

	return b.String()
}

// Encode gives the token ids of a text.
func (v *Vocab) Encode(text string) ([]int32, error) {
	return v.model.Append(make([]int32, 0, len(text)/TokenBytes+1), text)
}

// Chars is the encoder of KindChars: a character is a token.
type Chars struct {
	index map[string]int32
}

// Append adds the token ids of a text to ids.
func (c *Chars) Append(ids []int32, text string) ([]int32, error) {
	for _, r := range text {
		id, ok := c.index[string(r)]
		if !ok {
			return nil, fmt.Errorf("%w: %q", ErrUnknownChar, r)
		}

		ids = append(ids, id)
	}

	return ids, nil
}

// ReadToken reads the length and the bytes of one token.
func ReadToken(r io.Reader) ([]byte, error) {
	var n uint16
	if err := binary.Read(r, binary.LittleEndian, &n); err != nil {
		return nil, fmt.Errorf("read the length: %w", err)
	}

	tok := make([]byte, n)
	if _, err := io.ReadFull(r, tok); err != nil {
		return nil, fmt.Errorf("read the bytes: %w", err)
	}

	return tok, nil
}
