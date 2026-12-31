// Package internal is the code of package tokenizer.
package internal

// The vocabulary file (from Train or from tools/export.py vocab), little-endian:
//
//	int32 magic, int32 version, int32 kind, int32 count
//	for each token: uint16 length, then the bytes of the token text
//	for KindUnigram, KindWordPiece and KindSuperBPE: for each token float32 value
//	version 2: int32 count, then the int32 id of each special token, in order
//
// A file of version 1 has no list of special tokens: <|endoftext|> is the only one, found by
// its text. Bytes writes version 1 when the special tokens are those of version 1 (thus the
// files of GPT-2 and of the trainers do not change), else version 2.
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

// VocabMagic and VocabVersion are the first two values of a vocabulary file; VocabVersion1
// is the version without the list of special tokens.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
//   - 2026-12-31 16:04: version 2, the special tokens
const (
	VocabMagic    = 20261212
	VocabVersion  = 2
	VocabVersion1 = 1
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

// Vocab is a vocabulary: the text of each token id, for some kinds its value, and its
// special tokens. index has the id of each text of the ordinary tokens (not the special
// tokens); only the constructors of the encoders use it.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
//   - 2026-12-31 16:04: the special tokens
//   - 2026-12-31 17:35: index without the special tokens
//   - 2026-12-31 22:43: slots and sizes for Decode
type Vocab struct {
	tokens  [][]byte
	values  []float32
	index   map[string]int32
	kind    Kind
	model   Model
	special SpecialSet
	slots   []byte
	sizes   []uint8
}

// SlotBytes is the size of the slot of a token for Decode (NewSlots); a token with more bytes
// has the size LongToken, and Decode copies it from tokens.
//
// Revisions:
//   - 2026-12-31 22:43: initial creation
const (
	SlotBytes = 16
	LongToken = SlotBytes + 1
)

// VocabHeaderLen is the number of int32 values in the header of a vocabulary file.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
const (
	VocabHeaderLen = 4
)

// TokenLenBytes is the number of bytes of the length before each token in a vocabulary file;
// BytesPerID the number of bytes of the count and of each id of the special tokens.
//
// Revisions:
//   - 2026-12-20 20:26: initial creation
//   - 2026-12-31 16:04: BytesPerID
const (
	TokenLenBytes = 2
	BytesPerID    = 4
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
//   - 2026-12-31 16:04: version 2 with the special tokens
func ReadVocab(data []byte) (*Vocab, error) {
	var raw [VocabHeaderLen]int32

	n, err := binary.Decode(data, binary.LittleEndian, &raw)
	if err != nil {
		return nil, fmt.Errorf("read the header: %w", io.ErrUnexpectedEOF)
	}

	h := VocabHeader{magic: raw[0], version: raw[1], kind: Kind(raw[2]), count: raw[3]}

	if h.magic != VocabMagic || (h.version != VocabVersion && h.version != VocabVersion1) ||
		h.count < 0 {
		return nil, ErrVocabFile
	}

	tokens, rest, err := SplitTokens(data[n:], int(h.count))
	if err != nil {
		return nil, err
	}

	values, rest, err := ReadValues(rest, h)
	if err != nil {
		return nil, err
	}

	if h.version == VocabVersion1 {
		return NewVocab(h.kind, tokens, values)
	}

	specials, err := ReadSpecialIDs(rest)
	if err != nil {
		return nil, err
	}

	return NewVocabSpecials(h.kind, tokens, values, specials)
}

// ReadValues reads the value of each token after the tokens, for a kind with values (h), and
// gives the data after them; no values for the other kinds.
//
// Benchmark: BenchmarkVocabFile.
//
// Revisions:
//   - 2026-12-31 16:04: initial creation (from ReadVocab)
func ReadValues(data []byte, h VocabHeader) ([]float32, []byte, error) {
	if !h.kind.HasValues() {
		return nil, data, nil
	}

	values := make([]float32, h.count)

	n, err := binary.Decode(data, binary.LittleEndian, values)
	if err != nil {
		return nil, nil, fmt.Errorf("read the values: %w", io.ErrUnexpectedEOF)
	}

	return values, data[n:], nil
}

// ReadSpecialIDs reads the list of special tokens of a file of version 2: the count, then the
// ids.
//
// Benchmark: BenchmarkVocabFile.
//
// Revisions:
//   - 2026-12-31 16:04: initial creation
func ReadSpecialIDs(data []byte) ([]int32, error) {
	var count int32

	n, err := binary.Decode(data, binary.LittleEndian, &count)
	if err != nil || count < 0 || int(count) > (len(data)-n)/BytesPerID {
		return nil, fmt.Errorf("read the special tokens: %w", io.ErrUnexpectedEOF)
	}

	ids := make([]int32, count)

	// The only error of binary.Decode is a short buffer, and the count fits.
	_, _ = binary.Decode(data[n:], binary.LittleEndian, ids)

	return ids, nil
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
//   - 2026-12-31 22:44: the slots of Decode (NewSlots)
func NewTokens(kind Kind, tokens [][]byte, values []float32) *Vocab {
	v := &Vocab{
		tokens:  tokens,
		values:  values,
		index:   make(map[string]int32, len(tokens)),
		kind:    kind,
		model:   nil,
		special: SpecialSet{ids: nil, roles: nil, texts: nil, firsts: ""},
		slots:   nil,
		sizes:   nil,
	}

	for i, text := range Texts(tokens) {
		v.index[text] = int32(i)
	}

	v.slots, v.sizes = NewSlots(tokens)

	return v
}

// NewVocab makes a vocabulary and its encoder from the tokens, and from their values if
// the kind has values. The special tokens are those of version 1 of the file: the token
// <|endoftext|>, if the vocabulary has it.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
//   - 2026-12-18 00:17: Add SuperBPE and the GPT-4 and Qwen split rules
//   - 2026-12-20 20:26: faster char encode, decode and vocabulary file
//   - 2026-12-20 20:39: build the vocabulary faster
//   - 2026-12-31 16:04: the special tokens of version 1 (NewVocabSpecials)
func NewVocab(kind Kind, tokens [][]byte, values []float32) (*Vocab, error) {
	return NewVocabSpecials(kind, tokens, values, V1Specials(tokens))
}

// NewVocabSpecials makes a vocabulary as NewVocab, with the special tokens specials (ids in
// order, each one time). It gives ErrVocabFile for a wrong id or kind. The encoder of the
// ordinary text cannot give a special token: it has no join or word that makes one.
//
// Benchmark: BenchmarkNewVocab.
//
// Revisions:
//   - 2026-12-31 16:04: initial creation (from NewVocab)
//   - 2026-12-31 17:35: the encoder without the special tokens (RemoveSpecials)
func NewVocabSpecials(kind Kind, tokens [][]byte, values []float32, specials []int32) (
	*Vocab, error,
) {
	var (
		v   = NewTokens(kind, tokens, values)
		err error
	)

	if v.special, err = NewSpecialSet(tokens, specials); err != nil {
		return nil, err
	}

	ordinary := v.RemoveSpecials()

	switch kind {
	case KindChars:
		v.model = NewChars(ordinary.index)
	case KindBytes, KindSentenceBPE, KindGPT4, KindQwen2, KindQwen35:
		v.model, err = NewBPE(ordinary)
	case KindUnigram:
		v.model, err = NewUnigram(ordinary)
	case KindWordPiece:
		v.model, err = NewWordPiece(ordinary)
	case KindSuperBPE:
		v.model, err = NewSuperBPE(ordinary)
	default:
		err = fmt.Errorf("%w: kind %d", ErrVocabFile, kind)
	}

	if err != nil {
		return nil, err
	}

	return v, nil
}

// NewSlots gives the slots of Decode: SlotBytes bytes for each token (its bytes, then
// zeros), and the size of each token, or LongToken for a token of more than SlotBytes bytes.
//
// Benchmark: BenchmarkNewVocab.
//
// Revisions:
//   - 2026-12-31 22:43: initial creation
func NewSlots(tokens [][]byte) ([]byte, []uint8) {
	var (
		slots = make([]byte, len(tokens)*SlotBytes)
		sizes = make([]uint8, len(tokens))
	)

	for id, tok := range tokens {
		if len(tok) > SlotBytes {
			sizes[id] = LongToken

			continue
		}

		n := copy(slots[id*SlotBytes:], tok)
		sizes[id] = uint8(n) //nolint:gosec // at most SlotBytes
	}

	return slots, sizes
}

// RemoveSpecials takes the texts of the special tokens out of the index of v, and gives v
// for the constructors of the encoders: without the last tokens when they are only special
// tokens and gaps (no copy), else a copy where the special tokens have no text. v keeps the
// texts for Decode and the file. Without special tokens it gives v.
//
// Benchmark: BenchmarkNewVocab.
//
// Revisions:
//   - 2026-12-31 17:35: initial creation
func (v *Vocab) RemoveSpecials() *Vocab {
	ids := v.special.ids
	if len(ids) == 0 {
		return v
	}

	for _, id := range ids {
		text := string(v.tokens[id])
		if v.index[text] == id {
			delete(v.index, text)
		}
	}

	ordinary := *v

	if end := int(ids[0]); SpecialTail(v.tokens, ids) {
		ordinary.tokens = v.tokens[:end:end]
		if v.values != nil {
			ordinary.values = v.values[:end:end]
		}

		return &ordinary
	}

	ordinary.tokens = slices.Clone(v.tokens)
	for _, id := range ids {
		ordinary.tokens[id] = nil
	}

	return &ordinary
}

// SpecialTail tells if the tokens from the first special token (ids in order) are only special
// tokens and tokens without text.
//
// Benchmark: BenchmarkNewVocab.
//
// Revisions:
//   - 2026-12-31 17:35: initial creation
func SpecialTail(tokens [][]byte, ids []int32) bool {
	next := 0

	for id := int(ids[0]); id < len(tokens); id++ {
		if next < len(ids) && int(ids[next]) == id {
			next++

			continue
		}

		if len(tokens[id]) > 0 {
			return false
		}
	}

	return true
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

// Bytes gives the content of the vocabulary file: version 1 when the special tokens are those
// of version 1 (V1Specials), else version 2 with their list.
//
// Benchmark: BenchmarkVocabFile.
//
// Revisions:
//   - 2026-12-19 00:19: initial creation
//   - 2026-12-20 20:26: faster char encode, decode and vocabulary file
//   - 2026-12-31 16:04: version 2 with the special tokens
func (v *Vocab) Bytes() []byte {
	var (
		v1      = slices.Equal(v.special.ids, V1Specials(v.tokens))
		version = int32(VocabVersion)
	)

	if v1 {
		version = VocabVersion1
	}

	header := []int32{
		VocabMagic,
		version,
		int32(v.kind),
		int32(len(v.tokens)), //nolint:gosec // less than IDMask tokens
	}

	size := binary.Size(header) + binary.Size(v.values) + BytesPerID*(1+len(v.special.ids))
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

	if !v1 {
		count := uint32(len(v.special.ids)) //nolint:gosec // less than IDMask tokens
		b = binary.LittleEndian.AppendUint32(b, count)
		b, _ = binary.Append(b, binary.LittleEndian, v.special.ids)
	}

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
// A special token is not a part of the text: it has 0 bytes.
//
// Revisions:
//   - 2026-12-18 17:32: initial creation
//   - 2026-12-31 16:04: 0 for each special token
func (v *Vocab) TokenBytes() []int {
	n := make([]int, len(v.tokens))

	for i, tok := range v.tokens {
		n[i] = len(tok)
	}

	for _, id := range v.special.ids {
		n[id] = 0
	}

	return n
}

// IsSpecial tells if id is a special token of the vocabulary.
//
// Example:
//
//	if v.IsSpecial(50256) {
//		fmt.Println("<|endoftext|> marks the end of a document")
//	}
//
// Revisions:
//   - 2026-12-31 16:04: initial creation
func (v *Vocab) IsSpecial(id int) bool {
	if v == nil || id < 0 || id >= len(v.tokens) {
		return false
	}

	return v.special.Has(int32(id)) //nolint:gosec // less than IDMask tokens
}

// SpecialIDs gives the ids of the special tokens, in order (a copy).
//
// Example:
//
//	for _, id := range v.SpecialIDs() {
//		tok, _ := v.Token(int(id))
//		fmt.Println(id, string(tok))
//	}
//
// Revisions:
//   - 2026-12-31 16:04: initial creation
func (v *Vocab) SpecialIDs() []int32 {
	if v == nil {
		return nil
	}

	return slices.Clone(v.special.ids)
}

// Special gives the first special token of the vocabulary with role r (by its text in
// specials.txt), and false when the vocabulary has none.
//
// Example:
//
//	if id, ok := v.Special(tokenizer.RoleAssistantEnd); ok {
//		fmt.Println("stop at", id)
//	}
//
// Revisions:
//   - 2026-12-31 16:04: initial creation
func (v *Vocab) Special(r Role) (int32, bool) {
	if v == nil {
		return 0, false
	}

	id, ok := v.special.roles[r]

	return id, ok
}

// DocumentStart gives the token before each document: the special token with RoleDocStart
// (<|bos|>, <|begin_of_text|>), else the one with RoleDocEnd (<|endoftext|> of GPT-2: the
// end of a document is just before the start of the next one); false when the vocabulary
// has neither.
//
// Example:
//
//	bos, ok := v.DocumentStart()
//	if !ok {
//		return errors.New("the vocabulary has no start token")
//	}
//
// Revisions:
//   - 2026-12-31 16:04: initial creation
func (v *Vocab) DocumentStart() (int32, bool) {
	if id, ok := v.Special(RoleDocStart); ok {
		return id, true
	}

	return v.Special(RoleDocEnd)
}

// Kind gives the kind of tokens.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func (v *Vocab) Kind() Kind {
	return v.kind
}

// Decode gives the text of a token sequence. An id that is not in the vocabulary (the
// padding ids of a model with vocab_size 50304) gives no text. The first loop adds the sizes;
// the second one copies the slot of SlotBytes bytes of each token (two 8-byte moves, no copy
// call) and moves on by its size, thus the zeros after a token go under the next one. Only a
// token of more than SlotBytes bytes needs a copy call. The kind KindChars uses DecodeChars.
//
// Benchmark: BenchmarkDecode.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
//   - 2026-12-20 20:26: faster char encode, decode and vocabulary file
//   - 2026-12-22 00:51: decode tokens of one byte faster
//   - 2026-12-31 22:43: a copy of a fixed size for each token (NewSlots)
//   - 2026-12-31 22:53: DecodeChars for the kind KindChars
func (v *Vocab) Decode(ids []int32) string {
	if v.kind == KindChars {
		return v.DecodeChars(ids)
	}

	var (
		size = v.DecodeSize(ids)
		buf  = make([]byte, size+SlotBytes)
		pos  = 0
	)

	for _, id := range ids {
		if id < 0 || int(id) >= len(v.sizes) {
			continue
		}

		n := int(v.sizes[id])
		if n == LongToken {
			pos += copy(buf[pos:], v.tokens[id])

			continue
		}

		*(*[SlotBytes]byte)(buf[pos:]) = *(*[SlotBytes]byte)(v.slots[int(id)*SlotBytes:])
		pos += n
	}

	return string(buf[:size])
}

// DecodeChars is Decode for the kind KindChars: most tokens have one byte, thus one byte move
// is faster for them than the copy of a slot (kit: 250 against 182 MB/s; the slot copy is
// faster for the other kinds: gpt2 440 against 346 MB/s).
//
// Benchmark: BenchmarkDecode.
//
// Revisions:
//   - 2026-12-31 22:53: initial creation
func (v *Vocab) DecodeChars(ids []int32) string {
	var (
		size = v.DecodeSize(ids)
		buf  = make([]byte, size+SlotBytes)
		pos  = 0
	)

	for _, id := range ids {
		if id < 0 || int(id) >= len(v.sizes) {
			continue
		}

		var (
			n    = int(v.sizes[id])
			slot = int(id) * SlotBytes
		)

		switch n {
		case 1:
			buf[pos] = v.slots[slot]
			pos++
		case LongToken:
			pos += copy(buf[pos:], v.tokens[id])
		default:
			*(*[SlotBytes]byte)(buf[pos:]) = *(*[SlotBytes]byte)(v.slots[slot:])
			pos += n
		}
	}

	return string(buf[:size])
}

// DecodeSize gives the number of bytes of the text of ids: the ids that are not in the
// vocabulary give no bytes.
//
// Benchmark: BenchmarkDecode.
//
// Revisions:
//   - 2026-12-31 22:53: initial creation (from Decode)
func (v *Vocab) DecodeSize(ids []int32) int {
	size := 0

	for _, id := range ids {
		if id >= 0 && int(id) < len(v.sizes) {
			size += v.TokenSize(id)
		}
	}

	return size
}

// TokenSize gives the number of bytes of token id, a valid id of the slots.
//
// Benchmark: BenchmarkDecode.
//
// Revisions:
//   - 2026-12-31 22:43: initial creation
func (v *Vocab) TokenSize(id int32) int {
	if n := int(v.sizes[id]); n != LongToken {
		return n
	}

	return len(v.tokens[id])
}

// Encode gives the token ids of a text; ErrEmpty for a nil or zero Vocab. The text of a
// special token of the vocabulary gives its id, as encode of tiktoken with the special
// tokens allowed.
//
// Benchmark: BenchmarkEncode.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
//   - 2026-12-28 15:00: ErrEmpty for the zero Vocab, not a panic
//   - 2026-12-31 16:04: the special tokens of the vocabulary, for each kind
func (v *Vocab) Encode(text string) ([]int32, error) {
	if v == nil || v.model == nil {
		return nil, ErrEmpty
	}

	var (
		ids = make([]int32, 0, len(text)/TokenBytes+1)
		err error
	)

	for {
		part, id, rest, found := v.special.Cut(text)

		if ids, err = v.model.Append(ids, part); err != nil {
			return nil, err
		}

		if !found {
			return ids, nil
		}

		ids, text = append(ids, id), rest
	}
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
//   - 2026-12-31 22:26: AppendOrdinary
func (v *Vocab) EncodeOrdinary(text string) ([]int32, error) {
	return v.AppendOrdinary(make([]int32, 0, len(text)/TokenBytes+1), text)
}

// AppendOrdinary adds the token ids of a text to ids, as EncodeOrdinary; ErrEmpty for a nil
// or zero Vocab. Many short texts thus need no new slice for each one.
//
// Example:
//
//	ids := make([]int32, 0, 1<<20)
//	for _, doc := range docs {
//		if ids, err = v.AppendOrdinary(append(ids, bos), doc); err != nil {
//			return err
//		}
//	}
//
// Benchmark: BenchmarkEncode.
//
// Revisions:
//   - 2026-12-31 22:26: initial creation (from EncodeOrdinary)
func (v *Vocab) AppendOrdinary(ids []int32, text string) ([]int32, error) {
	if v == nil || v.model == nil {
		return nil, ErrEmpty
	}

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
