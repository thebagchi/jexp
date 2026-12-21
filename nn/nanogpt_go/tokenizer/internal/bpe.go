package internal

// Byte pair encoding (BPE), for two kinds of vocabulary. Both split the text into pieces
// (split.go), and join the pair of tokens with the lowest rank until no pair is a token:
//
//   - KindBytes (GPT-2) splits with the pattern of GPT-2 and starts with the bytes of a
//     piece. It gives the same token ids as tiktoken:
//     enc.encode(text, allowed_special={"<|endoftext|>"})
//     KindGPT4, KindQwen2 and KindQwen35 are the same with a newer split pattern.
//   - KindSentenceBPE (SentencePiece) splits before each white space character and starts
//     with the characters. A character that is not a token becomes its bytes.
//
// The rank of a pair is the id of the token that it makes, thus the vocabulary file needs
// no list of ranks.

import (
	"fmt"
	"math"
	"strings"
	"unicode/utf8"

	"github.com/thebagchi/jexp/nn/nanogpt_go/simd/algo"
)

// EndOfText is the GPT-2 token between two documents. No other token can make it.
const (
	EndOfText = "<|endoftext|>"
)

// NoRank is the rank of a pair that is not a token. It is more than all token ids.
const (
	NoRank = math.MaxInt32
)

// NoToken is the id of a byte that is not a token.
const (
	NoToken = -1
)

// ByteValues is the number of values of a byte.
const (
	ByteValues = 256
)

// ShortPiece is the number of tokens from which the minIndex kernel is faster than a loop
// in the encoder.
const (
	ShortPiece = 16
)

// TokenBytes is the number of bytes of text for each token that Encode expects.
const (
	TokenBytes = 3
)

// BPE has the tables of byte pair encoding for a vocabulary. They do not change, thus more
// than one goroutine can use them.
type BPE struct {
	bytes   [ByteValues]int32
	pairs   PairTable
	words   WordTable
	long    map[string]int32
	chars   bool
	rule    Rule
	kernels *algo.Kernels
	classes func() *RuneClasses
}

// Merge is a pair of tokens that the encoder can join: the two token ids, and the id of the
// token that they make.
type Merge struct {
	left, right, made int32
}

// Encoder does one call of BPE.Append: the result, and the tokens of the current piece
// with the rank of each pair (token i with token i+1).
type Encoder struct {
	bpe   *BPE
	split *Splitter
	out   []int32
	ids   []int32
	ranks []int32
}

// NewBPE makes the tables of a vocabulary, with the best kernel set of this CPU.
func NewBPE(v *Vocab) (*BPE, error) {
	words := NewWordTable(v.tokens)

	entries, err := PairEntries(v, &words)
	if err != nil {
		return nil, err
	}

	p := &BPE{
		bytes:   ByteTokens(v),
		pairs:   NewPairTable(entries),
		words:   words,
		long:    v.index,
		chars:   v.kind == KindSentenceBPE,
		rule:    RuleOf(v.kind),
		kernels: algo.AllKernels()[0],
		classes: LazyClasses(),
	}

	if p.chars {
		p.KeepReachable(v)
	}

	return p, nil
}

// Merges gives all pairs of tokens that the encoder can join, in the order of the token that
// they make, then in the order of the length of the left token. They are the merge rules of a
// byte-level BPE in one stage; for the other kinds the list is empty.
//
// Benchmark: BenchmarkMerges.
func (v *Vocab) Merges() []Merge {
	p, ok := v.model.(*BPE)
	if !ok || p.chars {
		return nil
	}

	// The only error is for too many tokens, and NewVocab did not have it.
	entries, _ := PairEntries(v, &p.words)
	merges := make([]Merge, len(entries))

	for i, e := range entries {
		merges[i].left, merges[i].right, merges[i].made = PairOf(e)
	}

	return merges
}

// Left gives the id of the first token.
func (m Merge) Left() int {
	return int(m.left)
}

// Right gives the id of the second token.
func (m Merge) Right() int {
	return int(m.right)
}

// Made gives the id of the token that the two tokens make.
func (m Merge) Made() int {
	return int(m.made)
}

// ByteTokens gives the token of each byte, or NoToken.
//
// Benchmark: BenchmarkNewVocab.
func ByteTokens(v *Vocab) [ByteValues]int32 {
	var ids [ByteValues]int32

	for c := range ids {
		ids[c] = NoToken
		if id, ok := v.index[string([]byte{byte(c)})]; ok {
			ids[c] = id
		}
	}

	return ids
}

// KeepReachable removes the tokens from the word table that the joins do not make from
// their own text. tiktoken takes a piece that is a token at once, but SentencePiece always
// does the joins.
//
// Benchmark: BenchmarkNewVocab.
func (p *BPE) KeepReachable(v *Vocab) {
	var (
		tokens = make([][]byte, len(v.tokens))
		long   = make(map[string]int32, len(v.tokens))
		e      = p.NewEncoder(nil)
	)

	for id, text := range Texts(v.tokens) {
		e.out = e.out[:0]
		if text == "" || e.AddPiece(text) != nil || len(e.out) != 1 {
			continue
		}

		tokens[id] = v.tokens[id]
		long[text] = e.out[0]
	}

	p.words, p.long = NewWordTable(tokens), long
}

// NewEncoder gives an encoder that adds its tokens to ids.
func (p *BPE) NewEncoder(ids []int32) *Encoder {
	return &Encoder{
		bpe:   p,
		split: NewSplitter(p.kernels, p.rule, p.classes),
		out:   ids,
		ids:   nil,
		ranks: nil,
	}
}

// Append adds the token ids of a text to ids.
func (p *BPE) Append(ids []int32, text string) ([]int32, error) {
	e := p.NewEncoder(ids)

	end, special := p.long[EndOfText]

	for text != "" {
		part, rest, found := text, "", false
		if special {
			part, rest, found = strings.Cut(text, EndOfText)
		}

		if err := e.AddText(part); err != nil {
			return nil, err
		}

		if found {
			e.out = append(e.out, end)
		}

		text = rest
	}

	return e.out, nil
}

// AddText adds the token ids of a text that has no EndOfText.
//
// Benchmark: BenchmarkEncode, BenchmarkEncodeKind.
func (e *Encoder) AddText(text string) error {
	if text == "" {
		return nil
	}

	e.split.Reset(text)

	for at := 0; at < len(text); {
		end := e.split.Next(at)

		if err := e.AddWord(text, at, end); err != nil {
			return err
		}

		at = end
	}

	return nil
}

// AddWord adds the token ids of the piece text[at:end].
func (e *Encoder) AddWord(text string, at, end int) error {
	if id, ok := e.bpe.FindWord(text, at, end); ok {
		e.out = append(e.out, id)

		return nil
	}

	return e.AddPiece(text[at:end])
}

// FindWord gives the token of the piece text[at:end], if the piece is one token.
func (p *BPE) FindWord(text string, at, end int) (int32, bool) {
	if end-at <= MaxWord {
		return p.words.Find(KeyOf(text, at, end))
	}

	id, ok := p.long[text[at:end]]

	return id, ok
}

// AddPiece adds the token ids of a piece that is not one token. It starts with one token
// for each byte (or character), and joins the pair with the lowest rank (the first one, if
// some are equal) until no pair is a token.
//
// Benchmark: BenchmarkEncode, BenchmarkEncodeKind.
func (e *Encoder) AddPiece(piece string) error {
	e.ids = e.ids[:0]

	for i := 0; i < len(piece); {
		if n := e.AddChar(piece[i:]); n > 0 {
			i += n

			continue
		}

		id := e.bpe.bytes[piece[i]]
		if id == NoToken {
			return fmt.Errorf("%w: byte %q", ErrUnknownChar, piece[i:i+1])
		}

		e.ids = append(e.ids, id)
		i++
	}

	e.JoinPairs()

	return nil
}

// JoinPairs joins the pairs of e.ids and adds the tokens that stay to the result.
//
// Benchmark: BenchmarkEncode, BenchmarkEncodeKind.
func (e *Encoder) JoinPairs() {
	e.ranks = e.ranks[:0]

	for range e.ids {
		e.ranks = append(e.ranks, NoRank)
	}

	for i := range len(e.ids) - 1 {
		e.ranks[i] = e.bpe.pairs.Find(e.ids[i], e.ids[i+1])
	}

	for {
		best := e.BestPair()
		if e.ranks[best] == NoRank {
			break
		}

		e.Join(best)
	}

	e.out = append(e.out, e.ids...)
}

// AddChar adds the token of the first character of text, if the vocabulary starts with
// characters and the character has more than one byte. It gives the number of bytes.
func (e *Encoder) AddChar(text string) int {
	if !e.bpe.chars || text[0] < utf8.RuneSelf {
		return 0
	}

	_, n := utf8.DecodeRuneInString(text)

	id, ok := e.bpe.long[text[:n]]
	if !ok || n == 1 {
		return 0
	}

	e.ids = append(e.ids, id)

	return n
}

// BestPair gives the position of the pair with the lowest rank.
//
// Benchmark: BenchmarkEncode, BenchmarkEncodeKind.
func (e *Encoder) BestPair() int {
	if len(e.ranks) > ShortPiece {
		return e.bpe.kernels.MinIndex(e.ranks)
	}

	best, low := 0, int32(NoRank)

	for i, r := range e.ranks {
		if r < low {
			best, low = i, r
		}
	}

	return best
}

// Join joins the tokens i and i+1 into one token.
func (e *Encoder) Join(i int) {
	n := len(e.ids) - 1
	e.ids[i] = e.ranks[i] // the rank of a pair is the id of its token

	copy(e.ids[i+1:], e.ids[i+2:])
	copy(e.ranks[i+1:], e.ranks[i+2:])
	e.ids, e.ranks = e.ids[:n], e.ranks[:n]

	e.ranks[i] = NoRank
	if i+1 < n {
		e.ranks[i] = e.bpe.pairs.Find(e.ids[i], e.ids[i+1])
	}

	if i > 0 {
		e.ranks[i-1] = e.bpe.pairs.Find(e.ids[i-1], e.ids[i])
	}
}
