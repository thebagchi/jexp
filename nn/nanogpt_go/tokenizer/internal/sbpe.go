package internal

// SuperBPE (Liu et al., 2025, arXiv 2503.13423): a byte-level BPE with tokens of more than
// one word, for example " of the". The vocabulary has two parts, and the encoder has two
// stages:
//
//   - Stage 1 is the BPE of GPT-2 with the tokens of the first part, the subwords. It never
//     joins over the end of a piece (split.go).
//   - Stage 2 joins the tokens of stage 1 with the tokens of the second part, the superwords,
//     also over the end of a piece. A number never joins the text beside it.
//
// The value of a token is Superword if it is in the second part.
//
// Stage 2 must join the pair with the lowest rank in the text first. To search the full text
// for each join is too slow. But most tokens of stage 1 can never be in one superword with the
// token after them. The encoder cuts the text there, and the parts between two cuts are
// short. The cuts do not change the result.

import (
	"cmp"
	"slices"

	"github.com/thebagchi/jexp/nn/nanogpt_go/simd/algo"
)

// Superword is the value of a token of stage 2. A token of stage 1 has the value 0.
//
// Revisions:
//   - 2026-12-18 00:17: initial creation
const (
	Superword = 1
)

// SuperBPE has the tables of the two stages. They do not change, thus more than one goroutine
// can use them.
//
// Revisions:
//   - 2026-12-18 00:17: initial creation
type SuperBPE struct {
	words *BPE
	super *BPE
	near  PairTable
}

// SuperEncoder does one call of SuperBPE.Append: the encoders of the two stages, and the
// positions in the result of stage 1 that no join can cross.
//
// Revisions:
//   - 2026-12-18 00:17: initial creation
type SuperEncoder struct {
	bpe   *SuperBPE
	words *Encoder
	super *Encoder
	cuts  []int
}

// NewSuperBPE makes the tables of a vocabulary.
//
// Revisions:
//   - 2026-12-18 00:17: initial creation
//   - 2026-12-20 20:39: build the vocabulary faster
func NewSuperBPE(v *Vocab) (*SuperBPE, error) {
	first := FirstSuperword(v.values)

	words, err := NewBPE(NewTokens(KindBytes, v.tokens[:first], nil))
	if err != nil {
		return nil, err
	}

	table := NewWordTable(v.tokens)

	entries, err := PairEntries(v, &table)
	if err != nil {
		return nil, err
	}

	entries = slices.DeleteFunc(entries, func(e uint64) bool {
		_, _, id := PairOf(e)

		return int(id) < first
	})

	super := *words
	super.pairs = NewPairTable(entries)

	return &SuperBPE{
		words: words,
		super: &super,
		near:  NewPairTable(NearEntries(v, entries)),
	}, nil
}

// FirstSuperword gives the id of the first token of stage 2, or the number of tokens.
//
// Benchmark: BenchmarkNewVocab.
//
// Revisions:
//   - 2026-12-18 00:17: initial creation
//   - 2026-12-19 21:41: a benchmark for each function, convention check
func FirstSuperword(values []float32) int {
	for id, v := range values {
		if v == Superword {
			return id
		}
	}

	return len(values)
}

// Ends are the tokens of stage 1 that can be the first one and the last one in a token.
//
// Revisions:
//   - 2026-12-18 00:17: initial creation
type Ends struct {
	first, last []int32
}

// NearEntries gives an entry for each pair of tokens of stage 1 that can be side by side in a
// token of stage 2. entries has the joins of stage 2.
//
// Benchmark: BenchmarkNewVocab.
//
// Revisions:
//   - 2026-12-18 00:17: initial creation
//   - 2026-12-19 21:41: a benchmark for each function, convention check
func NearEntries(v *Vocab, entries []uint64) []uint64 {
	// A token comes after its parts, because they are shorter.
	slices.SortFunc(entries, func(x, y uint64) int {
		_, _, a := PairOf(x)
		_, _, b := PairOf(y)

		return cmp.Or(len(v.tokens[a])-len(v.tokens[b]), cmp.Compare(x, y))
	})

	made := map[int32]*Ends{}

	endsOf := func(id int32) *Ends {
		if e, ok := made[id]; ok {
			return e
		}

		return &Ends{first: []int32{id}, last: []int32{id}}
	}

	var near []uint64

	for _, entry := range entries {
		a, b, id := PairOf(entry)
		left, right := endsOf(a), endsOf(b)

		for _, x := range left.last {
			for _, y := range right.first {
				near = append(near, PairEntry(x, y, 0))
			}
		}

		e, ok := made[id]
		if !ok {
			e = &Ends{first: nil, last: nil}
			made[id] = e
		}

		e.first = Union(e.first, left.first)
		e.last = Union(e.last, right.last)
	}

	slices.Sort(near)

	return slices.Compact(near)
}

// Union gives the sorted ids of two lists.
//
// Revisions:
//   - 2026-12-18 00:17: initial creation
func Union(a, b []int32) []int32 {
	all := slices.Concat(a, b)
	slices.Sort(all)

	return slices.Compact(all)
}

// NewEncoder gives an encoder that adds its tokens to ids.
//
// Revisions:
//   - 2026-12-18 00:17: initial creation
func (p *SuperBPE) NewEncoder(ids []int32) *SuperEncoder {
	return &SuperEncoder{
		bpe:   p,
		words: p.words.NewEncoder(nil),
		super: p.super.NewEncoder(ids),
		cuts:  nil,
	}
}

// Append adds the token ids of a text to ids.
//
// Revisions:
//   - 2026-12-18 00:17: initial creation
//   - 2026-12-30 20:29: give the caches of the pieces back
func (p *SuperBPE) Append(ids []int32, text string) ([]int32, error) {
	if text == "" {
		return ids, nil
	}

	e := p.NewEncoder(ids)
	defer e.words.Release()
	defer e.super.Release()

	if err := e.AddWords(text); err != nil {
		return nil, err
	}

	e.AddSuperwords()

	return e.super.out, nil
}

// AddWords does stage 1: e.words.out gets the tokens of a text, and e.cuts the start and the
// end of each number.
//
// Benchmark: BenchmarkEncodeKind.
//
// Revisions:
//   - 2026-12-18 00:17: initial creation
//   - 2026-12-19 10:31: quantized matrices, Q1_0, SWAR decoders, var blocks
//   - 2026-12-19 21:41: a benchmark for each function, convention check
//   - 2026-12-22 11:19: split the text into pieces faster
func (e *SuperEncoder) AddWords(text string) error {
	w := e.words
	w.split.Reset(text)

	for at, end := range w.split.Pieces() {
		start := len(w.out)

		if err := w.AddWord(text, at, end); err != nil {
			return err
		}

		if w.split.ClassAt(end-1, algo.MaskNumber) {
			e.cuts = append(e.cuts, start, len(w.out))
		}
	}

	return nil
}

// AddSuperwords does stage 2: it adds the tokens to e.super.out.
//
// Benchmark: BenchmarkEncodeKind.
//
// Revisions:
//   - 2026-12-18 00:17: initial creation
//   - 2026-12-19 21:41: a benchmark for each function, convention check
func (e *SuperEncoder) AddSuperwords() {
	var (
		ids   = e.words.out
		cuts  = e.cuts
		start = 0
	)

	for i := 1; i <= len(ids); i++ {
		for len(cuts) > 0 && cuts[0] < i {
			cuts = cuts[1:]
		}

		if i < len(ids) && (len(cuts) == 0 || cuts[0] != i) &&
			e.bpe.near.Find(ids[i-1], ids[i]) != NoRank {
			continue
		}

		if i == start+1 {
			e.super.out = append(e.super.out, ids[start])
		} else {
			e.super.ids = append(e.super.ids[:0], ids[start:i]...)
			e.super.JoinPairs()
		}

		start = i
	}
}
