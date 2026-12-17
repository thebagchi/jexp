// Package tokenizer changes text into token ids and token ids into text. The encoders use
// the SIMD kernels of simd/algo: the best set of the CPU.
package tokenizer

import (
	"github.com/thebagchi/jexp/nn/nanogpt_go/tokenizer/internal"
)

// Vocab is a vocabulary: it encodes text to token ids and decodes token ids to text.
type Vocab = internal.Vocab

// Kind is the kind of a vocabulary.
type Kind = internal.Kind

// The kinds of vocabulary: single characters, the byte-level BPE of GPT-2, the BPE and the
// Unigram model of SentencePiece, and the WordPiece of BERT. KindBytes with 256 tokens is a
// byte tokenizer.
const (
	KindChars       = internal.KindChars
	KindBytes       = internal.KindBytes
	KindSentenceBPE = internal.KindSentenceBPE
	KindUnigram     = internal.KindUnigram
	KindWordPiece   = internal.KindWordPiece
)

// The errors of LoadVocab, Encode and Train.
var (
	ErrVocabFile   = internal.ErrVocabFile
	ErrUnknownChar = internal.ErrUnknownChar
	ErrTrain       = internal.ErrTrain
)

// Train makes a vocabulary of at most size tokens from a text. The size must be 256 or more,
// because the first tokens are the bytes. KindChars ignores the size.
//
// Example:
//
//	text, err := os.ReadFile("../nanogpt/data/shakespeare/input.txt")
//	if err != nil {
//		return err
//	}
//
//	vocab, err := tokenizer.Train(tokenizer.KindUnigram, string(text), 1000)
//	if err != nil {
//		return err
//	}
//
//	if err := vocab.Save("vocab/shakespeare_unigram.bin"); err != nil {
//		return err
//	}
func Train(kind Kind, text string, size int) (*Vocab, error) {
	return internal.Train(kind, text, size)
}

// LoadVocab reads a vocabulary file.
//
// Example:
//
//	vocab, err := tokenizer.LoadVocab("vocab/gpt2.bin")
//	if err != nil {
//		return err
//	}
//
//	ids, err := vocab.Encode("Hello, I am a language model,")
//	if err != nil {
//		return err
//	}
//
//	fmt.Println(ids)               // [15496 11 314 716 257 3303 2746 11]
//	fmt.Println(vocab.Decode(ids)) // Hello, I am a language model,
func LoadVocab(path string) (*Vocab, error) {
	return internal.LoadVocab(path)
}
