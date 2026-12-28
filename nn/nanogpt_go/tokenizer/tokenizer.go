// Package tokenizer changes text into token ids and token ids into text. The encoders use
// the SIMD kernels of simd/algo: the best set of the CPU.
package tokenizer

import (
	"github.com/thebagchi/jexp/nn/nanogpt_go/tokenizer/internal"
)

// Vocab is a vocabulary: it encodes text to token ids and decodes token ids to text.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
type Vocab = internal.Vocab

// Kind is the kind of a vocabulary.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
type Kind = internal.Kind

// The kinds of vocabulary: single characters, the byte-level BPE of GPT-2, the BPE and the
// Unigram model of SentencePiece, the WordPiece of BERT, and SuperBPE, a byte-level BPE with
// tokens of more than one word. KindBytes with 256 tokens is a byte tokenizer.
//
// KindGPT4, KindQwen2 and KindQwen35 are the byte-level BPE with the split rules of newer
// models: GPT-4 (cl100k_base) and Llama 3, Qwen 2 and 3, and Qwen 3.5.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
//   - 2026-12-18 00:17: Add SuperBPE and the GPT-4 and Qwen split rules
const (
	KindChars       = internal.KindChars
	KindBytes       = internal.KindBytes
	KindSentenceBPE = internal.KindSentenceBPE
	KindUnigram     = internal.KindUnigram
	KindWordPiece   = internal.KindWordPiece
	KindSuperBPE    = internal.KindSuperBPE
	KindGPT4        = internal.KindGPT4
	KindQwen2       = internal.KindQwen2
	KindQwen35      = internal.KindQwen35
)

// Merge is a pair of tokens that the encoder of a byte-level BPE can join (Vocab.Merges).
//
// Revisions:
//   - 2026-12-21 06:37: initial creation
type Merge = internal.Merge

// Options are the settings of TrainWith. WithTransition gives a copy with another number of
// tokens for stage 1 of SuperBPE, and WithThreads one with another number of goroutines.
//
// Revisions:
//   - 2026-12-18 00:17: initial creation
//   - 2026-12-21 22:50: train the unigram tokenizer on several cores
type Options = internal.Options

// The errors of LoadVocab, Encode and Train; ErrEmpty for Encode on the zero Vocab.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
//   - 2026-12-28 15:00: ErrEmpty
var (
	ErrVocabFile   = internal.ErrVocabFile
	ErrUnknownChar = internal.ErrUnknownChar
	ErrTrain       = internal.ErrTrain
	ErrEmpty       = internal.ErrEmpty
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
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func Train(kind Kind, text string, size int) (*Vocab, error) {
	return internal.Train(kind, text, size)
}

// NewOptions gives the options of TrainWith for a vocabulary of at most size tokens. For
// KindSuperBPE, 90% of the tokens are in one word; WithTransition changes this. The training of
// KindUnigram uses one goroutine for each CPU; WithThreads changes this. The vocabulary is the
// same for each number of goroutines.
//
// Example:
//
//	text := "to be or not to be, to be or not to be"
//	opt := tokenizer.NewOptions(tokenizer.KindSuperBPE, 270).
//		WithTransition(260) // tokens in one word; the 10 others can have more words
//
//	vocab, err := tokenizer.TrainWith(text, opt)
//	if err != nil {
//		return err
//	}
//
//	fmt.Println(vocab.Size(), "tokens")
//
//	opt = tokenizer.NewOptions(tokenizer.KindUnigram, 270).WithThreads(2)
//
// Revisions:
//   - 2026-12-18 00:17: initial creation
//   - 2026-12-21 22:50: train the unigram tokenizer on several cores
func NewOptions(kind Kind, size int) Options {
	return internal.NewOptions(kind, size)
}

// TrainWith makes a vocabulary from a text with the options.
//
// Example:
//
//	text, err := os.ReadFile("../nanogpt/data/shakespeare/input.txt")
//	if err != nil {
//		return err
//	}
//
//	opt := tokenizer.NewOptions(tokenizer.KindSuperBPE, 4000).WithTransition(3200)
//
//	vocab, err := tokenizer.TrainWith(string(text), opt)
//	if err != nil {
//		return err
//	}
//
//	if err := vocab.Save("vocab/shakespeare_superbpe.bin"); err != nil {
//		return err
//	}
//
// Revisions:
//   - 2026-12-18 00:17: initial creation
func TrainWith(text string, opt Options) (*Vocab, error) {
	return internal.TrainWith(text, opt)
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
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func LoadVocab(path string) (*Vocab, error) {
	return internal.LoadVocab(path)
}

// ParseVocab reads a vocabulary from the content of a vocabulary file, for example from
// Vocab.Bytes.
//
// Example:
//
//	vocab, err := tokenizer.LoadVocab("vocab/gpt2.bin")
//	if err != nil {
//		return err
//	}
//
//	same, err := tokenizer.ParseVocab(vocab.Bytes())
//	if err != nil {
//		return err
//	}
//
//	fmt.Println(same.Size()) // 50257
//
// Revisions:
//   - 2026-12-19 00:19: initial creation
func ParseVocab(data []byte) (*Vocab, error) {
	return internal.ParseVocab(data)
}

// VocabPath gives the vocabulary file of a model: path if it is set, else
// vocab/<dataset>.bin if that file exists, else vocab/gpt2.bin.
//
// Example:
//
//	vocab, err := tokenizer.LoadVocab(tokenizer.VocabPath("", "shakespeare_char"))
//	if err != nil {
//		return err
//	}
//
//	fmt.Println(vocab.Size()) // 65
//
// Revisions:
//   - 2026-12-19 00:19: initial creation
func VocabPath(path, dataset string) string {
	return internal.VocabPath(path, dataset)
}

// NewVocab makes a vocabulary of a kind without token values from the text of each token, in
// the order of the token ids. For the BPE kinds, the token id is the rank of its pair.
//
// Example:
//
//	tokens := [][]byte{}
//	for c := range 256 {
//		tokens = append(tokens, []byte{byte(c)})
//	}
//
//	tokens = append(tokens, []byte("ab"))
//
//	vocab, err := tokenizer.NewVocab(tokenizer.KindBytes, tokens)
//	if err != nil {
//		return err
//	}
//
//	fmt.Println(vocab.Encode("abc")) // [256 99] <nil>
//
// Revisions:
//   - 2026-12-19 00:19: initial creation
func NewVocab(kind Kind, tokens [][]byte) (*Vocab, error) {
	return internal.NewVocab(kind, tokens, nil)
}
