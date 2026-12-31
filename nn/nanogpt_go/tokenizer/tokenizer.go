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
// tokens for stage 1 of SuperBPE, WithThreads one with another number of goroutines, and
// WithSpecials one with the special tokens of a family as the last ids.
//
// Revisions:
//   - 2026-12-18 00:17: initial creation
//   - 2026-12-21 22:50: train the unigram tokenizer on several cores
//   - 2026-12-31 17:38: WithSpecials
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
// KindSuperBPE, 90% of the learned tokens are in one word; WithTransition changes this. The
// training of KindUnigram uses one goroutine for each CPU; WithThreads changes this. The
// vocabulary is the same for each number of goroutines. The vocabulary has no special token;
// WithSpecials(f) adds those of family f as the last ids (the trainer learns the other tokens
// of the size). f must have no fixed ids: FamilyNanogptGo, FamilyNanochat, FamilyLlama3 or
// FamilyQwen.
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
//	opt = tokenizer.NewOptions(tokenizer.KindBytes, 300).
//		WithSpecials(tokenizer.FamilyNanogptGo) // 287 learned tokens, 13 special tokens
//
// Revisions:
//   - 2026-12-18 00:17: initial creation
//   - 2026-12-21 22:50: train the unigram tokenizer on several cores
//   - 2026-12-31 17:38: WithSpecials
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

// NewVocabSpecials makes a vocabulary as NewVocab with the special tokens specials: their
// ids, in order, each one time. A special token is not ordinary text: Encode gives its id
// for its text, TokenBytes gives it 0 bytes, and Bytes writes version 2 of the file with
// the list. NewVocab takes the special tokens of version 1 of the file: <|endoftext|>.
//
// Example:
//
//	tokens := [][]byte{}
//	for c := range 256 {
//		tokens = append(tokens, []byte{byte(c)})
//	}
//
//	tokens = append(tokens, []byte("<|bos|>"))
//
//	vocab, err := tokenizer.NewVocabSpecials(tokenizer.KindBytes, tokens, []int32{256})
//	if err != nil {
//		return err
//	}
//
//	fmt.Println(vocab.Encode("<|bos|>hi")) // [256 104 105] <nil>
//
// Revisions:
//   - 2026-12-31 16:04: initial creation
func NewVocabSpecials(kind Kind, tokens [][]byte, specials []int32) (*Vocab, error) {
	return internal.NewVocabSpecials(kind, tokens, nil, specials)
}

// Family is a family of vocabularies with its own special tokens.
//
// Revisions:
//   - 2026-12-31 15:21: initial creation
type Family = internal.Family

// Role is the job of a special token.
//
// Revisions:
//   - 2026-12-31 15:21: initial creation
type Role = internal.Role

// Special is one special token of the file specials.txt of the package: its family, its
// role, its id (when the family has fixed ids) and its text. Only the package makes one.
//
// Revisions:
//   - 2026-12-31 15:21: initial creation
type Special = internal.Special

// The families of the special tokens: the vocabularies of our trainers (nanogpt_go), GPT-2
// (r50k_base of tiktoken), GPT-4 (cl100k_base), the vocabularies of the trainers of
// nanochat, Llama 3, and Qwen 2, 3 and 3.5.
//
// Revisions:
//   - 2026-12-31 15:21: initial creation
//   - 2026-12-31 15:44: FamilyNanogptGo
const (
	FamilyNanogptGo = internal.FamilyNanogptGo
	FamilyGPT2      = internal.FamilyGPT2
	FamilyGPT4      = internal.FamilyGPT4
	FamilyNanochat  = internal.FamilyNanochat
	FamilyLlama3    = internal.FamilyLlama3
	FamilyQwen      = internal.FamilyQwen
)

// The roles of the special tokens. RoleDocStart comes before the first token of a
// document (BOS, Beginning Of Sequence) and RoleDocEnd after the last one (EOS, End Of
// Sequence); RolePad fills a row that is not full. The chat roles mark the system message, a
// message of the user or of the assistant, a tool call and its output, the name of a role
// (header) and a message; the fill-in-the-middle roles mark the parts of a code completion.
// RoleOther is a special token that the code does not use.
//
// Revisions:
//   - 2026-12-31 15:21: initial creation
//   - 2026-12-31 15:44: RolePad, RoleSystemStart, RoleSystemEnd
const (
	RoleDocStart       = internal.RoleDocStart
	RoleDocEnd         = internal.RoleDocEnd
	RolePad            = internal.RolePad
	RoleSystemStart    = internal.RoleSystemStart
	RoleSystemEnd      = internal.RoleSystemEnd
	RoleUserStart      = internal.RoleUserStart
	RoleUserEnd        = internal.RoleUserEnd
	RoleAssistantStart = internal.RoleAssistantStart
	RoleAssistantEnd   = internal.RoleAssistantEnd
	RoleToolStart      = internal.RoleToolStart
	RoleToolEnd        = internal.RoleToolEnd
	RoleOutputStart    = internal.RoleOutputStart
	RoleOutputEnd      = internal.RoleOutputEnd
	RoleHeaderStart    = internal.RoleHeaderStart
	RoleHeaderEnd      = internal.RoleHeaderEnd
	RoleMessageStart   = internal.RoleMessageStart
	RoleMessageEnd     = internal.RoleMessageEnd
	RoleFimPrefix      = internal.RoleFimPrefix
	RoleFimMiddle      = internal.RoleFimMiddle
	RoleFimSuffix      = internal.RoleFimSuffix
	RolePromptEnd      = internal.RolePromptEnd
	RoleOther          = internal.RoleOther
)

// Specials gives all the special tokens of the file specials.txt of the package, in the
// order of the file. The caller can change the slice: each call makes a new one.
//
// Example:
//
//	for _, s := range tokenizer.Specials() {
//		fmt.Println(s.Family(), s.Role(), s.Text())
//	}
//
// Revisions:
//   - 2026-12-31 15:21: initial creation
func Specials() []Special {
	return internal.Specials()
}

// FamilySpecials gives the special tokens of family f, in the order of specials.txt.
//
// Example:
//
//	ids := map[int32]string{}
//	for _, s := range tokenizer.FamilySpecials(tokenizer.FamilyGPT4) {
//		if id, ok := s.ID(); ok {
//			ids[id] = s.Text()
//		}
//	}
//
// Revisions:
//   - 2026-12-31 15:21: initial creation
func FamilySpecials(f Family) []Special {
	return internal.FamilySpecials(f)
}

// FindSpecial gives the special token of family f with role r, and false when the family
// has no such token.
//
// Example:
//
//	bos, ok := tokenizer.FindSpecial(tokenizer.FamilyNanochat, tokenizer.RoleDocStart)
//	if ok {
//		fmt.Println(bos.Text()) // <|bos|>
//	}
//
// Revisions:
//   - 2026-12-31 15:21: initial creation
func FindSpecial(f Family, r Role) (Special, bool) {
	return internal.FindSpecial(f, r)
}
