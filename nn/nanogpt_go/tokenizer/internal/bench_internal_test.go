package internal

import (
	"fmt"
	"io"
	"math/rand/v2"
	"os"
	"path/filepath"
	"runtime"
	"strings"
	"testing"
	"unicode"

	"github.com/thebagchi/jexp/nn/nanogpt_go/simd/algo"
)

// BenchSize is the size of the vocabularies that the benchmarks train; BenchCopies is the
// number of copies of readme.txt in the text that they encode and split; WideCopies is the
// number of copies of WideText.
//
// Revisions:
//   - 2026-12-19 21:41: initial creation
//   - 2026-12-22 09:57: a fixed text for the tokenizer benchmarks
const (
	BenchSize   = 1024
	BenchCopies = 16
	WideCopies  = 8192
)

// EnvText is the variable with the path of a large text for BenchmarkEncodeText, for
// example the first 100 MB of OpenWebText (README, section 5.1); TextBytes is the most
// bytes that the benchmark reads from it.
//
// Revisions:
//   - 2026-12-30 20:29: initial creation
const (
	EnvText   = "NANOGPT_ENCODE_TEXT"
	TextBytes = 32 << 20
)

// EntryBytes is the number of bytes of an entry of a PairTable.
//
// Revisions:
//   - 2026-12-19 21:41: initial creation
const (
	EntryBytes = 8
)

// WideText has characters that are not ASCII, white space that is not ASCII, numbers and
// contractions: the slow paths of the split rules.
//
// Revisions:
//   - 2026-12-19 21:41: initial creation
const (
	WideText = "café naïve Straße 12345678 " +
		"\u65e5\u672c\u8a9e\u306e\u6587\u7ae0\u3067\u3059\u3002" +
		"\u00a0 x\n\n  y's\tΩμέγα 3.14\r\n"
)

// BenchKind is a kind of vocabulary with the name that the tokens command gives it.
//
// Revisions:
//   - 2026-12-19 21:41: initial creation
type BenchKind struct {
	name string
	kind Kind
}

// BenchVocab is a vocabulary with its name.
//
// Revisions:
//   - 2026-12-19 21:41: initial creation
type BenchVocab struct {
	name  string
	vocab *Vocab
}

// BenchKinds gives the kinds that the benchmarks train.
//
// Revisions:
//   - 2026-12-19 21:41: initial creation
func BenchKinds() []BenchKind {
	return []BenchKind{
		{name: "char", kind: KindChars},
		{name: "bytebpe", kind: KindBytes},
		{name: "spbpe", kind: KindSentenceBPE},
		{name: "unigram", kind: KindUnigram},
		{name: "wordpiece", kind: KindWordPiece},
		{name: "superbpe", kind: KindSuperBPE},
		{name: "gpt4bpe", kind: KindGPT4},
		{name: "qwen2", kind: KindQwen2},
		{name: "qwen35", kind: KindQwen35},
	}
}

// BenchTexts gives the texts that the benchmarks encode and split: copies of readme.txt, and
// copies of WideText.
//
// Revisions:
//   - 2026-12-19 21:41: initial creation
//   - 2026-12-22 09:57: a fixed text for the tokenizer benchmarks
func BenchTexts(tb testing.TB) map[string]string {
	tb.Helper()

	return map[string]string{
		"readme": strings.Repeat(ReadReadme(tb), BenchCopies),
		"wide":   strings.Repeat(WideText, WideCopies),
	}
}

// Gpt2 gives the vocabulary of GPT-2, or skips the benchmark if vocab/gpt2.bin is not there.
//
// Revisions:
//   - 2026-12-19 21:41: initial creation
func Gpt2(tb testing.TB) *Vocab {
	tb.Helper()

	v, err := LoadVocab(filepath.Join("..", "..", "vocab", "gpt2.bin"))
	if err != nil {
		tb.Skip(err)
	}

	return v
}

// BenchVocabs trains a vocabulary of BenchSize tokens of each kind on readme.txt, and adds
// the vocabulary of GPT-2 if vocab/gpt2.bin is there.
//
// Revisions:
//   - 2026-12-19 21:41: initial creation
//   - 2026-12-22 09:57: a fixed text for the tokenizer benchmarks
func BenchVocabs(tb testing.TB) []BenchVocab {
	tb.Helper()

	var (
		text   = ReadReadme(tb)
		vocabs []BenchVocab
	)

	for _, k := range BenchKinds() {
		v, err := Train(k.kind, text, BenchSize)
		if err != nil {
			tb.Fatal(err)
		}

		vocabs = append(vocabs, BenchVocab{name: k.name, vocab: v})
	}

	if v, err := LoadVocab(filepath.Join("..", "..", "vocab", "gpt2.bin")); err == nil {
		vocabs = append(vocabs, BenchVocab{name: "gpt2", vocab: v})
	}

	return vocabs
}

// BenchmarkEncode measures BPE.Append with the GPT-2 vocabulary for each kernel set: the
// text of readme.txt, and one long piece. It needs vocab/gpt2.bin.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
//   - 2026-12-22 09:57: a fixed text for the tokenizer benchmarks
func BenchmarkEncode(b *testing.B) {
	bpe, err := NewBPE(Gpt2(b))
	if err != nil {
		b.Fatal(err)
	}

	const copies, long = 64, 5000

	for name, text := range map[string]string{
		"readme": strings.Repeat(ReadReadme(b), copies),
		"long":   strings.Repeat("=", long),
	} {
		for _, k := range algo.AllKernels() {
			b.Run(name+"/"+k.Name(), func(b *testing.B) {
				bpe.kernels = k

				b.SetBytes(int64(len(text)))

				for b.Loop() {
					if _, err := bpe.Append(nil, text); err != nil {
						b.Fatal(err)
					}
				}
			})
		}
	}
}

// BenchmarkEncodeText measures Encoder.AddText with the GPT-2 vocabulary on one goroutine,
// on the first TextBytes of the text of EnvText: a text with many different words, whose
// tables do not stay in the caches as those of readme.txt do. It is skipped when EnvText is
// not set.
//
// Revisions:
//   - 2026-12-30 20:29: initial creation
func BenchmarkEncodeText(b *testing.B) {
	path := os.Getenv(EnvText)
	if path == "" {
		b.Skip(EnvText + " is not set")
	}

	bpe, err := NewBPE(Gpt2(b))
	if err != nil {
		b.Fatal(err)
	}

	f, err := os.Open(path) //nolint:gosec // the text of the benchmark
	if err != nil {
		b.Fatal(err)
	}

	raw, err := io.ReadAll(io.LimitReader(f, TextBytes))
	_ = f.Close()

	if err != nil {
		b.Fatal(err)
	}

	var (
		text = string(raw)
		ids  = make([]int32, 0, len(text)/TokenBytes)
	)

	b.SetBytes(int64(len(text)))

	for b.Loop() {
		e := bpe.NewEncoder(ids[:0])
		if err := e.AddText(text); err != nil {
			b.Fatal(err)
		}
	}
}

// BenchmarkEncodeKind measures Vocab.Encode with a vocabulary of each kind (BenchVocabs) on
// the texts of BenchTexts. The char vocabulary encodes only readme.txt.
//
// Revisions:
//   - 2026-12-19 21:41: initial creation
//   - 2026-12-22 09:57: a fixed text for the tokenizer benchmarks
func BenchmarkEncodeKind(b *testing.B) {
	texts := BenchTexts(b)

	for _, v := range BenchVocabs(b) {
		for name, text := range texts {
			if v.vocab.kind == KindChars && name != "readme" {
				continue // only the characters of readme.txt are tokens
			}

			b.Run(v.name+"/"+name, func(b *testing.B) {
				b.SetBytes(int64(len(text)))

				for b.Loop() {
					if _, err := v.vocab.Encode(text); err != nil {
						b.Fatal(err)
					}
				}
			})
		}
	}
}

// BenchmarkDecode measures Vocab.Decode with a vocabulary of each kind on the tokens of
// readme.txt. The bytes are the bytes of the text.
//
// Revisions:
//   - 2026-12-19 21:41: initial creation
//   - 2026-12-22 09:57: a fixed text for the tokenizer benchmarks
func BenchmarkDecode(b *testing.B) {
	text := BenchTexts(b)["readme"]

	for _, v := range BenchVocabs(b) {
		ids, err := v.vocab.Encode(text)
		if err != nil {
			b.Fatal(err)
		}

		b.Run(v.name, func(b *testing.B) {
			b.SetBytes(int64(len(text)))

			for b.Loop() {
				_ = v.vocab.Decode(ids)
			}
		})
	}
}

// BenchmarkOldDecode measures OldDecode as BenchmarkDecode, to compare the two.
//
// Revisions:
//   - 2026-12-31 22:45: initial creation
func BenchmarkOldDecode(b *testing.B) {
	text := BenchTexts(b)["readme"]

	for _, v := range BenchVocabs(b) {
		ids, err := v.vocab.Encode(text)
		if err != nil {
			b.Fatal(err)
		}

		b.Run(v.name, func(b *testing.B) {
			b.SetBytes(int64(len(text)))

			for b.Loop() {
				_ = OldDecode(v.vocab, ids)
			}
		})
	}
}

// BenchmarkTrain measures Train for each kind on readme.txt, with BenchSize tokens.
//
// Revisions:
//   - 2026-12-19 21:41: initial creation
//   - 2026-12-22 09:57: a fixed text for the tokenizer benchmarks
func BenchmarkTrain(b *testing.B) {
	text := ReadReadme(b)

	for _, k := range BenchKinds() {
		b.Run(k.name, func(b *testing.B) {
			b.SetBytes(int64(len(text)))

			for b.Loop() {
				if _, err := Train(k.kind, text, BenchSize); err != nil {
					b.Fatal(err)
				}
			}
		})
	}
}

// BenchmarkTrainThreads measures the training of KindUnigram on readme.txt with different
// numbers of goroutines.
//
// Revisions:
//   - 2026-12-21 22:50: initial creation
//   - 2026-12-22 09:57: a fixed text for the tokenizer benchmarks
func BenchmarkTrainThreads(b *testing.B) {
	text := ReadReadme(b)

	for _, threads := range []int{1, 2, 4, runtime.NumCPU()} {
		b.Run(fmt.Sprintf("threads=%d", threads), func(b *testing.B) {
			opt := NewOptions(KindUnigram, BenchSize).WithThreads(threads)

			b.SetBytes(int64(len(text)))

			for b.Loop() {
				if _, err := TrainWith(text, opt); err != nil {
					b.Fatal(err)
				}
			}
		})
	}
}

// BenchmarkCountWords measures CountWords with each split rule on readme.txt.
//
// Revisions:
//   - 2026-12-19 21:41: initial creation
//   - 2026-12-20 21:44: split text with wide characters faster
//   - 2026-12-22 09:57: a fixed text for the tokenizer benchmarks
func BenchmarkCountWords(b *testing.B) {
	text := BenchTexts(b)["readme"]

	for _, rule := range []Rule{RuleGPT2, RuleWords, RuleGPT4, RuleQwen2, RuleQwen35} {
		b.Run(RuleName(rule), func(b *testing.B) {
			split := NewSplitter(algo.AllKernels()[0], rule, LazyClasses())

			b.SetBytes(int64(len(text)))

			for b.Loop() {
				_ = CountWords(split, text)
			}
		})
	}
}

// RuleName gives the name of a split rule for the name of a benchmark.
//
// Revisions:
//   - 2026-12-19 21:41: initial creation
func RuleName(rule Rule) string {
	return [...]string{"gpt2", "words", "gpt4", "qwen2", "qwen35"}[rule]
}

// BenchmarkSplit measures Splitter.Reset and Splitter.Next with each split rule and kernel
// set on the texts of BenchTexts.
//
// Revisions:
//   - 2026-12-19 21:41: initial creation
//   - 2026-12-20 21:44: split text with wide characters faster
//   - 2026-12-22 11:19: split the text into pieces faster
func BenchmarkSplit(b *testing.B) {
	texts := BenchTexts(b)

	for _, rule := range []Rule{RuleGPT2, RuleWords, RuleGPT4, RuleQwen2, RuleQwen35} {
		for name, text := range texts {
			for _, k := range algo.AllKernels() {
				b.Run(RuleName(rule)+"/"+name+"/"+k.Name(), func(b *testing.B) {
					split := NewSplitter(k, rule, LazyClasses())

					b.SetBytes(int64(len(text)))

					for b.Loop() {
						split.Reset(text)

						for range split.Pieces() {
						}
					}
				})
			}
		}
	}
}

// BenchmarkRuneClasses measures NewRuneClasses. The bytes are the characters of Unicode.
//
// Revisions:
//   - 2026-12-20 21:44: initial creation
func BenchmarkRuneClasses(b *testing.B) {
	b.SetBytes(unicode.MaxRune + 1)

	for b.Loop() {
		_ = NewRuneClasses()
	}
}

// BenchmarkNewVocab measures NewVocab, which makes the encoder, for each vocabulary of
// BenchVocabs. The bytes are the bytes of the tokens.
//
// Revisions:
//   - 2026-12-19 21:41: initial creation
func BenchmarkNewVocab(b *testing.B) {
	for _, v := range BenchVocabs(b) {
		b.Run(v.name, func(b *testing.B) {
			b.SetBytes(int64(TokenLen(v.vocab)))

			for b.Loop() {
				_, err := NewVocab(v.vocab.kind, v.vocab.tokens, v.vocab.values)
				if err != nil {
					b.Fatal(err)
				}
			}
		})
	}
}

// TokenLen gives the number of bytes of all tokens of a vocabulary.
//
// Revisions:
//   - 2026-12-19 21:41: initial creation
func TokenLen(v *Vocab) int {
	n := 0

	for _, tok := range v.tokens {
		n += len(tok)
	}

	return n
}

// BenchmarkVocabFile measures Vocab.Bytes and ParseVocab (which makes the encoder) with the
// vocabulary of GPT-2 and a unigram vocabulary, which has values.
//
// Revisions:
//   - 2026-12-19 21:41: initial creation
func BenchmarkVocabFile(b *testing.B) {
	unigram, err := Train(KindUnigram, ReadReadme(b), BenchSize)
	if err != nil {
		b.Fatal(err)
	}

	for _, v := range []BenchVocab{
		{name: "gpt2", vocab: Gpt2(b)},
		{name: "unigram", vocab: unigram},
	} {
		data := v.vocab.Bytes()

		b.Run("bytes/"+v.name, func(b *testing.B) {
			b.SetBytes(int64(len(data)))

			for b.Loop() {
				_ = v.vocab.Bytes()
			}
		})

		b.Run("parse/"+v.name, func(b *testing.B) {
			b.SetBytes(int64(len(data)))

			for b.Loop() {
				if _, err := ParseVocab(data); err != nil {
					b.Fatal(err)
				}
			}
		})
	}
}

// BenchmarkTokenBytes measures Vocab.TokenBytes with the vocabulary of GPT-2.
//
// Revisions:
//   - 2026-12-19 21:41: initial creation
func BenchmarkTokenBytes(b *testing.B) {
	v := Gpt2(b)

	b.SetBytes(int64(TokenLen(v)))

	for b.Loop() {
		_ = v.TokenBytes()
	}
}

// BenchmarkMerges measures Vocab.Merges with the vocabulary of GPT-2.
//
// Revisions:
//   - 2026-12-21 06:37: initial creation
func BenchmarkMerges(b *testing.B) {
	v := Gpt2(b)

	b.SetBytes(int64(TokenLen(v)))

	for b.Loop() {
		_ = v.Merges()
	}
}

// BenchmarkPairTable measures PairTable.Find for all pairs of the GPT-2 vocabulary. The
// bytes are the bytes of the entries.
//
// Revisions:
//   - 2026-12-19 21:41: initial creation
//   - 2026-12-20 20:39: build the vocabulary faster
func BenchmarkPairTable(b *testing.B) {
	var (
		v     = Gpt2(b)
		words = NewWordTable(v.tokens)
	)

	entries, err := PairEntries(v, &words)
	if err != nil {
		b.Fatal(err)
	}

	table := NewPairTable(entries)

	b.SetBytes(int64(len(entries) * EntryBytes))

	for b.Loop() {
		for _, e := range entries {
			a, c, _ := PairOf(e)
			_ = table.Find(a, c)
		}
	}
}

// BenchmarkPairNumbers measures PairNumbers.Number for all pairs of GPT-2 tokens of readme.txt,
// in a new small table: it grows, as the trainer needs it.
//
// Revisions:
//   - 2026-12-21 22:15: initial creation
//   - 2026-12-22 09:57: a fixed text for the tokenizer benchmarks
func BenchmarkPairNumbers(b *testing.B) {
	text := ReadReadme(b)

	ids, err := Gpt2(b).Encode(text)
	if err != nil {
		b.Fatal(err)
	}

	b.SetBytes(int64(len(text)))

	for b.Loop() {
		numbers := NewPairNumbers(NumberBits / 2)
		for i := range len(ids) - 1 {
			numbers.Number(Pair{a: ids[i], b: ids[i+1], inside: false}.Key())
		}
	}
}

// BenchmarkPairQueue measures PairQueue.Push and PairQueue.Pop: all tokens of GPT-2 as the
// texts of the pairs, with counts that are often equal. The bytes are the bytes of the items.
//
// Revisions:
//   - 2026-12-21 22:15: initial creation
func BenchmarkPairQueue(b *testing.B) {
	var (
		tokens = Gpt2(b).tokens
		rng    = rand.New(rand.NewPCG(1, 2))
		items  = make([]QueueItem, len(tokens))
		queue  = PairQueue{items: nil, compare: func(x, y int32) int {
			return CompareTexts(tokens[x], tokens[y])
		}}
	)

	for i, tok := range tokens {
		items[i] = NewQueueItem(int32(i), MinCount+rng.IntN(100), tok)
	}

	b.SetBytes(int64(len(items) * 3 * WordBytes))

	for b.Loop() {
		for _, item := range items {
			queue.Push(item)
		}

		for range items {
			queue.Pop()
		}
	}
}

// BenchmarkWordTable measures KeyOf and WordTable.Find for the tokens of the GPT-2
// vocabulary that have at most MaxWord bytes.
//
// Revisions:
//   - 2026-12-19 21:41: initial creation
func BenchmarkWordTable(b *testing.B) {
	var (
		v     = Gpt2(b)
		table = NewWordTable(v.tokens)
		words []string
		n     int
	)

	for _, tok := range v.tokens {
		if len(tok) > 0 && len(tok) <= MaxWord {
			words = append(words, string(tok))
			n += len(tok)
		}
	}

	b.SetBytes(int64(n))

	for b.Loop() {
		for _, w := range words {
			_, _ = table.Find(KeyOf(w, 0, len(w)))
		}
	}
}

// BenchmarkTrie measures Trie.Longest at each position of readme.txt with the tokens of a
// unigram vocabulary.
//
// Revisions:
//   - 2026-12-19 21:41: initial creation
//   - 2026-12-22 09:57: a fixed text for the tokenizer benchmarks
func BenchmarkTrie(b *testing.B) {
	text := ReadReadme(b)

	v, err := Train(KindUnigram, text, BenchSize)
	if err != nil {
		b.Fatal(err)
	}

	trie, err := NewTrie(Texts(v.tokens))
	if err != nil {
		b.Fatal(err)
	}

	b.SetBytes(int64(len(text)))

	for b.Loop() {
		for at := range len(text) {
			_, _ = trie.Longest(text[at:])
		}
	}
}
