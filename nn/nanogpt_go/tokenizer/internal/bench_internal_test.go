package internal

import (
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/thebagchi/jexp/nn/nanogpt_go/simd/algo"
)

// BenchmarkEncode measures BPE.Append with the GPT-2 vocabulary for each kernel set: the
// text of README.md, and one long piece. It needs vocab/gpt2.bin.
func BenchmarkEncode(b *testing.B) {
	root := filepath.Join("..", "..")

	v, err := LoadVocab(filepath.Join(root, "vocab", "gpt2.bin"))
	if err != nil {
		b.Skip(err)
	}

	readme, err := os.ReadFile(filepath.Join(root, "README.md"))
	if err != nil {
		b.Fatal(err)
	}

	bpe, err := NewBPE(v)
	if err != nil {
		b.Fatal(err)
	}

	const copies, long = 64, 5000

	for name, text := range map[string]string{
		"readme": strings.Repeat(string(readme), copies),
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
