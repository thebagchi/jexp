package gguf

import (
	"context"

	"github.com/thebagchi/jexp/nn/nanogpt_go/gguf/internal"
	"github.com/thebagchi/jexp/nn/nanogpt_go/gpt"
	"github.com/thebagchi/jexp/nn/nanogpt_go/tokenizer"
)

// File is an open GGUF file: its keys and its tensor list.
//
// Revisions:
//   - 2026-12-19 00:19: initial creation
type File = internal.File

// Tensor is the name, the sizes, the type and the place of one tensor of a File.
//
// Revisions:
//   - 2026-12-19 00:19: initial creation
type Tensor = internal.Tensor

// Type is the type of the values of a tensor (ggml_type).
//
// Revisions:
//   - 2026-12-19 00:19: initial creation
type Type = internal.Type

// ExportOptions are the settings of Export.
//
// Revisions:
//   - 2026-12-19 00:19: initial creation
type ExportOptions = internal.ExportOptions

// LoadOptions are the settings of LoadWith.
//
// Revisions:
//   - 2026-12-21 21:09: initial creation
type LoadOptions = internal.LoadOptions

// Options are the options of the gguf command. Each With method gives a copy with other
// values.
//
// Revisions:
//   - 2026-12-19 00:19: initial creation
//   - 2027-01-01 00:10: the writer of the log (WithLog)
type Options = internal.Options

// The tensor types that Export writes. Open also reads Q4_1, Q5_0, Q5_1, Q2_K, Q3_K, Q4_K,
// Q5_K, Q6_K and BF16.
//
// Revisions:
//   - 2026-12-19 00:19: initial creation
//   - 2026-12-19 10:31: quantized matrices, Q1_0, SWAR decoders, var blocks
const (
	TypeF32  = internal.TypeF32
	TypeF16  = internal.TypeF16
	TypeQ8_0 = internal.TypeQ8_0
	TypeQ4_0 = internal.TypeQ4_0
	TypeQ1_0 = internal.TypeQ1_0
)

// The errors of Open, Load and Export; ErrOption is the error of Run and RunArgs for a wrong
// option.
//
// Revisions:
//   - 2026-12-19 00:19: initial creation
//   - 2027-01-01 08:01: ErrOption
var (
	ErrFormat  = internal.ErrFormat
	ErrType    = internal.ErrType
	ErrMissing = internal.ErrMissing
	ErrModel   = internal.ErrModel
	ErrOption  = internal.ErrOption
)

// Open opens a GGUF file and reads its keys and its tensor list. ReadTensor reads the data
// of a tensor.
//
// Example:
//
//	g, err := gguf.Open("out/ckpt.gguf")
//	if err != nil {
//		return err
//	}
//
//	defer func() {
//		_ = g.Close()
//	}()
//
//	arch, _ := g.String("general.architecture")
//	wte, err := g.ReadTensor("token_embd.weight")
//	if err != nil {
//		return err
//	}
//
//	fmt.Println(arch, len(wte))
//
// Revisions:
//   - 2026-12-19 00:19: initial creation
func Open(path string) (*File, error) {
	return internal.Open(path)
}

// Load reads a GGUF file of the architecture "gpt2" into a model and its vocabulary. The
// Q8_0, Q4_0 and Q1_0 matrices stay quantized (the model needs about the memory of the
// file); the matrices of the other quantized types become Q8_0, and the float matrices
// float32. A quantized model can only do the forward pass.
//
// Example:
//
//	model, vocab, err := gguf.Load("gpt2-q8_0.gguf")
//	if err != nil {
//		return err
//	}
//
//	defer model.Close()
//
//	model.Eval()
//
//	ids, err := vocab.Encode("Hello, I am a language model,")
//	if err != nil {
//		return err
//	}
//
//	opt := gpt.NewGenerateOptions(rand.New(rand.NewPCG(1, 2))).WithMaxNewTokens(20)
//	fmt.Println(vocab.Decode(model.Generate(ids, opt)))
//
// Revisions:
//   - 2026-12-19 00:19: initial creation
//   - 2026-12-19 10:31: quantized matrices, Q1_0, SWAR decoders, var blocks
//   - 2026-12-28 10:00: Close in the example
func Load(path string) (*gpt.GPT, *tokenizer.Vocab, error) {
	return internal.Load(path)
}

// LoadFloat reads a GGUF file as Load, but all tensors become float32 values: the model
// can be trained, saved and exported.
//
// Example:
//
//	model, vocab, err := gguf.LoadFloat("gpt2-q4_k_m.gguf")
//	if err != nil {
//		return err
//	}
//
//	defer model.Close()
//
//	opt := gguf.NewExportOptions("gpt2-q8_0.gguf").WithType(gguf.TypeQ8_0)
//	if err := gguf.Export(model, vocab, opt); err != nil {
//		return err
//	}
//
// Revisions:
//   - 2026-12-19 10:31: initial creation
//   - 2026-12-28 10:00: Close in the example
func LoadFloat(path string) (*gpt.GPT, *tokenizer.Vocab, error) {
	return internal.LoadFloat(path)
}

// NewLoadOptions gives the settings of LoadWith to read a file as Load, with one goroutine for
// each CPU. WithThreads sets the number of goroutines, WithFloat gives a float32 model.
//
// Example:
//
//	opt := gguf.NewLoadOptions("gpt2-q8_0.gguf").WithThreads(4)
//
//	model, vocab, err := gguf.LoadWith(opt)
//	if err != nil {
//		return err
//	}
//
//	defer model.Close()
//
//	fmt.Println(model.Quantized(), vocab.Size())
//
// Revisions:
//   - 2026-12-21 21:09: initial creation
//   - 2026-12-28 10:00: Close in the example
func NewLoadOptions(path string) LoadOptions {
	return internal.NewLoadOptions(path)
}

// LoadWith reads a GGUF file as Load, with the settings opt.
//
// Example:
//
//	opt := gguf.NewLoadOptions("gpt2-q8_0.gguf").WithFloat().WithThreads(2)
//
//	model, _, err := gguf.LoadWith(opt)
//	if err != nil {
//		return err
//	}
//
//	defer model.Close()
//
//	fmt.Println(model.Quantized()) // false
//
// Revisions:
//   - 2026-12-21 21:09: initial creation
//   - 2026-12-28 10:00: Close in the example
func LoadWith(opt LoadOptions) (*gpt.GPT, *tokenizer.Vocab, error) {
	return internal.LoadWith(opt)
}

// Export writes a model and its vocabulary as a GGUF file that llama.cpp can read. It gives
// ErrModel for a nil or closed model, a nil or empty vocabulary, or more tokens than
// vocab_size.
//
// Example:
//
//	model, _, err := gpt.Load("out/ckpt.bin")
//	if err != nil {
//		return err
//	}
//
//	defer model.Close()
//
//	vocab, err := tokenizer.LoadVocab("vocab/gpt2.bin")
//	if err != nil {
//		return err
//	}
//
//	opt := gguf.NewExportOptions("out/ckpt.gguf").WithType(gguf.TypeQ8_0).WithName("gpt2")
//	if err := gguf.Export(model, vocab, opt); err != nil {
//		return err
//	}
//
// Revisions:
//   - 2026-12-19 00:19: initial creation
//   - 2026-12-28 10:00: Close in the example
//   - 2026-12-29 09:00: ErrModel for no model or no vocabulary
func Export(m *gpt.GPT, vocab *tokenizer.Vocab, opt ExportOptions) error {
	return internal.Export(m, vocab, opt)
}

// NewExportOptions gives the settings of Export to write out, with float32 matrices.
// WithType sets the type of the matrices, WithName the model name, WithThreads the number of
// goroutines (one for each CPU if it is not set).
//
// Example:
//
//	model, _, err := gpt.Load("out/ckpt.bin")
//	if err != nil {
//		return err
//	}
//
//	defer model.Close()
//
//	vocab, err := tokenizer.LoadVocab("vocab/shakespeare_char.bin")
//	if err != nil {
//		return err
//	}
//
//	opt := gguf.NewExportOptions("out/ckpt.gguf").WithType(gguf.TypeF16)
//	if err := gguf.Export(model, vocab, opt); err != nil {
//		return err
//	}
//
// Revisions:
//   - 2026-12-19 00:19: initial creation
//   - 2026-12-21 21:09: read and write GGUF files with several cores
//   - 2026-12-28 10:00: Close in the example
func NewExportOptions(out string) ExportOptions {
	return internal.NewExportOptions(out)
}

// ParseType gives the tensor type with a name, for example "q8_0".
//
// Example:
//
//	t, err := gguf.ParseType("q4_0")
//	if err != nil {
//		return err
//	}
//
//	fmt.Println(t) // Q4_0
//
// Revisions:
//   - 2026-12-19 00:19: initial creation
func ParseType(name string) (Type, error) {
	return internal.ParseType(name)
}

// NewOptions gives the options of the gguf command to write the GGUF file of a model file:
// the model file with the extension .gguf, float32 matrices, and the vocabulary of the data
// set of the model, and the log on standard output. WithOut, WithType, WithVocab, WithThreads
// and WithLog change them.
//
// Example:
//
//	opt := gguf.NewOptions("out/ckpt.bin").
//		WithOut("out/ckpt-q8_0.gguf").
//		WithType("q8_0").
//		WithLog(&log). // the line of the file; nil for none
//		WithProgress(bar) // a progress.Func; nil for none
//	if err := gguf.Run(ctx, opt); err != nil {
//		return err
//	}
//
// Revisions:
//   - 2026-12-19 00:19: initial creation
//   - 2026-12-21 21:09: read and write GGUF files with several cores
//   - 2027-01-01 00:10: WithLog and the context in the example
//   - 2027-01-01 07:21: WithProgress in the example
func NewOptions(model string) Options {
	return internal.NewOptions(model)
}

// Run writes the GGUF file of a model file, and writes a summary to standard output. It
// stops before the export when ctx ends. The error is then the cause of ctx
// (context.Cause).
//
// Example:
//
//	opt := gguf.NewOptions("out/ckpt.bin").WithVocab("vocab/gpt2.bin")
//	if err := gguf.Run(ctx, opt); err != nil {
//		return err
//	}
//
// Revisions:
//   - 2026-12-19 00:19: initial creation
//   - 2026-12-28 12:00: the context (stop at the next step)
func Run(ctx context.Context, opt Options) error {
	return internal.Run(ctx, opt)
}

// RunArgs is Run for the command line: args are the options of the command gguf, and ex
// has the number of goroutines. With --show=FILE it writes the keys and the tensors of a
// GGUF file. It stops as Run when ctx ends. The error is then the cause of ctx
// (context.Cause).
//
// Example:
//
//	args := []string{"--model=out/ckpt.bin", "--type=q8_0"}
//	if err := gguf.RunArgs(ctx, args, gpt.NewExec().WithThreads(4)); err != nil {
//		return err
//	}
//
// Revisions:
//   - 2026-12-19 00:19: initial creation
//   - 2026-12-21 21:09: read and write GGUF files with several cores
//   - 2026-12-28 12:00: the context (stop at the next step)
func RunArgs(ctx context.Context, args []string, ex gpt.Exec) error {
	return internal.RunArgs(ctx, args, ex)
}
