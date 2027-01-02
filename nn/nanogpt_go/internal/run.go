// Package internal has the code of the nanogpt_go command: the global options and the
// command table.
package internal

import (
	"context"
	"fmt"
	"io"
	"slices"
	"strconv"
	"strings"

	"github.com/thebagchi/jexp/nn/nanogpt_go/bench"
	"github.com/thebagchi/jexp/nn/nanogpt_go/check"
	"github.com/thebagchi/jexp/nn/nanogpt_go/encode"
	"github.com/thebagchi/jexp/nn/nanogpt_go/gguf"
	"github.com/thebagchi/jexp/nn/nanogpt_go/gpt"
	"github.com/thebagchi/jexp/nn/nanogpt_go/internal/safe"
	"github.com/thebagchi/jexp/nn/nanogpt_go/prepare"
	"github.com/thebagchi/jexp/nn/nanogpt_go/sample"
	"github.com/thebagchi/jexp/nn/nanogpt_go/tokens"
	"github.com/thebagchi/jexp/nn/nanogpt_go/train"
	"github.com/thebagchi/jexp/nn/nanogpt_go/weights"
)

// Usage is the help text of the command line.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
//   - 2026-12-18 17:32: Add the exact evaluation and the encode command
//   - 2026-12-19 00:19: GGUF export and inference
//   - 2026-12-21 21:09: read and write GGUF files with several cores
//   - 2026-12-21 21:29: read the model file in parts, on several cores
//   - 2026-12-21 22:50: train the unigram tokenizer on several cores
//   - 2026-12-22 13:32: 8-bit activations with integer dot products (--int8)
//   - 2026-12-22 14:10: integer dot products for Q1_0, and an --int8 table
//   - 2026-12-27 06:00: the Q8 KV cache (--kv-q8)
//   - 2026-12-30 14:41: the commands prepare and vocab
//   - 2026-12-30 15:01: the command weights
//   - 2026-12-31 22:29: encode --input_tokens
//   - 2026-12-31 23:48: encode --doc_sep and --out_dir
//   - 2027-01-01 19:58: the float32 KV cache (--kv-f32)
//   - 2027-01-01 21:03: the Q4 and Q1 KV caches (--kv-q4, --kv-q1)
const (
	Usage = `usage: nanogpt_go [--threads=N] [--kernels=NAME] [--int8]
                  [--kv-f32 | --kv-q8 | --kv-q4 | --kv-q1] <command> [arguments]

  --threads=N      goroutines of the model, to read and write model files, and
                   to train a tokenizer (default: one for each CPU)
  --kernels=NAME   matmul kernels: avx2, sse (amd64), neon (arm64), go
                   (default: the best of this CPU)
  --int8           8-bit activations for the quantized weights (q8_0, q4_0,
                   q1_0) when the model writes text: faster, but not the
                   same results
  --kv-q8          the KV cache as Q8 blocks (default: float16 with the SIMD
                   kernels): about half the memory and faster at long
                   texts, but not the same results
  --kv-f32         the KV cache as float32 values: twice the memory of
                   the float16 cache
  --kv-q4          the KV cache as Q4_0 blocks: about a third of the memory
                   of the float16 cache, larger changes of the results
  --kv-q1          the KV cache as 1-bit values (an experiment): about a
                   tenth of the memory, much larger changes of the results
                   (only one of the --kv options)

commands:
  check <file> [<file> ...]   compare the Go model with PyTorch
                              (files from: python tools/export.py check)
  sample [options]            write text with a model file or a GGUF file, as
                              sample.py (options: nanogpt_go sample -h)
  train [config.py] [--key=value ...]
                              train a model, as train.py
  bench [options]             measure the speed of a training iteration
                              (options: nanogpt_go bench -h)
  tokens --input=FILE [options]
                              train and compare the tokenizers on a text
                              (options: nanogpt_go tokens -h)
  gguf --model=FILE [options]
                              write a model file as a GGUF file for llama.cpp
                              (--show=FILE: the keys and tensors of a GGUF file;
                              options: nanogpt_go gguf -h)
  encode --vocab=FILE --input=FILE --out=FILE [options]
                              change a text file of any size into a token file
                              (--input_tokens=FILE: the documents of a token file;
                              --doc_sep='\n\n': a start token for each document;
                              --out_dir=DIR: train.bin and val.bin;
                              options: nanogpt_go encode -h)
  prepare --dataset=NAME [options]
                              write a data set (shakespeare_char, shakespeare,
                              openwebtext) and its vocabulary, as prepare.py
                              (options: nanogpt_go prepare -h)
  vocab --gpt2 | --gpt4 | --tokenizer=FILE --out=FILE
                              write a vocabulary file (options: nanogpt_go vocab -h)
  weights --gpt2=NAME | --ckpt=FILE --out=FILE
                              write the model file of GPT-2 (gpt2, gpt2-medium,
                              gpt2-large, gpt2-xl) or of a nanoGPT ckpt.pt
                              (options: nanogpt_go weights -h)
`
)

// ThreadsFlag sets the number of goroutines of the kernels; KernelsFlag selects the
// kernel set (see gpt/internal/simd.go); IntDotFlag sets the integer dot products,
// CacheQ8Flag the Q8 KV cache, CacheF32Flag the float32 KV cache, CacheQ4Flag and
// CacheQ1Flag the Q4 and Q1 KV caches.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
//   - 2026-12-22 13:32: 8-bit activations with integer dot products (--int8)
//   - 2026-12-27 06:00: the Q8 KV cache (--kv-q8)
//   - 2027-01-01 19:58: the float32 KV cache (--kv-f32)
//   - 2027-01-01 21:03: the Q4 and Q1 KV caches (--kv-q4, --kv-q1)
const (
	ThreadsFlag  = "--threads="
	KernelsFlag  = "--kernels="
	IntDotFlag   = "--int8"
	CacheQ8Flag  = "--kv-q8"
	CacheF32Flag = "--kv-f32"
	CacheQ4Flag  = "--kv-q4"
	CacheQ1Flag  = "--kv-q1"
)

// The exit codes: ExitOK when the command succeeds, ExitError when it fails, ExitUsage
// for a wrong command line. A panic gives safe.ExitPanic (2, as the Go runtime).
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
//   - 2026-12-28 11:00: safe.ExitPanic
const (
	ExitOK    = 0
	ExitError = 1
	ExitUsage = 2
)

// Command is the function of one command: it gets the context (it ends at SIGINT or
// SIGTERM), the arguments after the command name and the goroutines and kernel set of the
// model.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
//   - 2026-12-28 12:00: the context
type Command = func(context.Context, []string, gpt.Exec) error

// Run reads the global options, then runs the command. It writes the errors and the
// usage text to errOut and gives the exit code of the process; after a panic the panic
// and the stack, and the exit code safe.ExitPanic. The command stops at the next step after
// SIGINT or SIGTERM; the exit code is then 130 or 143 (safe.Command).
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
//   - 2026-12-18 17:32: Add the exact evaluation and the encode command
//   - 2026-12-19 00:19: GGUF export and inference
//   - 2026-12-21 21:09: read and write GGUF files with several cores
//   - 2026-12-21 22:50: train the unigram tokenizer on several cores
//   - 2026-12-28 11:00: a panic gives ExitPanic (safe.Main); the commands in Dispatch
//   - 2026-12-28 12:00: SIGINT and SIGTERM (safe.Command)
func Run(errOut io.Writer, args []string) int {
	return safe.Command(errOut, func(ctx context.Context) int {
		return Dispatch(ctx, errOut, args)
	})
}

// Dispatch is Run without the handling of a panic and of the signals; the command gets ctx.
//
// Revisions:
//   - 2026-12-28 11:00: initial creation (from Run)
//   - 2026-12-28 12:00: the context
//   - 2026-12-30 14:41: the commands prepare and vocab
//   - 2026-12-30 15:01: the command weights
func Dispatch(ctx context.Context, errOut io.Writer, args []string) int {
	ex, args, err := GlobalOptions(args)
	if err != nil {
		_, _ = fmt.Fprintln(errOut, err)

		return ExitUsage
	}

	if len(args) == 0 {
		_, _ = fmt.Fprint(errOut, Usage)

		return ExitUsage
	}

	commands := map[string]Command{
		"bench": bench.RunArgs,
		"check": check.RunArgs,
		"encode": func(ctx context.Context, args []string, _ gpt.Exec) error {
			return encode.RunArgs(ctx, args)
		},
		"gguf": gguf.RunArgs,
		"prepare": func(ctx context.Context, args []string, _ gpt.Exec) error {
			return prepare.RunArgs(ctx, args)
		},
		"sample": sample.RunArgs,
		"tokens": tokens.RunArgs,
		"train":  train.RunArgs,
		"vocab": func(ctx context.Context, args []string, _ gpt.Exec) error {
			return prepare.VocabArgs(ctx, args)
		},
		"weights": func(ctx context.Context, args []string, _ gpt.Exec) error {
			return weights.RunArgs(ctx, args)
		},
	}

	run, ok := commands[args[0]]
	if !ok {
		_, _ = fmt.Fprintf(errOut, "unknown command: %s\n\n%s", args[0], Usage)

		return ExitUsage
	}

	if err := run(ctx, args[1:], ex); err != nil {
		_, _ = fmt.Fprintln(errOut, err)

		return ExitError
	}

	return ExitOK
}

// GlobalOptions reads --threads=N, --kernels=NAME, --int8 and the --kv options of the
// cache at the start of the arguments; it returns them and the other arguments. More than
// one --kv option gives ErrValue.
//
// No benchmark: it reads the command line one time.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
//   - 2026-12-19 21:41: a benchmark for each function, convention check
//   - 2026-12-22 13:32: 8-bit activations with integer dot products (--int8)
//   - 2026-12-27 06:00: the Q8 KV cache (--kv-q8)
//   - 2027-01-01 19:58: the float32 KV cache (--kv-f32); one option in GlobalOption
//   - 2027-01-01 21:03: the Q4 and Q1 KV caches (CacheFlags)
func GlobalOptions(args []string) (gpt.Exec, []string, error) {
	var (
		ex    = gpt.NewExec()
		kinds = 0
	)

	for len(args) > 0 {
		if slices.Contains(CacheFlags(), args[0]) {
			kinds++
		}

		if kinds > 1 {
			return ex, nil, fmt.Errorf("%w: more than one of %s", ErrValue,
				strings.Join(CacheFlags(), ", "))
		}

		next, ok, err := GlobalOption(ex, args[0])
		if err != nil {
			return ex, nil, err
		}

		if !ok {
			return ex, args, nil
		}

		ex, args = next, args[1:]
	}

	return ex, args, nil
}

// CacheFlags gives the --kv options of the kind of the KV cache.
//
// No benchmark: a slice literal.
//
// Revisions:
//   - 2027-01-01 21:03: initial creation
func CacheFlags() []string {
	return []string{CacheF32Flag, CacheQ8Flag, CacheQ4Flag, CacheQ1Flag}
}

// GlobalOption gives ex with the global option arg, and false if arg is not a global
// option; ErrValue for a bad number of threads.
//
// No benchmark: it reads the command line one time.
//
// Revisions:
//   - 2027-01-01 19:58: initial creation (from GlobalOptions)
//   - 2027-01-01 21:03: --kv-q4 and --kv-q1
func GlobalOption(ex gpt.Exec, arg string) (gpt.Exec, bool, error) {
	var (
		name, kernels = strings.CutPrefix(arg, KernelsFlag)
		v, threads    = strings.CutPrefix(arg, ThreadsFlag)
	)

	switch {
	case kernels:
		return ex.WithKernels(name), true, nil
	case arg == IntDotFlag:
		return ex.WithIntDot(true), true, nil
	case arg == CacheQ8Flag:
		return ex.WithCacheQ8(true), true, nil
	case arg == CacheF32Flag:
		return ex.WithCacheF32(true), true, nil
	case arg == CacheQ4Flag:
		return ex.WithCacheQ4(true), true, nil
	case arg == CacheQ1Flag:
		return ex.WithCacheQ1(true), true, nil
	case threads:
		n, err := strconv.Atoi(v)
		if err != nil || n < 1 {
			return ex, false, fmt.Errorf("%w: %s", ErrValue, arg)
		}

		return ex.WithThreads(n), true, nil
	}

	return ex, false, nil
}
