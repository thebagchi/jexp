// Package gpt is the GPT-2 model of nanogpt_go, in pure Go, with only the standard library.
// It follows nanoGPT (model.py, train.py, sample.py) and llm.c (train_gpt2.c).
// It runs on the CPU. It reads the train.bin and val.bin files of nanoGPT.
//
// # Platforms
//
// The code must build and run on linux/arm64 (Jetson Orin Nano) and linux/amd64 (x86 PC).
// The rules:
//
//   - Pure Go is the default path. It must give the same results on both platforms
//     (float32 rounding differences only, for example from fused multiply-add on arm64).
//   - The model files and the .bin token files are little-endian. Both platforms are
//     little-endian. The code reads them with encoding/binary, or with an unsafe view
//     only after a byte-order check.
//   - mmap of the .bin files uses syscall.Mmap (Linux). Other systems use a normal read.
//   - Code for one platform (SIMD) goes in files with build tags:
//     gpt/internal/simd_arm64.go and gpt/internal/simd_amd64.go, and the pure-Go file
//     gpt/internal/simd_other.go with the tag (!arm64 && !amd64) || purego.
//     The check command must pass with each kernel set.
//   - Each phase ends with: go vet for linux and darwin, amd64 and arm64, with and
//     without the purego tag; the linter for amd64, arm64, purego and darwin; and a test
//     run on the PC and on the Jetson.
//
// # The model
//
// The model is the same as GPT in nanoGPT's model.py:
//
//	token ids (B, T)
//	  -> wte (token embedding) + wpe (position embedding)    (B, T, C)
//	  -> n_layer blocks:
//	       x = x + c_proj(attention(c_attn(ln_1(x))))       attention, n_head heads
//	       x = x + c_proj(gelu(c_fc(ln_2(x))))              MLP, C -> 4C -> C
//	  -> ln_f                                               (B, T, C)
//	  -> lm_head (the same matrix as wte)                   (B, T, V) = logits
//	  -> cross-entropy with the targets                     loss
//
// B is the batch size, T is the sequence length, C is n_embd, V is vocab_size.
//
// # The files
//
// Only main.go is in the top folder. Each other part is a package in its own folder.
// Each package is a facade (the package comment, type aliases, one-line re-exports, and
// functions that make one call), and all code is in its child package internal. All
// names in internal start with a capital letter; struct fields do not. Thus
// "gpt/internal/model.go" is the file of "model.go" below.
//
//	main.go          func main only: it calls internal.Run
//	LICENSE          MIT
//	internal/run.go  the command line: nanogpt_go [--threads=N] [--kernels=NAME]
//	                 <command> [arguments]; the usage text and the command table
//	go.mod           the module (go 1.27); in the jexp repository it is in the top folder.
//	                 Each package name starts with github.com/thebagchi/jexp/nn/nanogpt_go.
//	                 The program has no dependencies. golangci-lint v2.13.2 is a tool
//	                 dependency only (the tool line and its indirect requires); the build
//	                 of nanogpt_go does not use it.
//	go.sum           the checksums of the tool dependency
//	.golangci.yml    the lint rules: 24 linters of an earlier project, and since 2026-12-11
//	                 84 more (108 of the 115 linters of v2.13.2; the declined ones
//	                 and the reasons are at the end of the file). depguard allows only
//	                 the standard library and jexp: no dependencies. wrapcheck
//	                 does not check the errors that come from an internal package.
//	                 All 6 formatters are on (gofmt, gci, gofumpt, goimports,
//	                 golines, swaggo), with every setting written out.
//	                 Run: go tool golangci-lint run ./...
//	                 Format: go tool golangci-lint fmt ./...
//	                 A const or var block has its comment above it, and no comment
//	                 and no blank line in it; no linter checks this.
//	gpt/doc.go       this description and the TODO list
//	gpt/gpt.go       the facade of the model: GPT, Config, Info, Exec,
//	                 GenerateOptions, New(), Load(), NewConfig(), NewExec(),
//	                 NewAdamW(), ...
//	gpt/internal/api.go  the constructors and the getters of Config, Info, Exec and
//	                 GenerateOptions, and Params(), Grads() of GPT
//	gpt/internal/adamw.go  the settings of an AdamW step, for Update()
//	gpt/internal/kernels.go  the forward pass and the backward pass of each layer:
//	                 encoder, layernorm, matmul, attention, gelu, residual,
//	                 cross-entropy. The shape types (Dims, Rows, MatmulDims) carry the
//	                 goroutine pool; with the argument types (Affine, GradIO,
//	                 NormSaved) each function has 4 parameters or less.
//	gpt/internal/model.go  Config, the parameter layout (TensorSpecs: 16 tensors in
//	                 one flat block), the activations, New(), Close(), Forward(),
//	                 Backward(), ClipGradNorm(), Update() (AdamW), InitWeights(),
//	                 CropBlockSize(), Logits(), SetThreads(), Threads(). There are no
//	                 global variables.
//	gpt/internal/checkpoint.go  Save() and Load() of a model file: a 256-byte header
//	                 (the size of the model, the data set name, iter_num,
//	                 best_val_loss), the parameters and, as an option, the AdamW
//	                 state. Save writes a temporary file, then renames it.
//	gpt/internal/generate.go  Generate(): temperature, top_k and a random draw, as
//	                 generate() in model.py
//	gpt/internal/exec.go  Exec (threads and kernels), Apply(), Kernels()
//	gpt/internal/gemm.go  the blocked product of all matmuls with many rows, forward
//	                 and backward (GotoBLAS method: packed blocks of B and A, a tile
//	                 kernel of simd/algo with the sums in registers: neon 8 x 12 and
//	                 8 x 8 for the edge, avx2 4 x 16, sse and go 4 x 8); GemmInit (C =
//	                 res + bias + A . B, written by each goroutine for its own tiles);
//	                 column groups for products with few rows
//	gpt/internal/team.go  Team: the goroutines of a Pool stay alive between the
//	                 parallel regions (ParallelFor); a waiting goroutine checks for work
//	                 for 1 ms, then sleeps on a channel
//	simd/algo/algo.go  the facade of the kernels that gpt uses
//	simd/algo/internal/kernels.go, tile.go  the kernel sets (dot4: matmul forward and
//	                 attention scores; axpy4 and ger4; tile and narrow: the blocked
//	                 product of gemm.go; packRows, packPanel and packColumns: the copies
//	                 of A and B for it), TileArgs, and the pure-Go set "go"
//	simd/algo/internal/softmax.go, softmax_arm64.go, softmax_arm64.s  ExpSum: the exp
//	                 and the sum of a softmax row, and SoftmaxGrad, its gradient (NEON 4
//	                 lanes)
//	simd/algo/internal/expsum.h, softgrad.h, softmax_amd64.go, softmax_*_amd64.s,
//	                 softgrad_*_amd64.s  ExpSum and SoftmaxGrad of the avx512, avx2 and
//	                 sse sets, one source for each (16, 8 and 4 lanes)
//	simd/algo/internal/expscores.go, expscores.h, expscores_*.go, expscores_*.s
//	                 ExpScores: the float64 exp of all scores and their sum (the exact
//	                 draw of Sampler.Draw) with the operations of math.Exp of Go on each
//	                 target (arm64; amd64 with FMA, and without FMA for sse), thus the
//	                 same bits
//	simd/algo/internal/layernorm.go, layernorm_arm64.go, layernorm_arm64.s  NormArgs
//	                 and the layernorm of one row, forward and backward (NEON 8 lanes
//	                 with float32 sums; Go with float64 mean and variance)
//	simd/algo/internal/layernorm.h, layernorm_amd64.go, layernorm_avx512_amd64.s,
//	                 layernorm_avx2_amd64.s, layernorm_sse_amd64.s  the layernorm of
//	                 the avx512, avx2 and sse sets, one source (steps of 32, 16 and 8
//	                 floats with float32 sums, as NEON; other rows go to the next set)
//	simd/algo/internal/packcols.h, packcols_amd64.go, packcols_*_amd64.s  packColumns
//	                 of the avx512, avx2 and sse sets, one source (4x4 transposes of
//	                 16, 16 and 8 columns); packRows and packPanel stay Go on amd64
//	simd/algo/internal/mathf.go, gelu.go  Expf, Erff and NormCDF (float32 exp and erf
//	                 for the softmax and the GELU); the GELU of the go set
//	simd/algo/internal/simd_amd64.go, simd_amd64.s  "avx2" (AVX2 and FMA, chosen only
//	                 if CPUID and XGETBV say that the CPU and the OS support it),
//	                 "avx512" (AVX-512 with VNNI, under the same check; the lane kernels
//	                 of lanes_avx512_amd64.h, the other kernels of avx2) and "sse" (SSE2
//	                 is in all amd64 CPUs)
//	simd/algo/internal/simd_arm64.go, simd_arm64.s  "neon" (Advanced SIMD with FMLA)
//	simd/algo/internal/gelu.h  the GELU of the SIMD sets, one source for all targets
//	                 (after ISPC): the GELU_CDF macro and the constant table
//	simd/algo/internal/gelu_arm64.go, gelu_arm64.s  the GELU of the neon set (4 lanes)
//	simd/algo/internal/gelu_amd64.go, gelu_avx512_amd64.s, gelu_avx2_amd64.s,
//	                 gelu_sse_amd64.s  the GELU of the avx512 set (16 lanes, then as
//	                 avx2), of the avx2 set (8 lanes, then one SSE step of 4, then Go)
//	                 and of the sse set (4 lanes, then Go)
//	simd/algo/internal/adamw.go, adamw.h  AdamArgs and the AdamW step of the go set;
//	                 the ADAMW_STEP macro, one source for the SIMD sets
//	simd/algo/internal/adamw_arm64.go, adamw_arm64.s, adamw_amd64.go,
//	                 adamw_avx512_amd64.s, adamw_avx2_amd64.s, adamw_sse_amd64.s  the
//	                 AdamW step of the neon, avx512, avx2 and sse sets (the lanes as for
//	                 the GELU)
//	simd/algo/internal/lanes_arm64.h, lanes_avx512_amd64.h, lanes_avx2_amd64.h,
//	                 lanes_sse_amd64.h  the lane macros of each target, with the same
//	                 names (F_MUL, F_FMA, F_SELECT, ...): math on varying and uniform
//	                 values, the destination first. They and the .s files use the
//	                 intrinsic macros of simd/arch (NEON_VFMAQ_F32, FMA_MM256_FMADD_PS,
//	                 ...)
//	simd/algo/internal/arch_amd64.h, arch_arm64.h  written by simd/gen: they include
//	                 the headers of simd/arch that the assembly uses, with a hash of
//	                 those headers (go build does not see a change in a header
//	                 outside the package)
//	simd/algo/internal/simd_other.go  no assembly: other platforms, or the purego
//	                 build tag
//	simd/algo/internal/text.go, text.h, text_arm64.go, text_arm64.s, text_amd64.go,
//	                 text_avx512_amd64.s, text_avx2_amd64.s, text_sse_amd64.s  the text
//	                 kernels of the tokenizers: classify (one bit for each byte and
//	                 class, 64 bytes at a time) and minIndex (the pair with the lowest
//	                 rank)
//	tokenizer/tokenizer.go  the facade of the tokenizers: Vocab, LoadVocab(), Train()
//	tokenizer/internal/vocab.go  the vocabulary file and its kinds: Encode(), Decode(),
//	                 Save()
//	tokenizer/internal/split.go  the split pattern of GPT-2 as operations on bit masks,
//	                 with the classify kernel
//	tokenizer/internal/split_gpt4.go  the split patterns of GPT-4 (and Llama 3) and Qwen
//	tokenizer/internal/bpe.go  byte pair encoding: the byte-level BPE of GPT-2 (the ids
//	                 of tiktoken) and the BPE of SentencePiece
//	tokenizer/internal/unigram.go, trie.go  the Unigram model of SentencePiece: the most
//	                 probable split of a word (Viterbi), with a trie of the tokens
//	tokenizer/internal/wordpiece.go  the WordPiece of BERT: the longest token first
//	tokenizer/internal/sbpe.go  the encoder of SuperBPE: the byte-level BPE inside words,
//	                 then joins that can cross the end of a word
//	tokenizer/internal/train.go  Train(): the words, the first tokens and the rules
//	tokenizer/internal/train_bpe.go  the trainer of the 2 BPE kinds and of WordPiece
//	tokenizer/internal/train_unigram.go  the trainer of Unigram: EM and pruning
//	tokenizer/internal/train_sbpe.go  the trainer of stage 2 of SuperBPE
//	tokens/internal/tokens.go  the "tokens" command: trains all kinds on one text and
//	                 compares them; --save writes their data sets for train
//	tokenizer/internal/table.go  its hash tables with integer keys: pairs and words
//	data/internal/tokens.go  train.bin and val.bin: Len(), At(), Batch() (get_batch
//	                 of train.py); mmap_linux.go maps the file (mmap), and
//	                 mmap_other.go reads it on other systems
//	train/, sample/, bench/, tokens/  in each facade: NewOptions() and the With methods
//	                 give typed options, Run() takes them, RunArgs() takes the arguments
//	                 of the command line
//	sample/internal/sample.go  the "sample" command, with the options of sample.py
//	train/internal/settings.go  the settings of train.py: the defaults, config files
//	                 and --key=value arguments (as configurator.py), and two Go
//	                 settings: data_root (default ../nanogpt/data) and seed (default
//	                 1337). It was the package settings until 2026-12-12.
//	train/internal/options.go  NewOptions() and the With methods of the training
//	train/internal/train.go  the "train" command: the training loop of train.py
//	bench/internal/bench.go  the "bench" command: ms for the forward pass, the
//	                 backward pass and the update; tokens/s and GFLOP/s (6N + 12LCT
//	                 per token, as estimate_mfu); --sweep of thread counts,
//	                 --kernel_sweep of kernel sets, --cpuprofile for go tool pprof
//	check/internal/check.go  the "check" command: compares the Go model with nanoGPT
//	                 in PyTorch
//	*_test.go        tests: go test ./... The tests of the public API are in package
//	                 foo_test (data/tokens_test.go); the other tests are in internal,
//	                 in files *_internal_test.go.
//	tools/export.py  Python helper (torch, numpy, nanoGPT model.py, tiktoken):
//	                 "check" writes a reference file; "weights" changes a nanoGPT
//	                 ckpt.pt into a model file; "vocab" writes a vocabulary file;
//	                 "encode" gives the GPT-2 ids of a text (tiktoken, to compare
//	                 with tokenizer/internal/bpe.go); "greedy" writes the
//	                 PyTorch greedy text, to compare with the Go text
//	tools/bench_torch.py  the "bench" command in PyTorch (nanoGPT model.py): the same
//	                 sizes, random tokens and columns; --device cpu or cuda, --dtype,
//	                 --compile
//	checks/          the reference files of the check command (JSON)
//	out-*/ckpt.bin   model files (made by tools/export.py weights; not copied)
//	vocab/*.bin      vocabulary files (made by tools/export.py vocab; not copied)
//
// # Memory layout
//
// All parameters are in one []float32 (GPT.Params()). The gradients (GPT.Grads()) and
// the AdamW state have the same layout. The order of the tensors is in TensorSpecs;
// TensorName gives the name of tensor i and TensorSizes the number of floats.
// Each layer tensor holds all layers: for example attn.c_attn.weight is (n_layer, 3C, C).
// A matrix has the shape (out, in), as nn.Linear in PyTorch. Thus the export from a
// nanoGPT state_dict needs no transpose. If bias is false, the bias tensors are empty.
//
// The forward pass keeps the activations that the backward pass needs (Acts). The
// backward pass uses one set of gradient buffers (GradActs) for all layers.
//
// # Differences from nanoGPT
//
//   - No dropout. A dropout value more than 0 is not used.
//   - float32 only. No bfloat16, no float16, no GradScaler.
//   - The attention keeps the full (B, n_head, T, T) weight matrix. nanoGPT uses
//     Flash Attention.
//   - GELU is the exact form (erf), as nn.GELU() in nanoGPT. llm.c uses the tanh form.
//   - generate() has a KV cache; nanoGPT has none. The logits are the same as without
//     the cache, within the rounding of float32.
//   - The random batches come from math/rand/v2 (PCG), not from torch.randint. The same
//     seed gives the same run in Go, but not the same batches as PyTorch.
//   - A config file can have only simple values (True, False, numbers, strings, products
//     of integers) and imports. Other Python code gives an error.
//   - The log line has tokens per second in place of mfu (mfu in train.py is a percentage
//     of an A100 GPU).
//   - eval_only stops after the first evaluation also with init_from=resume.
//   - device, dtype, compile, backend, dropout and wandb_* are read but not used; train
//     prints a note for each value that nanogpt_go cannot use.
//   - The vocab_size of a character data set comes from vocab/<dataset>.bin (made from
//     meta.pkl by tools/export.py vocab), because Go cannot read a pickle file.
//
// # TODO
//
// Phase 1: the model maths.
//   - [x] gpt/kernels.go: forward and backward of all layers.
//   - [x] gpt/model.go: forward, backward, gradient clip, AdamW, start values.
//   - [x] go vet passes for GOARCH=amd64 and GOARCH=arm64.
//   - [x] tools/export.py check: make a small random nanoGPT model; save the parameters,
//     a batch, the logits, the loss, the gradients and the losses of 5 AdamW steps.
//   - [x] check/check.go and main.go: the "check" command compares the Go results with
//     the PyTorch results.
//   - [x] Run the check with bias=True and with bias=False, on the PC (amd64) and on the
//     Jetson (arm64). Pass: the differences are float32 rounding only.
//     Result 2026-12-11: all comparisons pass on amd64 (1, 3 and 8 threads) and on
//     arm64 (6 threads). Largest difference: logits 1.9e-7, gradients 9e-8,
//     AdamW losses after 5 steps 3.6e-6.
//     Commands:
//     python tools/export.py check --bias 1 --out checks/check_bias.json
//     python tools/export.py check --bias 0 --out checks/check_nobias.json
//     go build -o nanogpt_go .
//     ./nanogpt_go check checks/check_bias.json checks/check_nobias.json
//   - [x] Lint: go tool golangci-lint run ./... reports 0 issues with 108 linters
//     (2026-12-11).
//
// Phase 2: model files and sampling.
//   - [x] gpt/checkpoint.go: save and load a model file (header, parameters, optional
//     AdamW state). gpt/checkpoint_test.go: the Save and Load test.
//   - [x] tools/export.py weights: write a model file from a nanoGPT ckpt.pt (OpenAI
//     GPT-2 is in phase 5).
//   - [x] tools/export.py vocab: write the vocabulary (characters from meta.pkl, or
//     GPT-2 token bytes from tiktoken).
//   - [x] tokenizer: decode token ids to text; encode text for character data.
//   - [x] gpt/generate.go and sample/sample.go: the "sample" command (start, start_ids,
//     num_samples, max_new_tokens, temperature, top_k, seed).
//   - [x] Test: load out-shakespeare-char/ckpt.pt and write text.
//     Result 2026-12-11 on the Jetson (iter 1750, best val loss 1.4636): with top_k=1,
//     the Go text of 500 tokens is the same as the PyTorch text, byte for byte.
//     Commands:
//     python tools/export.py weights --ckpt ../nanogpt/out-shakespeare-char/ckpt.pt \
//     --out out-shakespeare-char/ckpt.bin
//     python tools/export.py vocab --dataset shakespeare_char
//     python tools/export.py vocab --gpt2
//     python tools/export.py greedy --ckpt ../nanogpt/out-shakespeare-char/ckpt.pt \
//     > greedy_py.txt
//     ./nanogpt_go sample --out_dir=out-shakespeare-char --num_samples=1 --top_k=1 \
//     --temperature=1 > greedy_go.txt
//     cmp greedy_py.txt greedy_go.txt
//     ./nanogpt_go sample --out_dir=out-shakespeare-char
//   - [x] Lint: 0 issues; go vet for amd64 and arm64.
//
// Phase 3: training.
//   - [x] data/tokens.go: open train.bin and val.bin with mmap; get_batch with random
//     start positions.
//   - [x] settings/settings.go: the defaults of train.py; read config/*.py files and
//     --key=value arguments.
//   - [x] train/train.go: learning rate schedule (warmup, cosine), gradient accumulation,
//     estimate_loss, checkpoints, init_from (scratch, resume, model file), log lines as
//     in train.py.
//   - [x] Unit tests: settings, learning rate schedule, batches. Smoke test on the PC
//     (2026-12-12): 60 iterations, a resume at iteration 40, and sample from the result.
//   - [x] Lint: 0 issues; go vet for amd64 and arm64.
//   - [x] Test: the CPU example of the nanoGPT README (4 layers, 4 heads, 128 width,
//     block 64, batch 12, 2,000 iterations). Target: val loss approximately 1.88.
//     Result 2026-12-12 on the Jetson (6 threads): step 2000: train loss 1.7658, val
//     loss 1.9065, in approximately 9 minutes. The difference from 1.88 is in the noise
//     of eval_iters=20 and of the random batches.
//     Command (in the nanogpt_go folder; out_dir must not be out-shakespeare-char):
//     ./nanogpt_go train ../nanogpt/config/train_shakespeare_char.py --device=cpu \
//     --compile=False --eval_iters=20 --log_interval=1 --block_size=64 \
//     --batch_size=12 --n_layer=4 --n_head=4 --n_embd=128 --max_iters=2000 \
//     --lr_decay_iters=2000 --dropout=0.0 --out_dir=out-cpu-test
//
// Phase 4: speed.
//
//   - [x] bench/bench.go: the "bench" command (ms per iteration, tokens per second).
//
//   - [x] SIMD matmul in Go assembly (.s files; not archsimd, which is slow, and no
//     dependencies such as Apache Arrow): neon for arm64; avx2 (if the CPU has AVX2
//     and FMA) and sse for amd64; go for all other cases. --kernels=NAME selects a set.
//     The check command passes with each set (PC: avx2, sse, go; Jetson: neon, go),
//     and gpt/simd_internal_test.go compares each set with go.
//     Result 2026-12-12, 10.65M model (6 layers, 384 width, block 256, batch 8):
//     PC (i7-12800H, 8 threads): avx2 67 GFLOP/s, go 25 GFLOP/s.
//     Jetson (6 threads): neon 40 GFLOP/s, go 18 GFLOP/s.
//
//   - [x] Blocked kernels for the backward pass (gpt/gemm.go): one tile kernel for
//     dinp += dout . weight and dweight += dout^T . inp. avx2 and neon: 4 x 16 tile;
//     sse and go: 4 x 8. B is packed in blocks of 256 x 256, A in 4-row panels.
//     gpt/simd_internal_test.go compares gemm with a plain product for each set.
//
//   - [x] The attention rows use the kernels: dot4 (scores, datt), axpy4 (output, dq),
//     ger4 (dv, dk). Only the last 0 to 3 tokens of a row use scalar Go.
//     Result 2026-12-12 on the Jetson (neon, 6 threads), 10.65M model: 2,564 ms per
//     iteration (57 GFLOP/s; 3,648 ms before the blocked kernels, 7,969 ms with go).
//     README CPU model: 112 ms per iteration (264 ms with go before phase 4).
//     The matmul kernels run at approximately 65% of the NEON peak of one core.
//
//   - [x] Faster exp and erf (gpt/internal/mathf.go): Expf (Cephes method, less than 2
//     ulp) and Erff (Abramowitz and Stegun 7.1.26, less than 6e-7). The check passes.
//     Result 2026-12-12 on the Jetson (neon, 6 threads), 10.65M model: 2,480 ms per
//     iteration (58.6 GFLOP/s).
//
//   - [x] Tune the threads: on the Jetson, 6 threads (one for each core, the default)
//     is the fastest.
//
//   - [x] Package layout (2026-12-12): each package is a facade with its code in
//     internal; the package settings is now part of train/internal. Lint: 0 issues for
//     amd64, arm64, purego and darwin.
//
//   - [x] Compare with PyTorch on the CPU and on the GPU (tools/bench_torch.py, torch
//     2.15.0, the same Jetson, 6 threads). Result 2026-12-12, ms per iteration
//     (GFLOP/s):
//
//     ms (GFLOP/s)                README (0.80M)         10.65M
//     nanogpt_go, neon            104.8 (37.9)           2,508.6 (57.9)
//     PyTorch CPU, float32         75.8 (52.4)           1,654.4 (87.8)
//     PyTorch GPU, float32 (TF32)  23.2 (171)               66.8 (2,174)
//     PyTorch GPU, bfloat16        26.5 (150)               51.6 (2,818)
//     PyTorch GPU, bf16 + compile  15.7 (253)               37.3 (3,894)
//
//     On the CPU, Go needs 1.4 times (README model) and 1.5 times (10.65M) the time
//     of PyTorch. Most of the difference is in the backward pass: 1,759 ms against
//     1,064 ms (10.65M); the forward pass is 722 ms against 548 ms. The AdamW
//     update of Go is faster (28 ms against 37 ms; 2.2 ms against 6.9 ms), because
//     PyTorch on the CPU does not use the fused AdamW. The GPU is 67 times faster
//     than Go on the 10.65M model (bf16 and torch.compile).
//
//   - [x] Less waiting of the threads (profile: busy 475% of 600%): gemm packs all
//     blocks of B first, then does all blocks (2 waits for each product, not 2 for
//     each block); PackA and PackB copy in memory order; ParallelFor gives out 4 parts
//     for each thread from an atomic counter; the forward matmul gives out whole 4-row
//     tiles; ClipGradNorm runs on all threads (fixed blocks: the same result for each
//     thread count). Result 2026-12-12 on the Jetson, 10.65M model: 2,175 ms per
//     iteration (2,456 ms before; PyTorch CPU 1,654 ms), busy 530% of 600%.
//     README model: 98 ms.
//
//   - [x] An 8 x 12 NEON tile kernel (24 sums in registers; 2 loads and 24 FMAs for
//     each k; the 4 x 16 kernel had 8 loads and 5 address adds for 16 FMAs). FMLA by
//     element is a WORD in the assembly (macro F_FMA_LANE). The tile height is a value
//     of each kernel set (neon 8, the others 4); GemmNC is 240 (a multiple of 8, 12 and
//     16). The forward matmul uses the packed gemm too (PackColumns packs the weight).
//     Result 2026-12-12 on the Jetson, 10.65M model: 1,745 ms per iteration (forward
//     578, backward 1,128; 2,175 ms before; PyTorch CPU 1,654 ms: Go needs 1.05 times
//     the time of PyTorch). README model: 96 ms (PyTorch 76 ms). PC (avx2): 181
//     GFLOP/s.
//
//   - [x] GELU with NEON (gpt/internal/gelu_arm64.s): 4 floats at a time with the
//     formulas of Expf and NormCDF; the backward pass uses one exp for erfc and phi(x)
//     (both have the argument -x*x/2). Each kernel set has geluForward and
//     geluBackward; gpt/internal/gelu_internal_test.go compares each set with the
//     float64 GELU. Result 2026-12-12 on the Jetson, 10.65M model: 1,552 ms per
//     iteration (forward 510, backward 1,015; 1,745 ms before). Go is now faster than
//     PyTorch on the CPU (1,654 ms): 0.94 times the time. README model: 84 ms
//     (PyTorch 76 ms).
//
//   - [x] No heap objects in the inner loops (found with an allocation profile of the
//     GPT-2 eval: 6.8 GB of garbage for one forward pass, and a Go heap of 3.3 GB for
//     1.5 GB of live data). TileArgs was a new heap object for each tile, and the
//     small arrays of the attention for each row, because their addresses go to kernel
//     function values. Now GemmTiles has one TileArgs for each call, and the attention
//     rows are methods of AttnWork (one for each part of ParallelFor). Result
//     2026-12-12 on the Jetson: 10.65M model 1,430 ms (0.86 times PyTorch); README
//     model 78.5 ms (PyTorch 76 ms); GPT-2 eval 1.7 GiB in place of 3.3 GiB.
//
//   - [x] From the review of the remaining time (2026-12-12): the tiles at the edges of
//     C (fewer rows or columns than a full tile, for example C = 128 with 12-column
//     tiles) use the kernel of the set on a full tile buffer (EdgeTile), not scalar Go;
//     the gradient buffers are cleared with all goroutines (Pool.Zeroed); a matmul with
//     few rows (sampling, the last-position logits) does 4 weight rows with dot4 for
//     all input rows. Result on the Jetson: README model 64.5 ms (78.5 ms before;
//     PyTorch 76 ms: Go needs 0.85 times the time); 10.65M model 1,437 ms (no
//     change); GPT-2 greedy sampling of 40 tokens 6.0 s with the load (26 s before),
//     the same text as PyTorch.
//
//   - [x] Lane macros for the NEON assembly (lanes_arm64.h, after ISPC): F_MUL(d, a,
//     b), F_FMA(d, a, b), F_MADD(d, a, b, c), F_SELECT(m, a, b) and others, with the
//     destination first; named uniform constants and varying values in the GELU; one
//     GELU_CDF macro for the forward and backward kernels. The Go 1.27 assembler has
//     all the vector instructions of the GELU, so only FMLA by element (F_FMA_LANE) is
//     a WORD; the Python generators of the kernels were removed. The tile kernel,
//     dot4, axpy4 and ger4 give the same machine words as before (compared with go
//     tool objdump); the GELU has VLD1R.P for the constants and SSHR #31 in place of
//     FCMLT #0 for the sign mask.
//
//   - [x] One GELU source for NEON, AVX2 and SSE2 (gelu.h; the lane macros of each
//     target in lanes_*.h). As in ISPC, the avx2 set steps down: 8 lanes, then one SSE
//     step of 4, then the last 0 to 3 floats in Go. The sse set has the GELU too (4
//     lanes, then Go). The NEON machine code is the same as before. On the PC (one
//     element): Go 8.7 ns forward, 14.1 ns backward; sse 2.1 and 2.4; avx2 0.8
//     backward. Result 2026-12-13 on the PC (avx2, 8 threads, median of 3): 10.65M
//     model (batch 8) 626 -> 543 ms per iteration; README model 42.4 -> 30.3 ms.
//
//   - [x] Gemm copies the rows of A once for each block of k values, in parts of GemmMC
//     (96) rows, and uses them for all blocks of columns (before: once for each block
//     of columns). The result is the same, bit for bit (each value of C gets the k
//     blocks in the same order; compared with the old order for all kernel sets).
//     GemmMC 48 and 192 gave the same time on the Jetson. Result 2026-12-13 (median of
//     3), 10.65M model: Jetson 1,445 -> 1,385 ms per iteration (backward 942 -> 901);
//     PC 543 -> 527 ms, and 3,374 -> 3,143 ms with one thread. README model: no change
//     (k = 128 is one block).
//
//   - [x] A Team of goroutines for each Pool (gpt/internal/team.go): the goroutines
//     stay alive between the parallel regions, in place of new goroutines for each
//     region. The README model has 218 regions in one iteration, many of them shorter
//     than 100 µs; the start and the end of a region took about 50 µs, and the cores
//     were busy 70% (Jetson, 6 threads) and 64% (PC, 4 threads) of the time in the
//     regions. A waiting goroutine checks for work for 100 µs, then sleeps on a
//     channel. The parts of each region are the same, so the result does not change.
//     Result 2026-12-13, README model: Jetson 66 -> 53.4 ms per iteration (6
//     threads), 250 -> 145 ms (2 threads); PC 30 -> 22-25 ms (8 threads). The PC has
//     4 cores with 2 threads each (WSL). 10.65M model: no change (its regions are
//     long).
//
//   - [x] Fewer copies in gemm (a benchmark of each product of the README model: the
//     copies took 20% of the gemm time on the PC, most of it for A, not for the
//     weights). The avx2, sse and go tile kernels read A with any strides, so A is not
//     copied for them (Kernels.ReadsA); only a tile at the end of C with fewer rows is
//     copied. The neon kernel reads A with any k stride (register post-increment in
//     place of 32), so the weight gradient (A = dout^T, the 8 rows of each k next to
//     each other) is not copied; the forward pass and the input gradient still copy A.
//     Since 2026-12-25 A with aRow 1 is copied again for all sets (DirectA in gemm.go:
//     its 4 KiB k strides share one L1 set; PC weight gradient -10 to -17 %).
//     Short rows (4 to 16 floats) are copied as arrays, not with memmove (CopyRow).
//     The losses of 15 training steps are the same as before (avx2, go, neon). Result
//     2026-12-13, README model: PC one thread 76 -> 67.7 ms; Jetson one thread 235 ->
//     228.7 ms, 6 threads 53.6 -> 52.4 ms. 10.65M model: no change.
//
//   - [x] AdamW step in the kernel sets (Kernels.AdamW, adamw.h): float32 math as in
//     torch.optim.AdamW, in place of a scalar loop with a float64 square root and
//     division. The neon set does 4 values at a time, avx2 8, sse 4. The check against
//     PyTorch (checks/) gives the same AdamW differences as before. Result
//     2026-12-13, README model, update phase: Jetson one thread 10.5 -> 1.6 ms (iteration
//     228 -> 219.7 ms), 6 threads 1.9 -> 0.62 ms (52.3 -> 50.7 ms); PC one thread 4.1 ->
//     0.95 ms (iteration 68.8 -> 65.8 ms). 10.65M model: update 27 -> 8.7 ms, the
//     iteration does not change.
//
//   - [x] Shorter GELU chain (gelu.h, all SIMD sets): a benchmark of the NEON GELU gave
//     34 cycles for 4 values, more than its 50 instructions need; the cause was the
//     chain of dependent instructions (about 100 cycles), not the division (FRECPE
//     with 2 Newton steps in place of FDIV was 5% slower). The new GELU_CDF uses the
//     Estrin scheme for both polynomials, folds 1/sqrt(2) and 1/2 into the constants,
//     rounds once to the nearest integer in exp (F_ROUND) with one ln(2) step, and
//     multiplies 2^n into the erfc part before exp(r) is ready. The largest error does
//     not change (2.1e-7). Result 2026-12-13, ns for each value: neon forward 4.89 ->
//     3.59, backward 5.24 -> 3.98; avx2 0.64 -> 0.58 and 0.76 -> 0.62; sse 2.5 -> 1.8
//     and 2.8 -> 2.0. README model, one thread: Jetson 219.5 -> 215.9 ms per
//     iteration; PC about 1% (in the noise); 6 threads on the Jetson: in the noise.
//
//   - [x] More CPU speed (2026-12-13/14, Jetson, README model; times are the median
//     of the bench; one thread pinned to core 3 with taskset). Kept: gemm keeps its
//     buffers in Scratch (sync.Pool), not new buffers for each product (about 24 MB
//     of garbage less in each iteration; 6 threads 50 -> 47.6 ms). A waiting
//     goroutine of the Team checks for work for 1 ms, not 100 µs (6 threads 3%
//     faster, 2 threads 9%; no change on the PC). Column groups (GroupFactor): a
//     product with fewer tiles than parts gives each goroutine a part of the columns
//     of a tile (the weight gradients). GemmInit: the goroutine of each tile writes
//     the start value of C (zero, or res + bias) before its first block; the residual
//     adds, the clears of the gradient buffers and the separate bias passes are gone,
//     and the GELU backward and the attention backward write dinp, not add (6 threads
//     47.7 -> 44.2 ms). LayernormBackward is one parallel region (partial sums of dw
//     and db for each part, then one serial sum). avx2, sse and go read B in place
//     when its rows are next to each other (Kernels.ReadsB); neon packs B (in place
//     was 4% slower). NEON kernels copy A (PackRows: 8 rows, TRN1 and TRN2) and B
//     (packPanel: rows of 12 floats; packColumns: 12 rows, transposed). An 8 x 8 NEON
//     kernel (narrow) does the panel at the edge of C, 128 = 10 x 12 + 8 columns (one
//     thread 210 -> 205 ms). The NEON 8 x 12 kernel does all full tiles of a row of
//     tiles in one call (TileArgs panels; one thread 194 -> 191.5 ms). NEON ExpSum
//     does the exp and the sum of the softmax rows, with the score scale (one thread
//     203.4 -> 199.6 ms). NEON layernorm forward and backward (NormArgs; one thread
//     199.4 -> 193.9 ms, 6 threads 41.2 -> 40.1 ms). MeanVar and RowMax use 4 partial
//     sums (one thread 0.3% faster).
//
//     Tried and not kept (no gain or slower): one parallel region for the packing
//     and the tiles (3 versions); both backward products in the same regions; guided
//     scheduling and one-tile chunks; direct B for neon; AttnBlock 32 and 16; a tile
//     mode that does not read C on the first block; NEON for the softmax gradient; 4
//     partial sums in ClipGradNorm; threads pinned to cores (sched_setaffinity: 2
//     threads 110 -> 101.5 ms, but 4 and 6 threads 3% slower). The GELU is near the
//     limit of the A78 (a benchmark without FDIV gave the same time), and the copies
//     of B are one pass over memory.
//
//     Result on the Jetson (6 threads if not noted): README model 50.0 -> 39.9 ms per
//     iteration, one thread 215.8 -> 192.7 ms; 10.65M model (6 layers, 6 heads, 384,
//     block 256, batch 12) 1,874 -> 1,710 ms. The tile kernels are now 76% of the time
//     of one thread. With 1 or 2 threads, the schedutil governor and the moves of the
//     threads between the two clusters cost time: one thread that is not pinned takes
//     238 ms. The losses of 15 training steps are the same as before (avx2 and neon),
//     and the check against PyTorch passes for all sets.
//
// Phase 5: GPT-2 124M.
//
//   - [x] Eval mode (GPT.Eval(), as model.eval()): the forward pass keeps one block of
//     activations, and the loss is calculated in parts of max(B, T) rows without
//     probabilities. For GPT-2 at B=8, T=1024: about 1.5 GiB (train mode needs 14.3
//     GiB). train uses it with eval_only=True, and sample always.
//     gpt/internal/eval_internal_test.go compares eval mode with train mode.
//
//   - [x] Load the OpenAI GPT-2 weights: tools/export.py weights --gpt2 gpt2 (from
//     GPT.from_pretrained of model.py). 124,439,808 parameters.
//     Test 2026-12-12 on the Jetson: with top_k=1, the Go text of 40 tokens after
//     "Hello, I am a language model, and" is the same as the PyTorch text, byte for
//     byte (tools/export.py greedy --gpt2 gpt2).
//
//   - [x] Evaluate on OpenWebText val. Target: val loss approximately 3.12, as in the
//     nanoGPT README. Settings of nanoGPT config/eval_gpt2.py: batch_size 8,
//     block_size 1024, eval_iters 500, both splits. The data is from
//     prepare_by_file.py (val.bin 4,419,819 tokens), thus the reference is PyTorch on
//     the same files (train.py config/eval_gpt2.py --dtype=float32 on the GPU). Go
//     and PyTorch use different random batches. Result 2026-12-14 on the Jetson:
//
//     Jetson, 1,000 batches       train loss   val loss   time
//     nanogpt_go, CPU (neon)      3.1001       3.1209     4 h 58 min
//     PyTorch, GPU (float32)      3.1066       3.1245     13 min 42 s
//     nanoGPT README              3.11         3.12
//
//     The time on the CPU for each batch of 8 x 1024 tokens (eval_iters 4 minus
//     eval_iters 2, thus without the load): Go 17.9 s (457 tokens/s), PyTorch CPU
//     float32 19.6 s (417 tokens/s). Go needs 0.91 times the time of PyTorch. The
//     load takes 1.4 s in Go and about 28 s in PyTorch (conversion of the Hugging
//     Face weights). The GPU is 22 times faster than Go (0.82 s for each batch).
//
//   - [x] Sample text with the GPT-2 vocabulary (vocab/gpt2.bin from tools/export.py
//     vocab --gpt2). The settings of nanoGPT sample.py: temperature 0.8, top_k 200.
//     The prompt went in as token ids (tools/export.py encode), because Go had no
//     GPT-2 encoder then. Test 2026-12-14 on the Jetson: sample
//     --init_from=out-gpt2/ckpt.bin --num_samples=3 --max_new_tokens=200, once with
//     --start_ids=198 ("\n") and once with the ids of "Hello, I am a language model,".
//     The text is fluent English, for example "Hello, I am a language model, I
//     produce other languages, and then I apply my designs to the world." Each run
//     takes about 135 s with the load, about 0.2 s for each token (no KV cache).
//
// Phase 6: documents.
//   - [x] README.md in STE-100.
//   - [ ] A section about nanogpt_go in nanogpt/nanogpt.md.
//   - [x] Copy the folder to the Jetson.
//
// Later, not in a phase:
//
//   - [x] GPT-2 BPE encoder in Go (package tokenizer), so that sample --start works
//     with the GPT-2 vocabulary. The vocabulary file did not change: the merge rank of
//     a GPT-2 token is its id. Test 2026-12-15 on the Jetson against tiktoken 0.14.0,
//     no differences: each Unicode character between letters, digits and spaces
//     (1,112,064 texts), 350,000 random texts, long runs of one character, the
//     Shakespeare text (338,025 tokens) and val.bin of OpenWebText (4,419,819 tokens).
//
//   - [x] SIMD and integer hash tables for the GPT-2 encoder. Jetson, one thread, the
//     same comparison again with no differences:
//
//     Text                first version   tables and neon
//     Shakespeare         14.2 MB/s       40.3 MB/s
//     OpenWebText val     19.3 MB/s       50.0 MB/s
//
//     The tables give the most of the gain. With the tables, the neon kernels against
//     the go kernels: README.md 60.7 against 47.0 MB/s, and one piece of 5,000 equal
//     characters 0.60 against 0.25 MB/s.
//
//   - [x] More tokenizers, with trainers, to compare them on the same text (the "tokens"
//     command): bytes, byte-level BPE, SentencePiece BPE, SentencePiece Unigram and
//     WordPiece. Test 2026-12-15 on the Jetson against tiktoken 0.14.0, sentencepiece and
//     tokenizers 0.23.3, with our vocabularies (4,000 tokens from Shakespeare, 16,000 from
//     4 MB of OpenWebText) and about 70,000 lines. The same tokens, but for 12 lines:
//     Unigram has 8 with 2 splits of equal probability, and WordPiece 4 with "##" in the
//     text, which the BERT notation cannot show. The trainers learn 97 to 99% of the
//     tokens that the libraries learn (both BPE kinds), and 79 to 86% with Unigram, where
//     our tokens need fewer bits for the training text (2.45 against 2.62 per byte for
//     Shakespeare, 2.33 against 2.36 for OpenWebText).
//
//   - [x] SuperBPE (arXiv 2503.13423), encoder and trainer. Test 2026-12-17 on the Jetson
//     against simple Python loops, with tiktoken for stage 1: the same tokens and the same
//     ids for 5 vocabularies of 600 to 1,000 tokens, with a text of 60,000 bytes. The
//     bytes per token for Shakespeare with 4,000 tokens: 3.545, against 2.891 for
//     byte-level BPE and 3.141 for SentencePiece BPE. The trainer can join over a new line;
//     the vocabulary of the authors has no such tokens. Without these joins: 3.430.
//     Very long runs of new lines are slow: 100,000 take 0.7 s on a PC, 10,000 6 ms.
//
//   - [x] The split patterns of GPT-4 (cl100k_base, Llama 3), Qwen 2 and 3, and Qwen 3.5.
//     Test 2026-12-17 on the Jetson with the vocabularies of GPT-4 (against tiktoken
//     0.14.0), Qwen 2.5, Qwen 3 and Qwen 3.5 (against tokenizers 0.23.3): the same ids for
//     60,000 random texts, 4 MB of OpenWebText, Shakespeare and source code. There is no
//     test with the vocabulary of Llama 3, which needs a license. One core of the Jetson,
//     2 MB of OpenWebText: GPT-4 41.9 MB/s (tiktoken 7.2), Qwen 3 40.4 MB/s (tokenizers
//     0.9), GPT-2 46.2 MB/s. o200k_base (GPT-4o) has a different pattern: not done.
//
//   - [x] Train a small model with each tokenizer, and compare the bits per byte
//     (tools/compare_tokenizers.py, 2026-12-18, Jetson, vocabularies of 1,000 tokens, 4
//     layers, width 128, block 64). Shakespeare, 2,000 iterations: the 6 tokenizers with
//     parts of words 2.397 to 2.429 bits per byte, byte 2.718, char 2.749. The first 100 MB
//     of OpenWebText (tools/export.py text), 20,000 iterations, 1,000 batches for the last
//     evaluation: 2.014 to 2.028, byte 2.222, char 2.245 (3,113 characters). The order of
//     the 6 tokenizers is not the same for the two texts; the differences between them
//     (1.3% and 0.7%) are possibly only noise of the random batches.
//
//   - [x] Exact evaluation (2026-12-18): train --eval_exact=True reads all tokens of
//     val.bin one time, in order (windows of block_size, a shorter window at the end),
//     and gives the bits per byte with the bytes of each token, as nanochat; the token
//     <|endoftext|> has no bytes. Test: the result is the same as one forward pass for
//     each window. Jetson, OpenWebText superbpe model: 3,924,260 tokens in 92 s, 2.0243
//     bits per byte (1,000 random batches gave 2.028). All 16 models of the two
//     comparisons again with exact evaluation (about 25 minutes): Shakespeare 2.386
//     (gpt4bpe) to 2.427 (unigram), byte 2.717, char 2.748; OpenWebText 2.013 (bytebpe,
//     spbpe, gpt4bpe) to 2.024 (superbpe), byte 2.219, char 2.242. The order of the 6
//     tokenizers is still not the same; the noise of the training is left.
//
//   - [x] GGUF files (2026-12-19): package gguf reads and writes the GGUF files of
//     llama.cpp (gguf/doc.go has a diagram). The gguf command writes a model file with
//     the architecture "gpt2" of llama.cpp (f32, f16, q8_0, q4_0); the vocabulary is the
//     key nanogpt_go.vocab and, for bytebpe, gpt4bpe and GPT-2, the tokens and merge rules
//     of llama.cpp. sample reads a GGUF file of the architecture "gpt2" with the types F32,
//     F16, BF16, Q4_0, Q4_1, Q5_0, Q5_1, Q8_0 and Q2_K to Q6_K, as float32 values. The
//     decoders give the values of gguf-py; our q8_0 file is the same, byte for byte, as the
//     q8_0 of llama-quantize. llama-perplexity: f32 the same within 0.01%. The same token
//     ids as llama-tokenize.
//
//   - [x] Quantized matrices (2026-12-19): algo.QMatrix keeps the blocks of Q8_0, Q4_0 and
//     Q1_0 (128 sign bits and d = mean |x|) with a float32 scale; the activations stay
//     float32. Kernels.Dot4Q (AVX2 and NEON assembly, Go) for few rows; for many rows the
//     GEMM decodes the panels of B (PackQuant). gguf.Load keeps Q8_0, Q4_0 and Q1_0 as
//     they are, other quantized types become Q8_0; gguf.LoadFloat and sample --quant=f32
//     give float32; sample --quant=q8_0|q4_0|q1_0 quantizes a float model. The gguf
//     command writes q1_0 (the bytes of gguf-py). GPT-2 on the PC, 8 threads: weights
//     474 MB (f32), 153 (Q8_0), 104 (Q4_0), 59 MB (Q1_0); one token 39, 76, 85, 120
//     tokens/s; prompt of 1,024 tokens 962, 813, 877, 785 tokens/s. Perplexity with the
//     quantized path is the same as with the decoded float32 weights (Q8_0 36.6575). Open:
//     a SIMD decode for PackQuant, int8 activations with integer dot products, a KV cache.
//
//   - [x] The encode command (2026-12-18): a text file of any size, or the standard
//     input, into a token file. Parts of 4 MiB that end after an empty line; goroutine w
//     encodes the parts w, w+n, ...; the writer takes the results in order. The same
//     file for 1 and 6 goroutines; Jetson, 100 MB: 82 MB/s with 6 goroutines, 15.6 MB/s
//     with one. All of OpenWebText through a pipe from tools/export.py text (8,009,731
//     documents, 39.7 GB of text, about 25 minutes for each vocabulary): SuperBPE 1,000
//     tokens 15.6 billion tokens (2.551 bytes per token), SuperBPE 65,536 tokens 6.7
//     billion tokens (5.896; val 5.940; GPT-2 4.39).
//
//   - [x] The generator of simd/arch (2026-12-17): no text of Intel and Arm in the output;
//     the moves of masks use KMOV and K registers (18 macros had MOV); the compiler gets
//     only the CPU features of the Intel data (about 120 macros needed a feature that their
//     header does not name, for example AVX2 in avx.h; 9 are left, with a CAUTION line);
//     23 new macros (512-bit GFNI and CLMUL, masked loads of scalars). The code of the
//     kernels in simd/algo is the same. Open, only if a kernel needs it: macros with a
//     broadcast from memory (.BCST); a hardware test of the AVX-512 macros (Intel SDE); a
//     tool that copies only the used macros for a module outside this one (go build does
//     not see a change of a header in a different directory; the hash line in arch_*.h
//     solves this here).
package gpt
