# Algorithms

Each page shows one idea as pictures, with the steps in text.
The pictures are SVG files in `img/`.
This file is the index. The other pages are in subfolders.
A web browser and GitHub show them. In a terminal, read the steps under each picture.

The pages describe the ideas: the steps, the shapes, and a worked example.

## Start here

Read these four pages in order. Each later page uses the words of the earlier pages.

1. [The Data Files](training/data.md): a text as a stream of token ids, and a batch of windows.
2. [GPT-2 Forward Pass](model/gpt-forward.md): the steps of the model.
3. [The Training Loop](training/training-loop.md): one iteration, from a batch to the new weights.
4. [Writing Text](writing/generate.md): how the model chooses the next token.

## Symbols

A page defines the symbols of its own idea. These six are the same on every page.

| Symbol | Meaning |
|---|---|
| B | The number of rows in the batch. |
| T | The number of tokens in each row. |
| C | The width of the model: the numbers of each token. |
| V | The number of tokens in the vocabulary. |
| N | The number of blocks (layers). |
| H | The number of attention heads. |

## The model

| File | Idea |
|---|---|
| [model/gpt-forward.md](model/gpt-forward.md) | The GPT-2 forward pass: the main steps, the tensor shapes, and what causal means. |
| [model/gpt-attention.md](model/gpt-attention.md) | Causal self-attention: one head with numbers, many heads, the memory of the weights, and the backward pass. |
| [model/gpt-backward.md](model/gpt-backward.md) | The backward pass: the gradients from the loss back to the embedding, and the rule of one linear layer. |
| [model/gemm.md](model/gemm.md) | A fast matrix product: a tile in the registers, blocks that stay in the cache, packing, the cache sets, prefetch, and what limits a kernel. |
| [model/team.md](model/team.md) | Many short parallel regions: more parts than workers, and a wake that is not lost. |
| [model/memory.md](model/memory.md) | What a GPT stores: parameters, gradients, moments, and why training uses much more memory than writing text. |

## Training

| File | Idea |
|---|---|
| [training/data.md](training/data.md) | A stream of token ids, a random window, and an evaluation that reads the validation stream once. |
| [training/training-loop.md](training/training-loop.md) | One iteration: several batches, one clip, one AdamW step, and an evaluation from time to time. |
| [training/adamw.md](training/adamw.md) | AdamW: the two moments, the bias correction, the weight decay, the gradient clip, and the learning rate. |

## Writing text

| File | Idea |
|---|---|
| [writing/generate.md](writing/generate.md) | From the logits to the next token: temperature, top-k, and the window of the block size. |
| [writing/kv-cache.md](writing/kv-cache.md) | The KV cache: keep the keys and the values of the earlier positions, so that each new token is one row. |
| [writing/quant.md](writing/quant.md) | Weights in fewer bits: a scale for each block, and a product that decodes while it multiplies. |
| [writing/swar.md](writing/swar.md) | Several bytes in one integer, with no carry from one byte into the next. |
| [writing/gguf.md](writing/gguf.md) | The GGUF file: header, keys, tensor list, alignment, and the tensor data. |

## Tokenizers

| File | Idea |
|---|---|
| [tokenizer/split.md](tokenizer/split.md) | The pieces of GPT-2, GPT-4, Qwen and SentencePiece, and how character classes mark their starts. |
| [tokenizer/bpe-train.md](tokenizer/bpe-train.md) | BPE training: count the pairs, join the most frequent pair, and update only the pairs beside the join. |
| [tokenizer/bpe-encode.md](tokenizer/bpe-encode.md) | BPE encode: from text to token ids, in the same order as the training made the tokens. |
| [tokenizer/encode.md](tokenizer/encode.md) | A long text cut into parts that workers can encode, and what a cut changes. |
| [tokenizer/wordpiece.md](tokenizer/wordpiece.md) | WordPiece: a token at the start of a word and a token inside a word, longest match first. |
| [tokenizer/unigram.md](tokenizer/unigram.md) | Unigram: the best split of a word, and a trainer that removes the pieces the text needs least. |
| [tokenizer/superbpe.md](tokenizer/superbpe.md) | SuperBPE: tokens inside words, then tokens that cross the ends of words. |

## Checks

| File | Idea |
|---|---|
| [check/benchcheck.md](check/benchcheck.md) | When a benchmark is slower: a real change, and a change large enough to matter. |

## How the code grew

| File | Idea |
|---|---|
| [phases/overview.md](phases/overview.md) | The phases of the work on a timeline, and three rules that stayed. |
| [phases/first-design.md](phases/first-design.md) | The first design: plain files from Python, one array for all parameters, a check against PyTorch. |
| [phases/speed.md](phases/speed.md) | One training step of the small model from 264 ms to 39.9 ms, and the layers of the fast path. |
| [phases/layout.md](phases/layout.md) | A small facade over each internal package, and a SIMD library with a generator. |
| [phases/gpt2.md](phases/gpt2.md) | GPT-2 124M on the CPU: an eval mode that fits in 8 GB, and the loss of the nanoGPT README. |
| [phases/tokenizers.md](phases/tokenizers.md) | From one decoder to many kinds of tokenizer, each checked against a reference. |
| [phases/checks.md](phases/checks.md) | The checks around each change, and when each check came. |
| [phases/quantized.md](phases/quantized.md) | Weights in 8, 4 or 1 bits: the three paths of a product, and the memory of the process. |
