# Quantized Weights

The last phase made the weights smaller: 8, 4 or 1 bits for each weight, in place of 32. It also made the files of llama.cpp a second model format.

## Before

The model kept all weights as float32. GPT-2 124M needed 474 MB for its weights. Each new token reads all of them, so the memory sets the speed of one token, not the maths.

## The steps

| Day | Step |
|---|---|
| Dec 19 | GGUF files: write a model for llama.cpp, and read a GGUF file (see [The GGUF File](../writing/gguf.md)). Our Q8 file is the same, byte for byte, as the file of llama-quantize. |
| Dec 19 | Quantized matrices: the weights stay in blocks of 8, 4 or 1 bits, with one scale for each block (see [Quantized Weights](../writing/quant.md)). |
| Dec 19 to 21 | Faster decoders with SWAR (see [SWAR](../writing/swar.md)), and GGUF files read and written on several cores. |
| Dec 22 | An 8-bit option for the products with few rows: the inputs in 8 bits, and integer dot products of the CPU. |
| Dec 22 | For 2 rows or more (4 for Q1): decode 4 weight rows one time, and use them for all input rows. |
| Dec 22 | No new buffers for each call, and activations only for the tokens of the run: the memory of the process falls to near the size of the weights. |

## The paths of a product

![The paths of a quantized product: one row uses a dot product on the blocks; 2 rows or more (4 for Q1) decode 4 rows once and use the float dot product; with the 8-bit option, both of these paths use 8-bit inputs and integer dot products; 4 rows for each thread or more use the matrix product, which decodes each panel of the weights into its kept buffer](../img/phases-quant.svg)

A product with quantized weights takes one of three paths. The number of input rows decides the path.

1. **One row** (a new token): a dot product that decodes the blocks while it multiplies.
2. **2 rows or more** (a short prompt; 4 rows or more for Q1): decode 4 weight rows into float32 one time, then use the float dot product for all input rows. Before this path, each input row decoded the same weights again.
3. **4 rows for each thread, or more** (a long prompt): the matrix product decodes each panel of the weights into its packed buffer. The buffer is kept from call to call.

With the 8-bit option, paths 1 and 2 change: the inputs become 8-bit values, and the CPU multiplies integers. Path 3 stays in float32.

## The result

GPT-2 124M on the Jetson, 6 threads.

| Weights | Memory of the weights | One token | One token, 8-bit option | Prompt of 16, before and after the change | Memory of the process, before and after the change |
|---|---|---|---|---|---|
| float32 | 474 MB | 55 tokens/s | 55 tokens/s | 334 tokens/s | 690 MB, 625 MB |
| Q8 | 153 MB | 66 tokens/s | 100 tokens/s | 140, 370 tokens/s | 678 MB, 217 MB |
| Q4 | 104 MB | 75 tokens/s | 146 tokens/s | 123, 382 tokens/s | 559 MB, 155 MB |
| Q1 | 59 MB | 124 tokens/s | 208 tokens/s | 202, 366 tokens/s | 441 MB, 88 MB |

The memory of the process is the largest resident memory of a sample of 64 tokens.

## What we learned

- **Fewer bytes give more speed for one token.** One token reads all weights. With Q1, it reads one eighth of the bytes of float32.
- **Decode once when many rows use it.** For a prompt, the decode cost more than the maths. One decode for each tile of 4 rows removed most of that cost.
- **Buffers made for each call fill the memory.** The Go heap grows to about twice its live data before it collects. Four causes made the memory of a Q8 model more than four times the size of its weights: a new decode buffer for each part of a product, new kernel arguments for each call, a copy of all scores for each token, and activations for the full context of 1,024 tokens.
- **Fewer bits can make the model worse.** Q4 and Q1 make GPT-2 124M much worse: the loss goes from 4.80 to 6.79 and 17.6. A model of this size needs more bits for each weight.

Back to [How the Code Grew](overview.md).
