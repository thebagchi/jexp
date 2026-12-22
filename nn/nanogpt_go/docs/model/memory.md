# The Memory of the Model

The model stores its numbers as float32 values, 4 bytes each.
One block holds every weight, in a fixed order.
The gradients, and the AdamW moments m and v, use blocks of that same order.
During training the activations take much more memory than the weights.
Evaluation and writing text keep the activations of one block only, so a smaller machine can do both.

## Symbols

| Symbol | Meaning |
|---|---|
| B | The rows of a batch. |
| T | The tokens of a row. |
| C | The numbers of each token (the model width): 768 for GPT-2 124M. |
| V | The tokens in the vocabulary: 50,257 for GPT-2. |
| N | The blocks (layers): 12 for GPT-2 124M. |
| H | The attention heads: 12 for GPT-2 124M. |
| P | The attention weights: B × H × T × T for each block (see [Causal Self-Attention](gpt-attention.md#memory-of-the-weights-p)). |
| MB, GB | 1,000,000 bytes, 1,000,000,000 bytes. |

## All parameters in one block

![The 16 parameter tensors of GPT-2 124M in one block of floats, to scale; the gradients, m and v in blocks of the same order; the 12 parts of one layer tensor; the model file](../img/memory-layout.svg)

1. The 16 parameter tensors lie in one block of floats, in a fixed order.
2. Each tensor is a slice of that block: a start and a length.
3. A layer tensor holds the tensor of all N blocks, one after another. Block k uses part k.
4. The token embedding is also the output layer: the model uses one tensor twice.
5. The gradients, m and v are blocks of the same length. Tensor i of the weights has its gradient at index i of the gradients, and its moments at index i of m and v.

AdamW and the gradient clip can then walk one long block, and the four blocks stay aligned.
AdamW still visits the 16 tensors one by one, because only the matrices have weight decay.

A saved model holds the weights. When training will resume, it also holds m and v.
It holds no gradients: every iteration starts with the gradients at 0.

## The tensors of GPT-2 124M

| Tensor | Shape | Floats | Start |
|---|---|---|---|
| Token Embedding | V × C | 38,597,376 | 0 |
| Position Embedding | 1,024 × C | 786,432 | 38,597,376 |
| Norm 1 Weight | N × C | 9,216 | 39,383,808 |
| Norm 1 Bias | N × C | 9,216 | 39,393,024 |
| Query, Key, Value Weight | N × 3C × C | 21,233,664 | 39,402,240 |
| Query, Key, Value Bias | N × 3C | 27,648 | 60,635,904 |
| Projection Weight | N × C × C | 7,077,888 | 60,663,552 |
| Projection Bias | N × C | 9,216 | 67,741,440 |
| Norm 2 Weight | N × C | 9,216 | 67,750,656 |
| Norm 2 Bias | N × C | 9,216 | 67,759,872 |
| Expand Weight | N × 4C × C | 28,311,552 | 67,769,088 |
| Expand Bias | N × 4C | 36,864 | 96,080,640 |
| Project Back Weight | N × C × 4C | 28,311,552 | 96,117,504 |
| Project Back Bias | N × C | 9,216 | 124,429,056 |
| Final Norm Weight | C | 768 | 124,438,272 |
| Final Norm Bias | C | 768 | 124,439,040 |
| All | | 124,439,808 | |

A weight matrix has one row for each output. The expand weight of one block has 4C rows of C numbers.
A model with no biases has bias tensors of length 0.
When a model keeps the large matrices as Q8, Q4 or Q1, those tensors have length 0 in this block. The packed matrices live beside it (see [Quantized Weights](../writing/quant.md)).

## What training has to store

![The memory of GPT-2 124M to scale: training with B = 8 needs 15,353 MB, the evaluation with B = 8 needs 1,559 MB, writing text needs 811 MB; the line at 8 GB](../img/memory-bars.svg)

Training GPT-2 124M with B = 8 and T = 1,024 needs about 15.4 GB.
This example uses B = 8. The usual recipe in [The Training Loop](../training/training-loop.md) uses B = 12, and its activations are 1.5 times as large.

| Part | Floats | MB |
|---|---|---|
| Weights | 124,439,808 | 498 |
| Gradients | 124,439,808 | 498 |
| m and v | 2 × 124,439,808 | 996 |
| Attention weights P of the 12 blocks | 12 × B · H · T · T | 4,832 |
| Other activations of the 12 blocks | 12 × (16 · B · T · C + 4 · B · T) | 4,833 |
| Logits and probabilities | 2 × B · T · V | 3,294 |
| Gradient buffers | 14 · B · T · C | 352 |
| Other (the embedding and the final norm) | 2 · B · T · C + 3 · B · T | 50 |
| All | | 15,353 |

The weights, the gradients, m and v are 13% of this.
The activations grow with B. The attention weights P also grow with T · T.
The logits are one row of V numbers for each token. The probabilities are a second copy of that size, for the backward pass.

A machine with 8 GB can evaluate this model (1,559 MB at B = 8) and can write text with it (811 MB). It cannot train it at this batch size.

## One buffer per block, or one buffer for all blocks

![The activations in train mode, one buffer for each of the 12 blocks, which the backward pass reads again; and in eval mode, one buffer that each block writes over](../img/memory-modes.svg)

Training keeps every block, because the backward pass reads each block again on the way back:

1. The forward pass of block k writes its activations into buffer k.
2. The backward pass goes from block 12 back to block 1 and reads those activations.
3. The loss needs the logits and the probabilities of all B · T rows.
4. All blocks share one set of gradient buffers. The backward pass handles one block at a time.

Evaluation, and writing text, reuse one activation buffer. The picture calls this eval mode.

1. Block k + 1 writes over the activations of block k.
2. The loss reads the logits of max(B, T) rows at a time, and it needs no probabilities.
3. There are no gradients, no m, no v and no gradient buffers. A backward pass needs the training buffers.

An evaluation between training steps still uses the training buffers. The next backward pass has to read them.
A run that only evaluates, or only writes text, uses the single shared buffer.

## See also

The [GPT-2 Forward Pass](gpt-forward.md) fills these tensors.
[The Training Loop](../training/training-loop.md) keeps the training buffers from one iteration to the next.
In a quantized model the large matrices leave this block ([Quantized Weights](../writing/quant.md)).
