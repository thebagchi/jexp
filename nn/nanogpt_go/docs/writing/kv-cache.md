# The KV Cache

The model writes text one token at a time (see [Writing Text](generate.md)).
For each new token, it needs only the logits of the last position.
The attention of that position reads the keys and the values of all earlier positions.
These keys and values do not change when the text grows.
Thus, the model can calculate them one time and keep them. This store is the KV cache.

## Symbols

| Symbol | Meaning |
|---|---|
| q, k, v | The query, the key and the value of one position in one layer. The linear layer before the attention makes them from the row of that position. |
| N | The number of blocks (layers): 12 for GPT-2 124M. |
| C | The width of the model: 768 for GPT-2 124M. All heads together have C numbers in each key and in each value. |
| t | The position of the new token: the number of tokens before it. |
| P | The number of tokens in the prompt. |
| block size | The most tokens the model can see: 1,024 for GPT-2. |

## Why the earlier keys and values do not change

The attention is causal: position i reads only the positions 0 to i.
Thus, the output of position i in each layer depends only on the tokens 0 to i.
The input of the next layer at position i also depends only on these tokens.
When the model has token i, it can calculate the keys and the values of position i in all layers.
A later token cannot change them.

This is true only while each token keeps its position. GPT-2 adds a position embedding to each token. See "The limit of the block size" below.

## One new token in one layer

![One new token in one layer: the linear layer makes q, k and v of one row; k and v go into the cache as row 5; q and the 6 keys give 6 scores; the softmax gives 6 weights; the weights and the 6 values give the output of position 5](../img/kv-cache-step.svg)

1. The linear layer makes q, k and v of the new row only.
2. Add k to the keys in the cache as row t. Add v to the values in the cache as row t.
3. Multiply q with the key of each position 0 to t, and divide by the square root of the head size. This gives t + 1 scores.
4. Apply the softmax to the scores. This gives t + 1 weights.
5. Add the values of the positions 0 to t, each multiplied by its weight. This is the output of the attention at position t.
6. The rest of the block (the projection, the MLP, the residual) uses this one row only.

Each head does steps 3 to 5 with its part of q, of the keys and of the values.
The causal mask is not necessary: the cache has no positions after t.

## The loop with a cache

1. Run the forward pass of the prompt one time: P rows. Each layer writes the keys and the values of the P positions into the cache.
2. Draw the next token from the logits of the last position.
3. Run the forward pass of the new token only: one row at position t. Each layer adds one row of keys and one row of values to the cache.
4. Repeat steps 2 and 3 until the text has the requested number of new tokens.

The cache removes only work that gives the same numbers again. The logits are the same as without a cache, apart from small rounding differences of float32: the sums can add the same numbers in a different order.

## The work

![The rows of the forward pass in each step: without a cache the rows are 4, 5, 6 up to 10, 49 in all; with a cache the rows are 4, then 1 in each step, 10 in all](../img/kv-cache-work.svg)

Without a cache, each step runs all tokens of the text again. The number of rows grows by one in each step.
For n new tokens, the forward passes do approximately P × n + n × n / 2 rows in all.
With a cache, each new token is one row. The forward passes do P + n rows in all.

The matrix products of one row in one layer do 12 × C × C multiplications (7.1 million for GPT-2 124M).
The attention of the new row reads t + 1 keys and t + 1 values: 2 × (t + 1) × C multiplications.
At position 1,024 that is 1.6 million, approximately one fifth of the matrix products.
Thus, with a cache, the work of a new token grows slowly with its position.

On a Jetson Orin Nano (GPT-2 124M, 6 threads), writing 128 tokens took 6 to 7 tokens per second without a cache, and 56 with a cache (float32 matrices).

## The memory

The cache keeps one key and one value of C numbers for each layer and each position.
With 4 bytes for each number, one token needs 2 × N × C × 4 bytes.

| Model | One token | 1,024 tokens |
|---|---|---|
| GPT-2 124M (N = 12, C = 768) | 72 KiB | 75.5 MB |

The cache grows with the prompt and with each new token. It needs room for all tokens of the sample.
With B samples at the same time, the cache is B times larger.

## The limit of the block size

GPT-2 has a position embedding for each position from 0 to block size − 1.
When the text is longer than the block size, the window moves by one token in each step (see [Writing Text](generate.md)).
Then each token in the window gets a new position, and the keys and the values of all positions change.
The cache is then not correct. Each step runs the full window again, as without a cache.

Models with rotary positions (RoPE), for example Llama, put the position into q and k by a rotation.
The score of two positions then depends only on their distance. Such a model can drop the oldest keys and values and keep the others.

## See also

The steps of the attention are in [Causal Self-Attention](../model/gpt-attention.md).
The loop and the window are in [Writing Text](generate.md).
The other memory of the model is in [The Memory of the Model](../model/memory.md).
