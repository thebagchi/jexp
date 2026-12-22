# Quantized Weights

A quantized matrix stores each weight in fewer bits: 8, 4 or 1, in place of the 32 bits of a float32.
The weights of a row sit in blocks of 32 or 128, and each block has one scale d.
A weight is d times a small integer q.
These blocks are the ggml blocks, so a GGUF file can store them. On this page, Q8, Q4 and Q1 are those ggml types.

Each new token reads the weights. Fewer bytes take less time, and the model uses less memory.
The packed values are for the forward pass. Training needs the gradient of each full weight.

## Symbols

| Symbol | Meaning |
|---|---|
| x | The values of a block before the encode, or the input vector of a product. |
| q | The small integer of a weight: 8 bits (Q8), 4 bits (Q4) or 1 bit (Q1). |
| d | The scale of a block: one float32 for each block. |
| block | 32 weights (Q8, Q4) or 128 weights (Q1) of one row, with one scale. |

## The bytes of a block

![The bytes of one block: Q8 has 32 bytes with one value each, Q4 has 16 bytes with two values each, Q1 has 16 bytes with eight values each; each block has a scale d; a table of the bytes of each kind, and the heap of GPT-2 124M measured after the load](../img/quant-blocks.svg)

| Kind | Encode | Decode |
|---|---|---|
| Q8 | d = (the largest size in the block) / 127; q = round(x / d) | value = d × q |
| Q4 | d = −(the value with the largest size) / 8; q = x / d + 8.5, rounded down, at most 15 | value = d × (q − 8) |
| Q1 | d = the mean size of the values; the bit is 1 when x ≥ 0 | value = d when the bit is 1, and −d when it is 0 |

Q4 stores value j in the low 4 bits of byte j, and value j + 16 in the high 4 bits.
Q1 stores values 0 to 7 in byte 0, with value 0 in the lowest bit.
The values and the bytes of a block count from 0.
The scales of all blocks can live in a separate float32 array.
A GGUF file stores each scale as a float16 at the start of its block. A reader that multiplies in float32 widens that scale.

## Encode and decode, with numbers

![Eight values encoded as Q8, Q4 and Q1, and the values that come back: Q8 has errors up to 0.01, Q4 up to 0.10, Q1 up to 0.95](../img/quant-example.svg)

The picture uses a block of 8 values. A real block has 32 or 128. The arithmetic is float32.

1. Q8: the largest size is 1.6, so d = 1.6 / 127 = 0.0126. The value 0.9 becomes q = 71 and comes back as 0.89.
2. Q4: the value with the largest size is −1.6, so d = 0.2, and −1.6 becomes q = 0 (q − 8 = −8). The value 0.07 becomes q = 8 and comes back as 0. The largest error is 0.10.
3. Q1: only the sign remains. Each value comes back as ±0.646, the mean size of the 8 values.

Q4 uses the full range from −8 to 7. The value with the largest size gets −8, and its sign sets the sign of d.

## Several outputs share one read of x

![4 rows share one read of x: the vector x in blocks, 4 rows of quantized weights in the same blocks with a scale for each block, and 4 sums](../img/quant-dot4.svg)

Each new token runs the forward pass of the whole window. The program keeps no keys and values of earlier steps.
So the input of a weight matrix has one row for each token of the window.
The output layer needs only the last position, so its input is one row.

The picture multiplies one input row x by 4 weight rows, and gives 4 outputs. Any small group of outputs can share the same read of x.

1. For each block b, read the block of x once and use it for every output in the group.
2. For each output k, multiply the q values of block b by the block of x, and add the products.
3. Multiply that sum by the scale d of output k, block b, and add it to the sum of output k.

The activations x stay float32. The kernel decodes the weights in registers while it adds the products.
The result is the product with the decoded weights. Only the order of the additions differs.

## One row, a few rows, many rows

The number of input rows selects how the product decodes the weights.

| Input rows | The product |
|---|---|
| 1 (1 to 3 for Q1) | The steps above: the kernel decodes the 4 weight rows in registers while it multiplies. |
| A few: 2 or more (4 or more for Q1), and fewer than 4 for each thread | The kernel decodes the 4 weight rows of a group one time into float32. Then it uses these 4 rows for each input row. |
| Many: 4 for each thread, or more | The [blocked matrix product](../model/gemm.md): the packing decodes panels of the weights into float32, and the tile kernel does the rest. |

A decode costs time. With one input row, the decode in registers is the fastest. With more input rows, one decode serves all of them.

The option --int8 changes the paths for one row and for a few rows, for Q8, Q4 and Q1.
These paths then change each input row into 8-bit blocks and use integer dot products.
The option is off by default.

## Which matrices

| Matrix | Quantized |
|---|---|
| The token embedding (also the output layer) | yes |
| Query, key, value; the projection; the expand; the project-back of each block | yes |
| The position embedding, the biases, the layer normalizations | no: they stay float32 |

## See also

A [GGUF file](gguf.md) stores these blocks.
[Several Bytes in One Integer](swar.md) decodes Q4 and Q1 inside one integer.
Many rows use [The Matrix Product](../model/gemm.md).
[Writing Text](generate.md) runs the whole window again for each new token.
