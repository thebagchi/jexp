# The Matrix Product

Most of the time of the training goes to matrix products: Y = X × W.
Each linear layer does one product in the forward pass and two in the backward pass
(see [the rule of one linear layer](gpt-backward.md#the-rule-of-one-linear-layer)).
Attention does more products for each head (see [Causal Self-Attention](gpt-attention.md)).

A product with three loops is slow: it reads each number of X and of W from memory many times.
The method of GotoBLAS keeps the arithmetic in the registers and the nearby data in the cache:

1. A small tile of Y stays in the registers (the tile kernel).
2. The method cuts the matrices into blocks that stay in the caches.
3. The method copies each block into the order that the tile kernel reads (the packing).

## Symbols

| Symbol | Meaning |
|---|---|
| X, W, Y | The matrices of the product Y = X × W. X has rows × k numbers, W has k × columns numbers. In a linear layer, X is the input and W holds the weights. Other products use other matrices (see the last table). |
| k | The length of the sums: each number of Y is a sum of k products. |
| tile | A small block of Y that stays in the registers. The picture uses 4 × 4. A real tile is as wide as the registers allow. |
| panel | The columns of W for one tile, packed so that one step of k is one contiguous read. |
| tile row | The rows of X for one tile, packed the same way. |

## The tile kernel

![The tile kernel with numbers: a tile of 4 rows and 4 columns, k = 3; each step k adds the column k of X times the row k of W to all 16 sums; the picture also shows larger tiles that fit different register widths](../img/gemm-tile.svg)

1. The kernel keeps the sums of the tile in registers.
2. For each k, it reads one column of the tile from X and one row of the tile from W.
3. It multiplies each number of the column with each number of the row, and adds the product to its sum.
   In the picture, step k1 reads 1, 0, 2, 1 of X and 1, 0, 2, 1 of W, and does 16 multiply-adds.
4. After the last k, it writes the tile to Y once.

A larger tile does more multiply-adds for each number that it reads.
A 4 × 4 tile reads 8 numbers for 16 multiply-adds. An 8 × 12 tile reads 20 numbers for 96.
The limit is the number of registers: the sums, the numbers of X and the numbers of W must all fit.
The table in the picture is that limit for a few register widths. The idea is the same for each of them.
The kernel in pure Go uses no vector registers. It cannot keep the 32 sums of a 4 × 8 tile in registers, so it does the tile in pieces of 2 rows × 4 columns: 8 sums at a time.
The packing fills the missing rows and columns of a tile at the edge of Y with zeros.

## The blocks

![The blocks of the matrix product: W in blocks of 256 k values and 240 columns, X in parts of 96 rows, the panel and the tile row that meet in a tile of Y, and the loops](../img/gemm-blocks.svg)

The sizes in the picture are one choice. Any sizes work when they are multiples of the tile, so that every tile is full.

1. Pack the blocks of W into panels. A panel stays in a cache, and every tile row uses it again.
2. Give each worker its own tiles of Y, so that two workers never write the same number.
   When Y has few rows (the gradient of a weight matrix), split the columns as well, so that every worker has work until the end.
3. For a part of the rows, pack those rows of X once, then use them for every panel of columns.
4. For each tile, the tile kernel adds the product of the packed tile row and the packed panel.

Each number of Y must receive the blocks of k in the same order.
Then the result does not depend on how the rows were split, and a kernel that reads X where it already lies matches a kernel that packs X.

## The packing

![Packing with numbers: the weights of 4 outputs, each output in memory order, become a panel where the 4 numbers of each k are next to each other](../img/gemm-packing.svg)

In the forward pass, W is the weight matrix: the weights of each output are next to each other in memory.
The tile kernel needs the opposite order: for each k, the numbers of the outputs in the tile, side by side.
Without the packing, those numbers are a whole row apart, and each read touches a different cache line.

The packing copies each panel once.
Then the tile kernel reads the panel in memory order, and every tile row uses the same packed panel.
The rows of X of a tile pack the same way.

## Where the product appears

| Product | X | W | Rows of Y |
|---|---|---|---|
| Linear layer, forward | the input (B·T × In) | the weights | B·T |
| Linear layer, gradient of the input | dout (B·T × Out) | the weights | B·T |
| Linear layer, gradient of the weights | dout, transposed | the input | Out |
| Attention, one head | Q, P, dout or dS | K, V, Q or dout | a band of rows of the causal square |

When a product has only a few rows, as in the generation of one token, the blocking is more work than the product.
Then several outputs share one read of the input vector. [Quantized Weights](../writing/quant.md) shows that case.

## See also

The linear layers of the [GPT-2 Forward Pass](gpt-forward.md) and of [Causal Self-Attention](gpt-attention.md) are these products.
[Quantized Weights](../writing/quant.md) decode into the same panels when the product has many rows.
[A Team of Workers](team.md) runs the packing and the tiles.
