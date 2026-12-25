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

## The cache sets

A cache keeps memory in lines of 64 bytes. The address of a line selects one set of the cache, and each set holds only a few lines (the ways).
A kernel that reads X where it lies can be slow even when it needs only a few lines: when all its lines select the same set.

![A toy cache of 8 sets and 2 ways: with a k stride of one way, the 16 lines of a tile row all go to set 0, only the last 2 stay and 14 are pushed out; packed, 4 k values share a line, the 4 lines go to sets 0 to 3 and all stay](../img/gemm-sets.svg)

1. The set of a line is (address / 64) mod (the number of sets). One way is the number of sets × 64 bytes.
2. When the distance from one k to the next is a multiple of one way, every k selects the same set.
3. That set keeps only the last lines (as many as it has ways). The cache pushes the other lines out, and the next panel reads them again from a slower level.
4. The packed copy puts the numbers of each k next to each other. It reads in memory order and uses all sets.

The gradient of a weight matrix has this layout. X is dout transposed: the rows of one k are next to each other, and the next k is Out numbers away.
In GPT-2 124M, Out is 3,072 for the first MLP layer: 12 KiB, three times the 4 KiB of one way on the PC.
A tile kernel that read X where it lay was 40% slower than with the rows in order. A packed copy removed the difference: on the PC with one thread, 44.6 → 32.4 ms; on the Jetson, 3% faster.
A cache with other sizes gives another number, but the rule is the same: a power-of-two stride is a risk, and memory order is safe.

## Prefetch

A prefetch loads a line into the cache before the kernel needs it.
The CPU has a hardware prefetcher: it finds a stream of reads in memory order, or with a constant step, and loads the next lines itself.
A software prefetch is an instruction in the loop (`PREFETCHT0` on x86, `PRFM` on Arm). It can help when the hardware prefetcher cannot find the next address.

Three loops of the product got a software prefetch at several distances. None was kept:

| Loop | What it reads | Software prefetch | Result |
|---|---|---|---|
| The packing of W | 8 to 16 rows of W, each in memory order | 256 to 2,048 bytes ahead in each row | The output layer of GPT-2: the same speed on the PC and on the Jetson. The packing alone: slower from 512 bytes ahead (up to 21%). |
| The product of 4 quantized rows ([Quantized Weights](../writing/quant.md)) | one stream of packed blocks | 512 to 2,048 bytes ahead | Jetson: Q8_0 7 to 12% slower; Q4_0 the same. |
| The tile kernel | the panel and the tile row | X 4 to 16 k ahead; the panel 256 or 512 bytes ahead | Jetson: the same (±1%). PC: no significant change. |

Each of these loops reads a few streams in order or with a constant step, and the hardware prefetcher already follows them.
A software prefetch then only adds instructions, and it can push needed lines out of the cache.
When a read is slow, find the cause first. The slow tile kernel of the last section did not need a prefetch: its lines all used one set.

## What limits a kernel

A kernel waits for one of three things: its own instructions (the arithmetic units and the results of earlier instructions), the memory, or the front end (the next instructions to decode).
The CPU has counters for its events (the PMU). Four of them show which wait is the largest:

1. **Instructions per cycle (IPC).** A high value means that the units are busy.
2. **Back-end stall.** The cycles in which the next instruction cannot start: it waits for a result, for a free unit, or for the memory.
3. **Memory stall.** The part of the back-end stall that waits for the memory.
4. **Front-end stall.** The cycles in which no instruction is ready to start.

Read them together:

- Low IPC and a large memory stall: the kernel is memory-bound. Fewer bytes help (for example [quantized weights](../writing/quant.md)); fewer instructions do not.
- High IPC and almost no memory stall: the kernel is compute-bound. Fewer or cheaper instructions help; a prefetch or fewer passes over the memory do not.

The kernels of the Jetson, one thread, one pass over a GPT-2 matrix of 3,072 × 768:

| Kernel | IPC | Back-end stall | Memory stall | Vector instructions | The limit |
|---|---|---|---|---|---|
| Tile 8 × 12 (float32) | 2.32 | 22% | 0.3% | 86% | The multiply-adds: about 1.9 for each cycle, of 2 that the core can do. |
| Dot product of 4 rows, float32 weights | 0.99 | 66% | 58% | 49% | The memory: 9.4 MB of weights for each pass. |
| Dot product of 4 rows, packed Q8_0, int8 x | 2.39 | 25% | 0.7% | 49% | Its own instructions. |
| Dot product of 4 rows, packed Q4_0, int8 x | 2.39 | 27% | 0.04% | 61% | Its own instructions. |

The table explains the trials of the last sections.
The quantized kernels do not wait for the memory on one core, so a prefetch cannot help them.
A trial that added the bias inside the quantized kernel, in place of a separate pass over the output, was not faster either: the separate pass was cheap.
The tile kernel is near the limit of the multiply-adds, so a better order of its instructions (a software pipeline) can give at most about 4%.
With 6 threads the cores share the memory, so the memory takes a larger part of the time. Measure with the threads of the real use before a change.
The test TestPMU of the kernel package counts these events.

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
