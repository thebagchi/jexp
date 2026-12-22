# Speed

Phase 4 made the same maths faster. Each change had to give the same results as before, and the check against PyTorch had to pass with each kernel set.

## Before

After phase 3, the model used plain Go loops. One training step of the small model of the nanoGPT README took 264 ms on the Jetson with 6 threads. PyTorch on the same CPU took 76 ms.

## The steps

![One training step of the small model on the Jetson after each change of phase 4: plain Go loops 264 ms, SIMD kernels and tiles 112 ms, then 104.8, 98, 96, 84, 78.5, 64.5, 53.4 and at the end 39.9 ms after fewer copies and passes and kept buffers; PyTorch on the CPU takes 76 ms](../img/phases-speed.svg)

| Change | What it did |
|---|---|
| SIMD kernels and tiles | Assembly kernels for NEON, AVX2 and SSE. A matrix product in tiles: the sums of a tile stay in the registers. |
| Faster exp and erf | Float32 formulas with a small error, in place of the float64 functions of Go. |
| Less waiting | The product packs all blocks first, then does all tiles: two waits for each product, not two for each block. |
| A larger tile | An 8 × 12 tile on NEON: 96 sums in 24 vector registers, 2 loads for 24 vector multiply-adds. |
| The GELU in SIMD | Four values at a time, with the same formulas as the Go version. |
| No heap objects in the loops | A profile of GPT-2 showed 6.8 GB of garbage for one forward pass. The kernel arguments now live in one place for each call. |
| Edge tiles, few rows | The tiles at the edge of a matrix use the kernel on a full buffer. A product with few rows uses a dot product of 4 weight rows. |
| A team of goroutines | The goroutines stay alive between the parallel regions. One region started and ended in about 50 µs before. |
| Fewer copies and passes, kept buffers | Several changes: fewer copies of A, AdamW and layer norm in the kernel sets, a shorter GELU chain. The product keeps its buffers between calls. The first block writes the start value of the output, so the extra passes for the residual and the bias are gone. |

The last step was faster than PyTorch on the same CPU: 39.9 ms against 76 ms.
The bar of 104.8 ms comes from the compare with PyTorch on the same day, after the change of exp and erf.

## The layers of the fast path

![The layers of the fast path: the model uses a team of goroutines; the team runs the parts of the matrix product; the product uses a kernel set chosen at the start; the kernel set has the tile kernel, which takes about 76% of the time](../img/phases-layers.svg)

Phase 4 made five layers. Each layer has one job.

1. **The model** calls the products and the kernels. It does not know which CPU it runs on.
2. **The team** runs the parts of a parallel region. Each goroutine takes the next part from one counter.
3. **The matrix product** cuts the matrices into blocks that stay in the cache, and packs them in memory order (see [A Fast Matrix Product](../model/gemm.md)).
4. **The kernel set**: the program chooses it one time at the start: NEON, AVX2, SSE or Go. Each set gives the same results, to float32 rounding.
5. **The tile kernel** is the inner loop. It takes about 76% of the time of one thread.

## Tried, and not kept

Some ideas did not help. They are part of the history too.

- One parallel region for the packing and the tiles (3 versions): not faster.
- Both backward products in the same regions: not faster.
- Threads fixed to cores: faster with 2 threads, but 3% slower with 4 and 6 threads.
- A division with a fast estimate in the GELU: 5% slower than the plain division.

## What we learned

- **The profile finds the cause.** The garbage of the GPT-2 pass and the short parallel regions were not visible in the code. A profile showed both.
- **Small regions need a team.** A new goroutine for each region costs more than the work of a short region.
- **The Go kernel set stays.** It is slow, but it runs on each CPU, and it is the reference for the other sets.

Next: [The Package Layout](layout.md).
