# A Team of Workers

A training step is many short parallel regions: a loop over rows, tiles or parameters.
The items inside one region are independent, and the regions follow each other.
The same workers stay alive from one region to the next.
A fresh set of workers for every region would cost about as much as a short region itself.

## Symbols

| Symbol | Meaning |
|---|---|
| worker | One thread that shares the region. One worker for each CPU is a usual choice. |
| region | One parallel loop: the items 0 to n − 1, cut into parts. |
| part | Some items of a region, next to each other. One worker does one part at a time. |
| job | The region that the team does now. |
| caller | The worker that starts the region. It is worker 0, and it takes parts too. |
| spin | Check a value again and again, with no sleep. |

## The parts of a region

![The work split of a layer norm of 768 rows with 6 workers: 24 parts of 32 rows, and a simulated schedule where each worker takes the next part; one worker wakes late and one is stopped](../img/team-split.svg)

1. A region with n items and g workers has 4 × g parts. Each part has ⌈n / (4 × g)⌉ items.
2. The job has one counter: the first item of the next part.
3. Each worker adds the part size to the counter in one step that the others cannot split. The old value is the start of its part.
4. When the start is n or more, that worker has no part left and stops.
5. The region is done when the number of finished items is n.

A worker that starts late, or that the operating system stops for a time, takes fewer parts.
The other workers take the parts that remain.
One part per worker would hold the end of the region until the slowest worker finishes.

A region with fewer items than workers uses fewer workers. With one worker, the caller does the loop alone.
A part that starts another region runs that inner region alone, on the worker that does the part.

## What can run at the same time

| Work | Independent items |
|---|---|
| Embedding, layer norm, the loss | the rows: B · T |
| Attention, forward and backward | the heads of the batch: B · H. One worker can take whole heads. |
| GELU | the floats |
| Layer norm backward | each part adds the gradients of its rows into its own rows of a buffer. The caller adds those rows at the end. |
| Matrix product | two regions: the packing of the panels, then the tiles of the output (see [The Matrix Product](gemm.md)) |
| A product with few rows (the gradient of a weight) | the columns are split as well, so every worker has work until the end |
| AdamW | the floats of each tensor |

## Where the workers wait

![The caller and one worker over three regions: work, spin up to 1 ms, then sleep until a wake; the worker sleeps after a long gap and wakes late](../img/team-wait.svg)

A worker waits in two places:

1. After its parts, it waits for the next job.
2. The caller, after its own parts, waits until every part is done. Another worker may still hold the last part.

In both places the worker spins for up to 1 ms, then sleeps. A spinning worker reads the clock once every 64 checks.
A longer wait ends in sleep, and the other side sends a wake.

A wake costs more than a spin. A worker that wakes late finds the parts of a short region already taken.
A spin occupies a CPU, so a worker with no job beyond that short time sleeps. The gap between two iterations is such a wait.

## A wake that is not lost

![The three orders of the worker that wants to sleep and the caller that puts a new job: in each order, the worker takes the job or receives the wake; no wake is lost](../img/team-handshake.svg)

The worker and the caller share one flag.
Exactly one of them clears it. That side decides how the worker continues.

The worker:

1. Sets its flag to asleep.
2. Checks for a new job again.
3. If a job is there, it tries to clear the flag. When it clears the flag, it takes the job and stays awake.
4. Otherwise it sleeps until a wake arrives.

The caller:

1. Publishes the new job.
2. Tries to clear the flag of each worker. When it clears a flag, it sends one wake to that worker.

The three orders in the picture all finish with the worker either taking the job or receiving exactly one wake.
The end of a job uses the same flag between the last part and the caller.

## See also

[The Training Loop](../training/training-loop.md) is a long sequence of these regions.
The two regions of a matrix product are in [The Matrix Product](gemm.md).
