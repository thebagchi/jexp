# When a Change Is Real

The tool runs each benchmark many times and compares those runs with a baseline: an earlier run of the same benchmarks on the same machine.
A row counts as slower only when two things are both true. The change is unlikely if nothing really changed, and the change is large enough to matter.

## Symbols

| Symbol | Meaning |
|---|---|
| run | One timing of one benchmark: the time of one loop, and the heap objects of one loop. |
| baseline | The runs kept from an earlier measurement on this machine. |
| median | The middle value of the 10 runs. |
| p | The p-value. If the speed did not change, p is the probability of a difference at least this large. A small p means the change is probably real. |
| sec/op | The time of one loop. |
| allocs/op | The number of heap objects of one loop. |

## One compare

![The steps of one compare: run the benchmarks, keep the results, compare with the baseline, judge each row, report; in the update the results become the new baseline](../img/benchcheck-flow.svg)

1. Run each benchmark 10 times. Keep the time of one loop and the number of heap objects of one loop.
2. Compare with the baseline. The compare gives the old median, the new median, and a p-value.
3. Judge the time, and judge the heap objects.
4. Report each row that changed. A slower row is a failure. A faster row is reported, and it is not a failure.

A new baseline stores the new runs and skips the compare. Benchmarks that this run did not include stay in the baseline, so a partial run does not erase them.

The full GPT-2 124M benchmarks hold several gigabytes (see [The Memory of the Model](../model/memory.md)). A machine that cannot hold them skips those benchmarks.
The tool keeps a CPU profile and a memory profile of each package with the runs. They show where the time went in a slower row.

## The rule

![The plane of change and p: above p = 0.05 all rows are the same; below it, a change below −5% is faster and above +5% is slower; the 9 time rows of a real compare are dots, and only Encode with 1 and 8 workers is faster](../img/benchcheck-rule.svg)

For each benchmark the compare reports the median of the baseline, the median of the new runs, and the p-value of the 10 + 10 values. The p-value is the Mann–Whitney U test: it compares the order of the 20 values, not their sizes.

| Kind | Rule |
|---|---|
| slower | p < 0.05 and the median is more than 5% higher |
| faster | p < 0.05 and the median is more than 5% lower |
| the same | p ≥ 0.05, or the change is 5% or less |

A benchmark that only the new run has is "new". A benchmark that only the baseline has is "gone".
Each benchmark is judged twice: once for the time, once for the heap objects. The bytes per second follow from the time, and the bytes of the heap follow from the number of heap objects.

Ten runs are enough for this test to call a real change of a few percent significant. Fewer runs leave the test able to see only large changes.

## Two rows from one compare

![Encode with 8 workers: median 21.04 to 17.68 ms, change −16.0%, p 0.002, faster; Step of the training: median 64.16 to 46.36 ms, change −27.7%, p 0.218, the same](../img/benchcheck-compare.svg)

The two rows in the picture are the same work, run again a short time later.

| Row | Medians | Change | p | Kind |
|---|---|---|---|---|
| Encode, 8 workers | 21.04 ms to 17.68 ms | −16.0% | 0.002 | faster |
| The training step | 64.16 ms to 46.36 ms | −27.7% | 0.218 | the same |

The training step moved by −27.7%, and the values of each run spread from 30 ms to 84 ms, so p is 0.218. A large change is not enough. It also has to be stable across the runs.
The encode row got faster with the same work. Other work on the machine moves the times, mostly when many workers run. A quiet machine makes the compare mean what it says.
The heap objects of that encode row stayed put: 669.5 to 669, a change of −0.1%.

The tool compares a baseline only with runs on the same machine. The same benchmark takes a different time on a different CPU.

## See also

[The Memory of the Model](../model/memory.md) is why a small machine skips the largest benchmarks.
