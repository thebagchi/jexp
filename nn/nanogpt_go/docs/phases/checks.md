# The Checks

Each change of the code goes through the same checks. The checks came one at a time, when the work needed them.

## Before

On the first day, the code had the check against PyTorch and a linter. There was no rule for benchmarks, and no record of the earlier speed.

## The change

![The checks around each change: change the code; the tests and the PyTorch check (Dec 11); lint and the convention check (Dec 11 and Dec 19); the benchmarks against the baseline (Dec 19); old and new in turns (Dec 20); commit. When a check fails, the work goes back to the change](../img/phases-checks.svg)

| Day | Check | What it finds |
|---|---|---|
| Dec 11 | The tests and the check against PyTorch | A result that is different from the reference. |
| Dec 11 | Lint with 108 linters | Errors, and code that is hard to read. |
| Dec 19 | The convention check | A block on one line. Values that must be in one var block. A function with a loop and no benchmark. |
| Dec 19 | The benchmarks against the baseline | A benchmark that is slower than the earlier runs on the same machine (see [When a Change Is Real](../check/benchcheck.md)). |
| Dec 20 | Old and new in turns | Two test binaries, the old one and the new one, run one after the other on the same machine. The noise of the machine then hits both. |

**A benchmark for each function.** On December 19, each function with a loop got a benchmark. A profile of that benchmark then shows where the time goes.

**A baseline for each machine.** Each machine keeps its own baseline folder in the repository, with one file for each package. A new baseline goes in with the change that made it.

## The result

- The convention check found no function without a benchmark after December 19.
- The baselines found real changes. On December 21, they showed that the decoder of one-byte tokens was slower. The cause was a new pass that found the size of the text first. The fix writes each one-byte token directly, and the decoder became faster than before.
- They also found a false change: the tokenizer benchmarks read the README, so each edit of the README changed them. Since December 22, they read a fixed text.

## What we learned

- **A rule in a tool is a rule that stays.** A rule in a document is easy to forget. The convention check runs each time.
- **The same machine, in turns.** A busy machine changes the times. Old and new in turns gives both the same noise.
- **A large change is not always a real change.** A change of 27% with a p-value of 0.2 is noise. The rule needs a small p and a large change together.

Next: [Quantized Weights](quantized.md).
