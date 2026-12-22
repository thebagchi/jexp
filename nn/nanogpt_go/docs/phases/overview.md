# How the Code Grew

The code of this program grew in phases. Each phase added one idea, or made an earlier idea faster.
These pages show each phase as pictures: what the design was before, what changed, and why.
All the work happened in December 2026, in 12 days.

## The phases

![The phases of the work as bars on the days of December 2026: phases 1 to 3, the model maths, the model files and training, on days 11 and 12; phase 4, speed and the package layout, and phase 5, GPT-2, from day 12 to 14; later work: the tokenizers from day 15 to 18, GGUF files, the checks and the quantized weights from day 19, and faster tokenizers and files from day 20 to 22](../img/phases-timeline.svg)

| Phase | Days | What it added | Page |
|---|---|---|---|
| 1 to 3 | 11 to 12 | The model maths, the model files, sampling, and training. A check compared each result with PyTorch. | [The First Design](first-design.md) |
| 4 | 12 to 14 | The same results in less time: SIMD kernels, tiles, a team of goroutines. | [Speed](speed.md) |
| 4 | 12 to 13 | A small facade over each internal package, and a SIMD library with a generator. | [The Package Layout](layout.md) |
| 5 | 12 to 14 | GPT-2 124M: the OpenAI weights, an eval mode with less memory. | [GPT-2 124M](gpt2.md) |
| Later | 15 to 22 | A GPT-2 encoder, more kinds of tokenizer with trainers, an encode command, and faster tokenizers. | [The Tokenizers](tokenizers.md) |
| Later | 11 to 20 | Lint, a convention check, a benchmark for each function, and baselines. | [The Checks](checks.md) |
| Later | 19 to 22 | GGUF files, weights in 8, 4 or 1 bits, and integer dot products. | [Quantized Weights](quantized.md) |

## Three rules that stayed

Three rules did not change from the first day to the last.

1. **A reference first.** A check compares each new part with a program that already works: PyTorch for the model, tiktoken and other libraries for the tokenizers, llama.cpp for the GGUF files.
2. **Speed only with the same results.** A faster version must give the same numbers, or the same numbers to float32 rounding. The checks run before we measure the speed.
3. **Measure, then change.** A profile shows where the time goes. A change stays only when a benchmark shows that it helps.

## How to read these pages

Each page has the same parts:

- **Before**: the design at the start of the phase.
- **The change**: what the phase added, as a picture.
- **The result**: the numbers that the phase measured.
- **What we learned**: the lessons for the next phase.

The other pages in `docs/` explain each idea in more detail. These pages link to them.
