# GPT-2 124M

Phase 5 ran the real GPT-2 124M of OpenAI. The goal was the loss of the nanoGPT README on OpenWebText, on the CPU of the Jetson.

## Before

The small models of phases 1 to 4 had fewer than 11 million parameters. GPT-2 124M has 124 million, and a context of 1,024 tokens. In train mode, a batch of 8 × 1,024 tokens needs about 15.4 GB. The Jetson has 8 GB.

## The change

![GPT-2 124M: the OpenAI weights go through the export script into a model file; the eval mode keeps the activations of one block only, 1.6 GB in place of 15.4 GB; the two results are the loss on OpenWebText and the same text as PyTorch](../img/phases-gpt2.svg)

1. **The export script reads the OpenAI weights.** It writes the same model file as in phase 2. No new file format was necessary.
2. **An eval mode.** A forward pass with no backward pass does not need the activations of all blocks. The eval mode keeps one block of activations. It calculates the loss in parts, with no table of probabilities. For a batch of 8 × 1,024 tokens, it needs about 1.6 GB (see [The Memory of the Model](../model/memory.md)).
3. **Sampling always uses the eval mode.**

## The result

| Run on OpenWebText, 1,000 batches | Train loss | Val loss | Time |
|---|---|---|---|
| Go, CPU of the Jetson | 3.1001 | 3.1209 | 4 h 58 min |
| PyTorch, GPU of the Jetson | 3.1066 | 3.1245 | 13 min 42 s |
| The nanoGPT README | 3.11 | 3.12 | |

- For one batch of 8 × 1,024 tokens, Go took 17.9 s and PyTorch on the CPU took 19.6 s. The GPU took 0.82 s.
- With top-k 1, the Go text of 40 tokens was the same as the PyTorch text, byte for byte.
- The load took 1.4 s in Go and about 28 s in PyTorch.

## What we learned

- **The memory decides what can run.** The eval mode made GPT-2 fit on a machine with 8 GB.
- **The model file format was good enough.** A format of one header and one array took the large model with no change.
- **The GPU is much faster.** The CPU code was faster than PyTorch on the CPU, but the GPU was 22 times faster. A GPU backend is still open work.

Next: [The Tokenizers](tokenizers.md).
