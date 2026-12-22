# The First Design

Phases 1 to 3 made a Go program that does what nanoGPT does: the model maths, the model files, sampling and training.
The goal was the same numbers as PyTorch, not speed.

## Before

nanoGPT is a small GPT in Python and PyTorch. Go cannot read the files of PyTorch, and Go has no PyTorch.

## The change

![The first design: nanoGPT in PyTorch and an export script on the Python side; the export script writes a check file, a model file and a vocabulary file, and the data preparation of nanoGPT writes the token files; one Go program with the commands Check, Sample and Train, and a model with all parameters in one float32 array; the check of Go against PyTorch at the bottom](../img/phases-first.svg)

1. **A Python script exports plain files.** The script reads nanoGPT and writes files that Go can read: a check file, a model file and a vocabulary file. The data preparation of nanoGPT already writes the token files, and Go reads them as they are.
2. **One array for all parameters.** All the parameters of the model are in one float32 array. The gradients and the two moments of AdamW use the same order. One loop can then update all of them (see [The Memory of the Model](../model/memory.md)).
3. **Plain Go loops.** The forward pass, the backward pass and AdamW are plain loops at first. Plain loops are easy to compare with PyTorch.
4. **One program, three commands.** Check compares the Go results with the PyTorch results. Sample writes text. Train trains a model.

| Phase | Day | What it added |
|---|---|---|
| 1. The model maths | Dec 11 | The forward and backward pass of all layers, AdamW, the check command. |
| 2. Model files and sampling | Dec 11 | Save and load a model, the vocabulary, the sample command. |
| 3. Training | Dec 12 | The token files, the settings of nanoGPT, the training loop. |

## The result

- The check passed on the PC (amd64) and on the Jetson (arm64). The largest difference was 1.9e-7 for the logits and 9e-8 for the gradients. After 5 AdamW steps, the losses differed by 3.6e-6. These differences are float32 rounding.
- With top-k 1, the Go text of 500 tokens was the same as the PyTorch text, byte for byte.
- The CPU example of the nanoGPT README trained in about 9 minutes on the Jetson. The val loss was 1.9065. The README gives approximately 1.88. The difference is in the noise of the random batches.

## What we learned

- **A check file is a strong test.** It holds the inputs and the outputs of PyTorch. Each later change ran this check again.
- **Plain files keep the two sides apart.** Python writes the files one time. Go reads them with no Python at run time.
- **One array makes the memory simple.** A model file, a gradient pass and an AdamW step all walk the same order.

Next: [Speed](speed.md).
