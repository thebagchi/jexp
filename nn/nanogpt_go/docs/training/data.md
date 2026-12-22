# The Data Files

Training reads a stream of token ids from two files.
One file is the training text. The other is the validation text: training does not learn from it, and the validation loss comes from it.

[The Training Loop](training-loop.md) takes its batches from these streams.

## Symbols

| Symbol | Meaning |
|---|---|
| train.bin | The usual name of the training stream. |
| val.bin | The usual name of the validation stream. |
| token id | The number of a token in the vocabulary. |
| B | The rows of a batch. |
| T | The tokens of a row (the block size). |
| window | T tokens of the file from one position. |
| x, y | The inputs of a row, and the targets: the same window moved by one token. |
| ↵, ␣ | A new line, a space. |

## The files

![The Shakespeare text of 1,115,394 bytes: the first 90% becomes train.bin with 1,003,854 tokens, the last 10% val.bin with 111,540 tokens; the first 16 bytes of train.bin are the token ids 18, 47, 56, 57, 58, 1, 15, 47: "First Ci"](../img/data-file.svg)

The numbers in the picture are the Shakespeare character data: one character is one token, and the vocabulary has 65 tokens.

The file starts with the first token id. Each id is 2 bytes, the low byte first, so an id is at most 65,535 and a vocabulary in this layout has at most 65,536 tokens.
The tokens of every document are one stream, in order.

The first 90% of the text is the training stream. The last 10% is the validation stream.
The cut falls on a character boundary, so one character stays in one file.

This is the layout of the nanoGPT token files: 2 bytes per id, low byte first, and the same 90% / 10% split of the text as in nanoGPT's Shakespeare data.

## A random window

![A real batch of 2 rows of 8 tokens from train.bin with the seed 1337: row 0 starts at 863,523 ("you and "), row 1 at 640,726 ("or:↵Her "); y is x moved by one token](../img/data-batch.svg)

The picture is one batch from the Shakespeare training stream, drawn with one fixed seed.

For each row of a batch:

1. Draw a start from 0 to (the number of tokens − T − 1). The last target, at start + T, is still in the file.
2. The T tokens from the start are x.
3. The T tokens from start + 1 are y.

One seed draws the same windows again. The windows use their own random stream, separate from the stream that sets the first weights.
A random evaluation draws its batches from that same window stream.

Each file has to hold more than T tokens, so a window and its last target both fit.

## The exact evaluation

![The exact evaluation of val.bin with B = 12 and T = 64: 145 forward passes of 12 windows, one pass of 2 windows, one shorter window of 51 tokens; the last token is only a target](../img/data-exact.svg)

An exact evaluation reads the validation stream once, in order:

1. The windows are positions 0 to T − 1, then T to 2T − 1, and so on.
2. Each forward pass holds up to B windows.
3. The tokens that remain at the end go in one shorter window.

The first token of the file is only an input. The last token is only a target. The Shakespeare validation stream has 111,540 tokens, so it gives 111,539 losses, and each target is counted once.
A random evaluation of 200 batches (B = 12, T = 64) gives 200 × 12 × 64 = 153,600 losses, at random positions: some targets twice, some never.

## See also

[The Training Loop](training-loop.md) reads one batch from these files on each iteration.
[Encode a Long Text](../tokenizer/encode.md) writes a token file from a text that does not fit in memory.
