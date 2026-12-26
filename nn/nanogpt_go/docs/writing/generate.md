# Writing Text

The model writes text one token at a time.
For each new token it reads the text so far and gives a score (a logit) to every token in the vocabulary.
Then it draws one token at random from those scores.
It adds that token to the text, and the step runs again.

## Symbols

| Symbol | Meaning |
|---|---|
| V | The tokens in the vocabulary: 50,257 for GPT-2. |
| logit | The score of one token. The model gives V logits at the position it is predicting. |
| temperature | The step divides the logits by it before the softmax. A usual value is 0.8. |
| top-k | Only the k tokens with the highest logits stay. A usual value is 200. |
| block size | The most tokens the model can see. GPT-2 uses 1,024. |
| window | The last tokens of the text, at most the block size. |
| ␣ | A space. |

## From the logits to the next token

![The steps from 6 made-up logits to the next token: divide by the temperature 0.8, keep the top 3, the softmax gives 0.599, 0.250 and 0.151, and the random number 0.70 selects the second token](../img/generate-steps.svg)

1. The forward pass of the window gives the V logits of the last position.
2. Divide each logit by the temperature.
3. Top-k: find the k-th largest score. Every score below it becomes −∞. A score of −∞ has probability 0.
4. Softmax: subtract the largest score, take e to the power of each score, and divide each by the sum. These probabilities add up to 1.
5. Draw a random number r from 0 to 1. Lay the tokens on a line from 0 to 1, each as long as its probability. The token under r is the next token.

The draw is the reason two samples of one prompt differ. The same seed draws the same text.
In the picture, "␣mat" has probability 0.599, and r = 0.70 falls on "␣floor".

The same draw can skip the division. Multiply r by the sum from step 4, then subtract the value of each token in order.
The token that makes the remainder less than 0 is the next token.
When two tokens tie with the k-th largest score, both stay, so top-k can keep more than k tokens.

## The temperature

![The probabilities of the same 6 made-up logits at the temperatures 0.5, 0.8, 1.0 and 1.5: the most probable token has 0.72, 0.54, 0.47 and 0.37](../img/generate-temperature.svg)

| Temperature | Effect |
|---|---|
| Less than 1 | The large logits grow against the small ones. The text is more usual, and it repeats more. |
| 1 | The probabilities of the model, unchanged. |
| More than 1 | The probabilities move toward each other. The text is more random, and it has more errors. |

The temperature is greater than 0. A very small temperature draws the most probable token almost every time.
Top-k has already dropped the smallest logits, so a high temperature cannot draw them.
With k = 0, all V tokens stay.

## The loop

![The loop with a block size of 8 characters: the prompt "To be, " grows by one token in each step; from step 3, the window drops the first tokens; the positions in the window start at 0](../img/generate-loop.svg)

1. Take the window: the last tokens of the text, at most the block size.
2. Run the forward pass with B = 1 and T = the length of the window. Only the logits of the last position are needed.
3. Draw the next token, as above.
4. Add that token to the end of the text.
5. Repeat until the text has the requested number of new tokens.

Once the text is longer than the block size, the window is the last block-size tokens. The earlier tokens stay in the written text.
Inside the window the positions start at 0 again. The position embedding has a row for each position from 0 to block size − 1.

The loop in the picture runs the whole window in each step.
While the text is shorter than the block size, each step then does a little more work than the step before it.
After that, each step is a forward pass of block-size tokens.

A KV cache keeps the keys and the values of the earlier positions. Then the prompt runs one time, and each new token is a forward pass of one row (see [The KV Cache](kv-cache.md)).
With the position embedding of GPT-2, the cache works only while the text fits in the block size.
When the window moves, each token gets a new position, and each step runs the full window again.

Writing text uses the small activation buffer of evaluation. For GPT-2 124M that is about 811 MB (see [The Memory of the Model](../model/memory.md)).
The KV cache adds 72 KiB for each token of the sample.

## A usual setting

| Setting | Value |
|---|---|
| Prompt | a line end |
| Samples | 10 |
| New tokens of each sample | 500 |
| Temperature | 0.8 |
| Top-k | 200 |
| Seed | 1337 |

One random stream, started from the seed, supplies every sample. Each sample differs from the others, and a second run with the same seed writes the same samples.
The prompt is text, turned into token ids (see [BPE Encode](../tokenizer/bpe-encode.md)), or it is token ids already.

## See also

The logits come from the [GPT-2 Forward Pass](../model/gpt-forward.md) with no targets.
The keys and the values of the earlier positions stay in [The KV Cache](kv-cache.md).
The bytes of this use are in [The Memory of the Model](../model/memory.md).
The prompt becomes token ids in [BPE Encode](../tokenizer/bpe-encode.md).
A model can also be loaded from a [GGUF file](gguf.md).
