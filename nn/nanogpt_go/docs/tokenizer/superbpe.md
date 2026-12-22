# SuperBPE

SuperBPE (Liu and others, 2025, arXiv 2503.13423) is a byte BPE whose tokens can hold more than one word, for example "␣of␣the" or ",␣my␣lord".
The paper calls them superwords. With superwords, the same text needs fewer tokens.

Training and encoding each have two stages:

1. Stage 1 is the BPE of GPT-2 (see [BPE Training](bpe-train.md) and [BPE Encode](bpe-encode.md)). Its tokens stay inside one piece of the split rules (see [Split Rules](split.md)).
2. Stage 2 joins the tokens of stage 1, and a join may cross the end of a word.

## Symbols

| Symbol | Meaning |
|---|---|
| subword | A token of stage 1. |
| superword | A token of stage 2. It can hold more than one word. |
| transition | The number of tokens of stage 1. The usual share is 90% of the vocabulary, as 180,000 of 200,000 in the paper. |
| part | The stage-1 tokens between two cuts. Stage 2 joins inside each part on its own. |
| ␣ | A space. |
| ↵ | A new line. |

## The two stages

![The line "I pray you, my lord, of the king." has 11 tokens after stage 1 and 8 tokens after stage 2: ",␣my␣lord" (token 956) and "␣of␣the" (token 933) are superwords](../img/superbpe-stages.svg)

The vocabulary in the picture has 1,000 tokens: 900 subwords and 100 superwords, trained on 90% of the Shakespeare text.

Stage 2 joins the way stage 1 encodes: the pair whose token has the lowest id joins first.
In the example, "," and "␣my" give ",␣my" (token 915), and then ",␣my" and "␣lord" give ",␣my␣lord" (token 956).

## The training

Stage 1 is the BPE loop, up to the transition. In the example that is 256 bytes and 644 joins.

Stage 2 cannot use a table of separate words, because a superword crosses the end of a word. Stage 2 keeps one long list of tokens:

1. Encode the whole text with the stage-1 tokens. On 90% of the Shakespeare text that list has 426,384 tokens.
2. Link each token to the token before it and the token after it.
3. Count each pair of tokens, and keep the positions of each pair.
4. Take the pair with the highest count, from a queue as in stage 1. Make a new token, and join the pair at every position.
5. Repeat step 4 until the vocabulary is full.

![The stage 1 tokens of "Yes, my lord, my liege." in a list with links; the join of "," and "␣my" at positions 2 and 5 makes the tokens after them empty, and changes only the pair counts beside each join](../img/superbpe-train.svg)

A join changes the list only where it lands. The second token becomes empty, and the link of the first token skips that empty token. The three pairs the join removes lose 1 from their counts, and the two new pairs gain 1.

These are the first joins of stage 2 in the example, together with the joins of the line at the top of the page:

| Token | Text | Pair | Count |
|---|---|---|---|
| 900 | :↵ | : + ↵ | 7,662 |
| 901 | ↵↵ | ↵ + ↵ | 6,178 |
| 902 | ,↵ | , + ↵ | 5,008 |
| 903 | .↵↵ | . + ↵↵ | 4,358 |
| 907 | ,␣and | , + ␣and | 1,043 |
| 915 | ,␣my | , + ␣my | 463 |
| 933 | ␣of␣the | ␣of + ␣the | 269 |
| 956 | ,␣my␣lord | ,␣my + ␣lord | 199 |

Stage 2 can also join inside a word. "aster" (token 996) is one: stage 1 stopped before it made that token.

### What may become a superword

| Rule | Why |
|---|---|
| At most 4 words. | The limit used in the authors' training. |
| At most a fixed number of bytes. The example uses 1,024. | A length limit stops one token from growing without a bound. |
| No colon followed by a space. | The authors' training skips that pair: such a token is a poor ending for a prompt that stops on a colon. In the example, ":" + "␣" occurs 5 times and never becomes a token. |
| No pair whose text is already a subword. | Stage 1 could have made that token and did not. The pair crosses the end of a piece. |
| A number never joins the text beside it. | The list has a cut at the start and at the end of each number. |

## The encoder cuts where a join can never land

Stage 2 has to join the pair with the lowest id in the whole text first. Searching the whole text for every join is too slow.
Most subwords can never sit side by side inside a superword. The encoder cuts the list of subwords at those places, and joins inside each part alone.
A join can never cross a cut, so the cuts leave the result unchanged.

![The 15 subwords of "What is the matter, my lord?↵The 3 men" with 10 cuts; only the parts ",␣my␣lord" and "?↵The" have more than one token; in "?↵The", "?↵" (token 914) joins before "↵The" (token 934)](../img/superbpe-cuts.svg)

The near table lists every pair of subwords that some superword can place side by side. The trainer builds it from the stage-2 joins: for a join of a + b, the last subwords of a and the first subwords of b can sit side by side.

In the example, 9 of the 11 parts hold a single token, and they go straight into the result.

On the last 10% of the Shakespeare text, which the training did not see, this vocabulary gives 44,072 tokens with SuperBPE and 49,643 tokens with byte BPE. Fewer tokens means the model sees more of the text in one window.

## See also

[BPE Training](bpe-train.md) is stage 1.
[BPE Encode](bpe-encode.md) is the encoder of one piece.
[Split Rules](split.md) are the cuts that stage 1 does not cross.
