# BPE Training

BPE training builds the vocabulary of a byte pair encoding from a text.
It starts with one token for each byte. It finds the pair of tokens that is most frequent, makes a new token from that pair, and joins the pair everywhere it occurs.
It repeats until the vocabulary has the requested size.
The order of the new tokens is the order of the joins. The encoder follows that order (see [BPE Encode](bpe-encode.md)).

## Symbols

| Symbol | Meaning |
|---|---|
| word | A piece of the text, from the split rules. For GPT-2, a word with the space before it. Tokens never cross two words. |
| count | How often the text has a word, or a pair. |
| pair | Two tokens next to each other in a word. |
| join | A new token made from a pair. The id of the token is the number of tokens that already exist. |
| queue | The pairs, best pair first. |
| ␣ | A space. |

## Join after join

![The BPE training of 5 words: join 1 is ug with count 20, then ␣p, un, ␣h, ␣hug, ␣pun, ␣pug and ␣hugs; the table shows the tokens of each word after each join](../img/bpe-train-rounds.svg)

1. Split the text into words, and count each word. The example has 5 different words: "␣hug" 10 times, "␣pug" 5, "␣pun" 12, "␣bun" 4 and "␣hugs" 5.
2. Each word starts as its bytes: the tokens 0 to 255.
3. Count each pair in each word. A pair counts as often as the word that holds it.
4. Take the pair with the highest count. When two pairs tie, take the shorter text, then the earlier text in byte order.
5. Make a new token from the pair, and join that pair in every word.
6. Repeat steps 3 to 5 until the vocabulary is full, or until no pair occurs at least twice.

In the example the vocabulary has 264 tokens: 256 bytes and 8 joins.
With those tokens, "␣hugs␣pun␣bun" encodes as 263 (␣hugs), 261 (␣pun), 32 (␣), 98 (b) and 258 (un).

## Count only what the join changes

![The pair counts of round 1 with the words that give them; the counts that change when join 1 joins u g; and the queue with an old entry whose count is too high](../img/bpe-train-counts.svg)

Counting every pair again after each join is too slow for a vocabulary of 50,000 tokens.
A join changes only the pairs beside it.

1. For each word that contains the pair, find every place where the pair sits.
2. Subtract the count of the word from that pair, and from the pair on its left and the pair on its right.
3. Join the two tokens into one.
4. Add the count of the word to the new pair on the left of the new token, and to the new pair on its right.

In the example, join 1 (u g → ug) changes 7 pairs. The other 5 pairs keep their counts.

A list of the words that contain each pair makes the join look only at those words.

## The queue

The queue gives the best pair first, by the rule of step 4. It is a heap, so it does not sort every pair.

- When a count grows, the pair goes in again, with the new count. Its old entry is out of date. When the old entry comes out, the loop skips it.
- When a count drops, the old entry stays. When it comes out with the wrong count, it goes back with the true count.
- A pair whose count is less than 2 does not go in.

In the example, join 1 drops the count of "p u" from 17 to 12, and the old entry with 17 stays.
That entry comes out in round 3 and goes back with 12. Then "u n" with 16 comes out, and join 3 makes "un".

## The same steps, different first tokens

The same loop builds these vocabularies. The first tokens and the split rules change.

| Tokenizer | First tokens | Other rules |
|---|---|---|
| Byte BPE (as GPT-2) | the 256 bytes | the GPT-2 split rules |
| GPT-4 BPE | the 256 bytes | the GPT-4 split rules (see [Split Rules](split.md)) |
| Qwen 2 and Qwen 3.5 BPE | the 256 bytes | the split rules of Qwen |
| SentencePiece BPE | the 256 bytes, plus the frequent characters of more than one byte | a token has at most 16 characters, of one script; a byte that is not a full character does not join |
| WordPiece | the same first tokens as SentencePiece BPE | a pair inside a word is a different token from the same pair at the start of a word |

For SentencePiece BPE and WordPiece, the frequent characters fill at most half of the free places. They cover 99.95% of the characters of the text. The other characters stay as their bytes.

SuperBPE uses this loop for its first stage, the tokens inside words. Its second stage has its own loop (see [SuperBPE](superbpe.md)).

## See also

[BPE Encode](bpe-encode.md) applies the joins in the order this page makes them.
[Split Rules](split.md) cut the text into pieces before the count.
[SuperBPE](superbpe.md) and [WordPiece](wordpiece.md) use this loop, with their own rules.
