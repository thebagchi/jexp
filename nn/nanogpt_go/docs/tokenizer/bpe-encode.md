# BPE Encode

The model reads token ids, not text.
The encoder turns text into token ids with byte pair encoding (BPE).
The GPT-2 vocabulary has 50,257 tokens: the 256 bytes, 50,000 tokens that vocabulary training added, and the token `<|endoftext|>` between two documents.

![The encode of "Hello Jetson!": the split gives the pieces Hello, space Jetson and the exclamation mark; Hello and the exclamation mark are one token each in the whole-piece lookup; space Jetson becomes 7 byte tokens and 5 joins; the result is 15496, 14728, 261, 0; and the layout of a pair table entry, with the two places of a pair](../img/bpe-encode-flow.svg)

## Symbols

| Symbol | Meaning |
|---|---|
| piece | A part of the text from the split: a word with the space before it, a number, a run of punctuation, or a run of spaces. |
| token | A sequence of bytes in the vocabulary. Its id is its position in the vocabulary. |
| pair | Two tokens next to each other in a piece. |
| rank | The id of the token that a pair makes, when the pair makes a token. A lower rank joins first. |
| ␣ | A space, in the pictures. |

## Steps

1. Cut the text at each `<|endoftext|>`, and put its token (50256) between the parts.
2. Split each part into pieces with the GPT-2 split pattern.
   "Hello Jetson!" gives three pieces: "Hello", "␣Jetson" and "!".
   A piece starts with its space, so "␣Jetson" and "Jetson" are different tokens.
3. Look the piece up as a whole token.
   Most pieces of English text are one token. "Hello" is 15496 and "!" is 0, each from one lookup.
4. A piece that is not one token starts as one token per byte.
5. Join the pair with the lowest rank, again and again, until no pair makes a token.
6. The tokens that remain are the token ids of the piece.

## The joins

![The joins of the piece space Jetson: 7 byte tokens; the lowest rank joins o and n, then e and t, then space and J, then et and s, then space J and ets; then no pair is a token and the result is space Jets and on, 14728 and 261](../img/bpe-encode-merges.svg)

1. "␣Jetson" has 7 bytes, so it starts as 7 tokens and 6 pairs.
2. For each pair, the pair table gives the rank: the id of the token the two tokens make.
   "J" and "e" make "Je" (40932, a high rank). "o" and "n" make "on" (261, the lowest rank).
3. Join "o" and "n" into "on". Only the two pairs next to the new token need a new rank.
4. The next lowest ranks are 316 (et), 449 (␣J), 1039 (ets) and 14728 (␣Jets).
5. "␣Jets" and "on" make no token. "␣Jetson" is not in the vocabulary. The result is 14728, 261.

The rank is the id because vocabulary training made the tokens one by one, the most frequent pair first, and gave each new token the next id.
The encoder therefore joins in the same order the training used.
The vocabulary file needs no separate list of joins. The list of tokens is enough.

The encoder builds the pair table from the tokens. For each token, and each place to cut it in two, if both halves are themselves tokens, those two halves make this token.
Among the pairs that are still open, the join is the one with the lowest rank.

## The lookups

The vocabulary does not change, so the encoder builds the lookups once.

| Lookup | Key | Gives |
|---|---|---|
| Bytes | one byte, 256 values | its token |
| Whole piece | the bytes of a piece | its token, when the piece is already one token |
| Pair | two tokens | the token they make, which is the rank |

The pair table has two places for each pair, and the pair is in one of them.
A lookup reads the two places, with no loop and no branch.

## Other vocabularies

| Kind | Split | Start |
|---|---|---|
| GPT-2 | the GPT-2 split pattern | the bytes of the piece |
| GPT-4, Qwen 2, Qwen 3.5 | a newer split pattern | the bytes of the piece |
| SentencePiece BPE | before each white-space character | the characters of the piece; a character that is not a token becomes its bytes |

The joins are the same for every kind: lowest rank first.

## See also

[BPE Training](bpe-train.md) chooses the joins this page applies.
[Split Rules](split.md) cut the text into the pieces.
[Encode a Long Text](encode.md) runs this encoder on many parts of one file.
