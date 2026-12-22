# WordPiece

WordPiece is the tokenizer of BERT.
It has two kinds of token: a token for the start of a word, and a token for the inside of a word. BERT writes an inside token with "##" in front of it, as in "##ug".
To encode a word, take the longest start token that matches, then the longest inside token, and repeat the inside match until the word is empty.

## Symbols

| Symbol | Meaning |
|---|---|
| word | A piece of the text from the GPT-2 split rules: a word with the space before it (see [Split Rules](split.md)). |
| start token | A token that can be the first token of a word. |
| inside token | A token that can only follow the first token of a word. The pictures show it as BERT does: ##ug. |
| place | Of a pair: at the start of a word, or inside the word. |
| ␣ | A space. |

A token of one character is both a start token and an inside token, so every word has a split.

## The training

![The WordPiece training of the 5 words of the BPE page: the first pair of ␣hugs is a start pair, the other pairs are inside pairs; the 10 joins give ##ug, ␣p, ##un, ␣h, ␣hug, ␣pun, ␣pug, ␣hugs, ␣b and ␣bun](../img/wordpiece-train.svg)

WordPiece training is the BPE loop (see [BPE Training](bpe-train.md)) with one extra fact: each pair has a place.

1. A pair at the start of a word is a start pair. Every other pair is an inside pair.
2. A start pair and an inside pair of the same two tokens are two different pairs, and they are counted separately.
3. A join of a start pair gives a start token. A join of an inside pair gives an inside token. The join changes only the pairs of the same place.
4. The rule for the best pair is the BPE rule: the highest count, then the shorter text, then the earlier text in byte order.

In the example, "u g" occurs in ␣hug, ␣pug and ␣hugs, always inside the word, so join 1 gives the inside token ##ug. Join 5 joins the start token ␣h and the inside token ##ug into the start token ␣hug.
The joins match the BPE joins of the same words. The places are the new information.

The first tokens are the 256 bytes and the frequent characters of more than one byte, as for SentencePiece BPE.
In the vocabulary, an inside token has a mark, and the other tokens do not.

## The encoder

![The WordPiece encoder on ␣hugs, ␣bugs and unhug at the start of a text: the tokens that match at each position, and the longest one; unhug gives u n h ##ug, BPE gives un h ug](../img/wordpiece-match.svg)

The encoder keeps two tries (see [Unigram](unigram.md) for the trie): one of the start tokens, one of the inside tokens. The one-character tokens are in both.

1. Split the text into words with the GPT-2 split rules.
2. At the start of a word, take the longest start token that matches. The start trie finds every match in one pass over the bytes.
3. After that token, take the longest inside token that matches, from the inside trie.
4. Repeat step 3 until the word is empty.
5. When no token matches, emit the bytes of the first character.

The examples use the vocabulary of 266 tokens from the training picture:

| Text | WordPiece | BPE |
|---|---|---|
| ␣hugs | ␣hugs | ␣hugs |
| ␣bugs | ␣b ##ug s | ␣b ug s |
| unhug, at the start of a text | u n h ##ug | un h ug |

"un" is only an inside token. At the start of a text, "unhug" has no space in front of it, so "un" sits at the start of the word and the encoder cannot use it.

The encoder takes that longest match and does not search the other splits. A shorter first token can be a better split. One pass over the word is what the longest match buys.

## Choices that differ from BERT

- The words come from the GPT-2 split, with the space in front of the word, so the tokens decode to the same text. BERT drops the spaces.
- A character that is not a token becomes its bytes. BERT replaces the whole word with one unknown token.
- A character is one token at both places. BERT keeps a separate token for each place ("s" and "##s").
- Training uses the most frequent pair, the BPE rule.

## See also

The pairs are counted by [BPE Training](bpe-train.md).
The pieces come from [Split Rules](split.md).
The trie is the trie of [Unigram](unigram.md).
