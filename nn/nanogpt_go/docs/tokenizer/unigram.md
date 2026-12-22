# Unigram

The Unigram tokenizer, from SentencePiece and used by T5, gives each token a probability.
To encode a word, it finds the split whose tokens have the highest product of probabilities.
BPE adds tokens (see [BPE Training](bpe-train.md)). Unigram training does the opposite: it starts with many pieces and removes the pieces the text needs least.

## Symbols

| Symbol | Meaning |
|---|---|
| word | A piece of the text from the SentencePiece split rule: a word with the space before it (see [Split Rules](split.md)). |
| piece | A token the trainer is still keeping. |
| value | The log of the probability of a piece. The value of a split is the sum of the values of its pieces. |
| lattice | Every piece inside a word. Each piece is an edge from its first position to the position after its last byte. |
| best | At a position, the highest value of any split of the text before that position. |
| expected count | How often the text uses a piece, over every split, weighted by the probability of that split. |
| ␣ | A space. |

## The best split of a word

![The lattice of ␣bug with 8 edges; the best split is ␣b and ug with −7.588; ␣bu and g gives only −7.876](../img/unigram-lattice.svg)

The values in the picture are the first values of the trainer on the 5 words of the BPE page (␣hug 10 times, ␣pug 5, ␣pun 12, ␣bun 4, ␣hugs 5). The word ␣bug is not in that text.

The encoder walks the positions from left to right (the Viterbi algorithm):

1. best at position 0 is 0.
2. At each position, find every piece that starts there. A trie finds them in one pass over the bytes.
3. For each piece, add its value to best at its start. When the sum is higher than best at its end, keep the sum, and keep the piece as the last piece of that end position.
4. At the end of the word, follow the last pieces back to position 0.

For ␣bug, two pieces end at position 4: "g" from position 3, and "ug" from position 2. The split ␣b + ug (−7.588) beats ␣bu + g (−7.876).
A search that takes the longest piece first finds ␣bu + g. The lattice finds the best of all splits, and it looks at each edge once.

A character that is not a piece gets a very low value: the lowest value of any piece, minus 10 during training. The encoder emits the bytes of such a character.

## The training

1. The first pieces are every text of 1 to 16 characters that occurs at least twice in the words, plus every character. The count of a text adds the counts of all the words that hold it.
2. Two EM steps follow. The E step finds the expected count of each piece. The M step makes new values from those counts.
3. Prune: keep the 75% of the pieces the text needs most. Repeat steps 2 and 3 until at most 10% more pieces remain than the vocabulary size.
4. The vocabulary is the 256 bytes (and the frequent characters of more than one byte), then the most probable pieces.

The first value of a piece is the log of: (its count × its number of characters) divided by the same product summed over all pieces.
"␣hug" occurs in "␣hug" (10 times) and in "␣hugs" (5 times): 15 × 4 = 60.

### The E step

![All 8 splits of ␣pug: ␣pug alone has 84.1% of the probability; the expected count of ␣pug from this word is 4.203](../img/unigram-em.svg)

The probability of a split is the product of the probabilities of its pieces. The expected count of a piece adds, for each word, the count of the word times the probabilities of the splits that contain the piece.

The picture lists every split of one word. A long word has too many splits to list: 16 characters can make 32,768 splits.
The forward-backward algorithm does the same sum in two passes over the lattice:

- forward at a position is the sum of the probabilities of every split of the text before it.
- backward at a position is the sum of the probabilities of every split of the text after it.
- For an edge, forward at its start × its probability × backward at its end, divided by the sum for the whole word, is the probability that a split uses that edge.

The arithmetic stays in log space, so a long product of small probabilities does not become zero. Two probabilities add as log(e^a + e^b).

### The M step

The new value of a piece is ψ(count) − ψ(the sum of all counts), where ψ is the digamma function.
ψ(n) is close to log(n − ½). A piece with a small count therefore gets a lower value than log(count) would give it. Rare pieces become less probable. This is the Bayesian EM of SentencePiece.
A piece whose expected count is less than 0.5 is dropped. A character stays.

On the 5 words of the example, the first EM step goes from 31 pieces to 16, and the second step to 13: the 5 words and the 8 characters.
After that, each word is one token. With so few words, a whole word is the most probable split.

### Prune

![The number of pieces after each step, for 1,000 tokens on 90% of the Shakespeare text: 66,811 first pieces, 13,211 after EM step 1, then 75% after each prune, down to 1,100 and the vocabulary of 1,000](../img/unigram-prune.svg)

The prune step needs the loss of each piece: how much less probable the text becomes without that piece.

1. Find the best split of each word, and count how often those best splits use each piece.
2. For each piece, find the best split of the piece itself with that piece removed. That split is the second best.
3. Without the piece, its count moves to the pieces of its second-best split. The loss is the change in log probability, times the share of the words that use the piece.
4. Sort the pieces by that loss, and keep the pieces with the highest loss.

A piece that no best split uses, or whose own text has a better split than the piece itself, is removed at once.
Every character is kept, so every piece of 2 or more characters has a second-best split, and the prune step can always remove it. SentencePiece can also remove a one-character piece.

The last prune of the run in the picture keeps 1,100 of 1,191 pieces: the 65 characters and the 1,035 pieces with the highest loss.

| Piece | Second best split | Uses | Loss | Rank | Result |
|---|---|---|---|---|---|
| ␣you | ␣ + y + o + u | 2,486 | 0.1635 | 1 | keep |
| ␣the | ␣t + he | 4,890 | 0.1065 | 2 | keep |
| ␣deep | ␣de + e + p | 46 | 0.0017012 | 1,035 | keep (the last) |
| ush | us + h | 78 | 0.0017006 | 1,036 | remove (the first) |
| ␣fie | ␣f + i + e | 40 | 0.0012 | 1,126 | remove |

"␣the" is used more often than "␣you", and its loss is smaller. Without it, the split ␣t + he is still a good split. Without "␣you", the text needs four tokens.

## See also

The pieces of a word come from [Split Rules](split.md).
[BPE Training](bpe-train.md) adds tokens. This page removes them.
The trie of the encoder is also the trie of [WordPiece](wordpiece.md).
