# Encode a Long Text

The encoder cuts a long text into parts. Each worker encodes a part on its own, and the writer puts the token ids in the order of the text.
The text can be larger than memory: only a few parts are resident at one time.
For the encoding of one piece, see [BPE Encode](bpe-encode.md).

## Symbols

| Symbol | Meaning |
|---|---|
| part | A stretch of the text that one worker encodes alone. A usual part is a few megabytes. The picture uses 1,024 bytes, so the cuts are easy to see. |
| cut | The end of a part. |
| carry | The bytes after the cut. They become the start of the next part. |
| worker | One of the encoders. One worker per CPU is a usual choice. |
| token file | The token ids, 2 bytes each, low byte first. A vocabulary in this layout has at most 65,536 tokens. |
| ↵ | A new line. |
| ␣ | A space. |

## The cut

![The first 4 parts of the Shakespeare text with parts of 1,024 bytes: each part is cut after its last empty line, and the rest goes to the next part](../img/encode-cut.svg)

The reader takes a part-sized stretch of new bytes, after the carry from the previous part. It then places the cut inside the carry and the new bytes:

1. After the last empty line (↵↵), the usual end of a document.
2. If there is no empty line, after the last new line.
3. If there is no new line, before the start of the last character. A character of more than one byte stays in one part.

The bytes after the cut are the carry of the next part. At the end of the input, the last part takes every byte that remains.

In the picture the parts are 1,024 bytes and the vocabulary is GPT-2. Part 2 has only 646 bytes, because its last empty line is well before the end of the bytes that were read. The other 395 bytes go to part 3.

## What a cut changes

![The tokens of "revenge.↵↵Second" and of "Before␣we␣proceed" in one part and in two parts: a cut after the empty line changes only the empty line; a cut in a word changes the word](../img/encode-safe.svg)

A worker encodes a part with no knowledge of the text after it, so a cut can change the tokens beside it. With the GPT-2 vocabulary:

- A cut inside a word changes the word. "␣proceed" (1 token) becomes "␣pro" and "ceed" (2 tokens).
- A cut after an empty line changes only the empty line. At the end of a part, ↵↵ is one token (628). In the full text, the GPT-2 split rules give two tokens ↵ (198, 198). The words stay the same.

The tokens always decode to the same text. On the full Shakespeare text with the GPT-2 vocabulary, the cuts give these counts:

| Part size | Parts | Tokens | Tokens of one encode of the full text |
|---|---|---|---|
| 1,024 bytes | 1,090 | 336,969 | 338,025 |
| 64 KiB | 18 | 338,008 | 338,025 |

Every difference is at a cut.
With parts of 1,024 bytes, 1,056 of the 1,089 cuts fall after an empty line, and each of those writes the token ↵↵ in place of two tokens ↵ (1,056 tokens fewer). The other 33 cuts fall after one new line, and they change no token.
With parts of 64 KiB, all 17 cuts fall after an empty line.
A larger part has fewer cuts. With parts of a few megabytes, each part has at most one empty-line change.

The encoder keeps these cuts on purpose. A cut that always gives the tokens of one encode depends on the split rules of each vocabulary: the GPT-4 rules join a punctuation mark and the new lines after it, and a SuperBPE token can contain more than one word. With the usual part of 4 MiB (about one million tokens), the cuts change about one token in a million.

## Workers, still in order

![9 parts and 3 workers: part i goes to worker i mod 3; the writer takes part 0 from worker 0, part 1 from worker 1, and so on; the token file has the parts in order](../img/encode-workers.svg)

Three stages run at the same time:

1. The reader cuts the text and gives part i to worker i mod n.
2. Each worker encodes its parts one at a time, in the order it receives them.
3. The writer takes part 0 from worker 0, part 1 from worker 1, and so on, and writes those token ids.

Worker w receives parts w, w + n, w + 2n, …, so its results are already in text order. The writer takes part 0 from worker 0, part 1 from worker 1, and so on.

Each worker holds only a few parts: one waiting to be encoded, one being encoded, and one waiting to be written. The reader holds one more. When a worker is slow, the reader and the writer wait for it.

When a part fails, the failure takes the place of that part. The writer stops at the first failure, and the other workers stop.

## See also

The encoding of one piece is in [BPE Encode](bpe-encode.md).
The file these parts fill has the form in [The Data Files](../training/data.md).
