# The Tokenizers

A tokenizer changes text into token ids, and token ids back into text. At first, the program could only do the second half for GPT-2. Later work added the encoders, more kinds of tokenizer, and their trainers.

## Before

After phase 5, Go could decode the token ids of GPT-2 into text. A prompt went in as token ids: a Python script made them with tiktoken. Only the character vocabulary of Shakespeare had an encoder in Go.

## The change

![How the tokenizers grew: Dec 11 characters and GPT-2 decode only; Dec 15 the GPT-2 encoder and five more kinds with trainers; Dec 17 SuperBPE and more split rules; Dec 18 encode on all cores and a compare; Dec 20 to 22 the same tokens, faster](../img/phases-tokenizers.svg)

| Day | What came | Checked against |
|---|---|---|
| Dec 15 | The GPT-2 encoder (see [BPE Encode](../tokenizer/bpe-encode.md)). | tiktoken: each Unicode character, 350,000 random texts, Shakespeare and the val text of OpenWebText. No differences. |
| Dec 15 | Bytes, byte BPE, SentencePiece BPE, Unigram and WordPiece, each with a trainer. | tiktoken, sentencepiece and tokenizers, on about 70,000 lines. |
| Dec 17 | SuperBPE (see [SuperBPE](../tokenizer/superbpe.md)), and the split rules of GPT-4, Qwen 2 and 3, and Qwen 3.5 (see [Split](../tokenizer/split.md)). | Simple Python loops, tiktoken and tokenizers. |
| Dec 18 | An encode command for a text of any size (see [Encode](../tokenizer/encode.md)), and a compare: a small model for each kind of tokenizer. | One worker and six workers give the same file. |
| Dec 20 to 22 | The same tokens in less time. | The tokens before the change. |

**One shape for all kinds.** Each kind has a vocabulary file, an encoder and a decoder. The model and the commands use the same calls for each kind.

**One trainer for all pair kinds.** At first, each kind that joins pairs had its own trainer. On December 21, one trainer did all of them, and both stages of SuperBPE.

## The result

- The GPT-2 encoder on one core of the Jetson, with the text of Shakespeare: 14.2 MB/s at first, 40.3 MB/s with integer tables and NEON.
- The GPT-4 rule on one core of the Jetson, with 2 MB of OpenWebText: 41.9 MB/s. tiktoken did 7.2 MB/s on the same text.
- The encode command on the Jetson: 82 MB/s with 6 workers, 15.6 MB/s with one. All of OpenWebText (39.7 GB of text) took about 25 minutes for each vocabulary.
- The compare on Shakespeare and on OpenWebText: the six kinds that make parts of words were within 1.3% of each other in bits per byte. Bytes and characters were about 10% to 15% worse.

## What we learned

- **A reference for each kind.** A check compared each new kind with a reference: the library that made it first, or simple Python loops. The check found the differences early.
- **A table is faster than a map.** Most of the later speed came from tables of integers in place of maps of strings, and from fewer heap objects.
- **Cut a long text where the result does not change.** The encode command cuts the text after an empty line. Each part then gives the same tokens as one long run.

Next: [The Checks](checks.md).
