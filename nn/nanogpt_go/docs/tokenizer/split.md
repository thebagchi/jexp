# Split Rules

Before a tokenizer encodes a text, it splits the text into pieces.
A token stays inside one piece, so the split rules decide which tokens can exist.
BPE training (see [BPE Training](bpe-train.md)) and BPE encode (see [BPE Encode](bpe-encode.md)) use the same pieces.

GPT-2, GPT-4 and Qwen write their rules as regular expressions.
A splitter can also apply the same rules as character classes: it marks each byte with its class, and a few operations on those marks give the starts of the pieces.

## Symbols

| Symbol | Meaning |
|---|---|
| piece | A part of the text that the tokenizer encodes alone. |
| class | The kind of a character: a letter, a digit, white space, or other. |
| mask | 64 bits, one bit for each byte of 64 bytes of text. Bit i is byte i. |
| start | The mask of the first bytes of the pieces. |
| ␣ | A space. |
| ↵ | A new line. |

## One text, four rules

![The text "I'M␣␣at␣12345.↵(now)␣OK" split by the rules of GPT-2, GPT-4, Qwen and SentencePiece; the pieces that GPT-2 does not have are orange](../img/split-rules.svg)

The GPT-2 rule is this expression:

```
'(?:[sdmt]|ll|ve|re)| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s
```

1. An English word end ('s, 'll, 've and others) is a piece. Only lower case letters count, so "'M" is two pieces.
2. A run of letters, a run of digits, or a run of other characters is a piece. A space before the run goes with it.
3. In a run of white space, the last space goes with the piece after it. The white space before that last space is one piece.

The GPT-4 rule, also used by Llama 3, is this expression:

```
(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+
```

It differs from the GPT-2 rule in these points:

| Point | GPT-2 | GPT-4 |
|---|---|---|
| Word ends | lower case only: "'" and "M" | upper case also: "'M" |
| The character before a word | only a space: "(" and "now" | any one character that is not a letter, a digit or a new line: "(now" |
| Numbers | any number of digits, with the space before them: "␣12345" | at most 3 digits, and no space: "␣", "123", "45" |
| New lines | pieces of their own: "." and "↵" | they go with the characters before them: ".↵" |

The Qwen 2 and Qwen 3.5 rules are the GPT-4 rule with one digit in each number piece: "1", "2", "3", "4", "5".

The SentencePiece rule is the simplest. Each ASCII white-space character starts a piece, and nothing else does. A piece is a word with the space before it, and the characters that are not letters stay in the word: "␣12345.".

### Combining marks

A combining mark is a character that changes the character before it. The accent ◌́ (U+0301) after "e" gives "é".
Only Qwen 3.5 puts combining marks in the letter class. For the other rules, a mark is in no class.
The example text is "␣cafés", where "é" is "e" plus the mark. The ◌ only shows where the mark sits. It is not in the text.

| Rule | Pieces |
|---|---|
| GPT-2 | "␣cafe", "◌́", "s" |
| GPT-4, Qwen 2 | "␣cafe", "◌́s" |
| Qwen 3.5 | "␣cafés" |

### Which tokenizer uses which rule

| Tokenizer | Split rule |
|---|---|
| Byte BPE (as GPT-2), characters, WordPiece, SuperBPE | GPT-2 |
| GPT-4 BPE | GPT-4 |
| Qwen 2 BPE | Qwen 2 |
| Qwen 3.5 BPE | Qwen 3.5 |
| SentencePiece BPE, Unigram | SentencePiece |

## Character classes

![The letter test on 8 bytes "Hi␣␣you?": c or 20, minus 61, at most 19 gives ff for a letter; AND with the bit of each lane, then three levels of pair additions give the mask 73](../img/split-classify.svg)

The first step makes 5 masks for each 64 bytes of the text:

| Mask | Bytes |
|---|---|
| letter | A to Z, a to z |
| digit | 0 to 9 |
| white space | 9 to 13 (tab to carriage return), 32 (space) |
| space | 32 only |
| high | 128 to 255: the bytes of characters that are not ASCII |

The splitter fills the tail of the text with spaces, out to 64 bytes.

A range test is one subtraction and one unsigned comparison. The byte c is a letter when (c OR 0x20) − 0x61 is at most 0x19.
Values below 0x61 wrap to large numbers, so one comparison covers both ends of the range.
The picture runs that test on every byte. A letter becomes 0xff in its byte, and any other byte becomes 0x00.

The mask needs one bit per byte. Each byte keeps its own bit (AND with 0x01, 0x02, 0x04, … 0x80), and pair additions fold the bytes into one integer. The sums have no carry, because each byte holds a different bit.
The picture does this on 8 bytes and gets the mask 73.

## The rules as bit operations

![The masks of "Hi␣␣you?!␣42": letter, digit, white space, space and other; then same, word, first, last and start; the start bits give the pieces Hi, ␣, ␣you, ?! and ␣42](../img/split-masks.svg)

With the masks, the GPT-2 rule is a few operations on 64 bits.
"x before" is the mask x moved by one byte: a shift by one bit, with the top bit taken from the mask of the previous 64 bytes.

| Mask | Operation | Meaning |
|---|---|---|
| other | not (letter or digit or white space) | the bytes with no class |
| same | (letter and letter before) or (digit and digit before) or (other and other before) | the byte continues a run |
| word | not white space, not same, not space before | a run starts here, and no space is before it |
| first | white space and not white space before | the first byte of a run of white space |
| last | white space and not white space after | the last white space: it goes with the word after it |
| start | word or first or last | the first byte of each piece |

The next 1 bit in the start mask is the end of the current piece.

The GPT-4 rule uses the same masks, with two changes:

- The first character that is not in a class starts a piece. A word after it does not start another piece, so "(now" is one piece.
- A run of digits starts a piece, and the space before it does not join that piece.

## The parts that need a scan

Some parts of the rules are rare in most texts, and they need a short scan of their own.

| Part | What the scan does |
|---|---|
| Characters that are not ASCII | For each character with a bit in the high mask, decode the character, find its class, and set the class bits of all of its bytes. |
| White space that is not ASCII | The "last" rule marks the last byte of the character. The scan moves that bit to the first byte. |
| Word ends | When a piece starts with "'", compare the text with 's, 't, 'll and the others. |
| New lines (GPT-4, Qwen) | In each run of white space that contains a new line, set the starts again. New lines after other characters stay with those characters, and a piece ends after the last new line. |
| Numbers (GPT-4, Qwen) | In each run of digits, set a start every 3 digits (GPT-4) or at each digit (Qwen). |

## See also

[BPE Training](bpe-train.md) and [BPE Encode](bpe-encode.md) use these pieces.
[WordPiece](wordpiece.md), [Unigram](unigram.md) and [SuperBPE](superbpe.md) use the same cut, or a close one.
