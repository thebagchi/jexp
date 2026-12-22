# GGUF Files

GGUF is the model file of ggml and llama.cpp.
One file holds the settings, the tokenizer and the weights.

![The parts of a GGUF file: the header, the keys and values, the tensor infos, the padding and the tensor data, with their fields; how a string and an array are stored; the value types; and the sizes of a matrix](../img/gguf-layout.svg)

## Symbols

| Symbol | Meaning |
|---|---|
| key | A name with a value, for example general.architecture = gpt2. |
| tensor | A named array of numbers, for example the weights of one layer. |
| tensor info | The name, the sizes, the type and the offset of one tensor. |
| offset | Where the data of a tensor starts, measured from the start of the tensor data. |
| alignment | The data of each tensor starts at a multiple of this many bytes. The value is 32 when the file does not set it. |

## The parts

1. Header: the magic "GGUF", the version (3), the number of tensors T and the number of keys K.
2. Keys and values, K of them: the settings of the model and of the tokenizer. Each value has a type: a number, a bool, a string, or an array of values.
3. Tensor infos, T of them: the list of the tensors. The data is not in this list.
4. Padding: zero bytes, so that the tensor data starts at a multiple of the alignment.
5. Tensor data: the bytes of every tensor, each at its offset.

A reader can take the header, the keys and the tensor infos first, and read the bytes of a tensor only when it needs that tensor.

## A small file, byte by byte

![All 160 bytes of a small GGUF file as a hex dump: the header in blue, the key general.architecture = gpt2 in orange, the tensor info of output.weight in green, the padding in grey, and 8 float32 values in red](../img/gguf-bytes.svg)

The file has one key and one tensor of 2 rows and 4 columns.

| Bytes | Hexadecimal | Meaning |
|---|---|---|
| 0 to 3 | 47 47 55 46 | the magic: the text "GGUF" |
| 4 to 7 | 03 00 00 00 | the version: 3 |
| 8 to 15 | 01 00 … 00 | 1 tensor |
| 16 to 23 | 01 00 … 00 | 1 key |
| 24 to 31 | 14 00 … 00 | the length of the key: 20 bytes |
| 32 to 51 | 67 65 6e … | the key: "general.architecture" |
| 52 to 55 | 08 00 00 00 | the value type: 8, a string |
| 56 to 63 | 04 00 … 00 | the length of the value: 4 bytes |
| 64 to 67 | 67 70 74 32 | the value: "gpt2" |
| 68 to 75 | 0d 00 … 00 | the length of the name: 13 bytes |
| 76 to 88 | 6f 75 74 … | the name: "output.weight" |
| 89 to 92 | 02 00 00 00 | 2 sizes |
| 93 to 108 | 04 00 … 02 00 … | the sizes: 4 (the row length), then 2 (the rows) |
| 109 to 112 | 00 00 00 00 | the type: 0, F32 |
| 113 to 120 | 00 00 … 00 | the offset: 0 |
| 121 to 127 | 00 … 00 | padding: the data starts at 128, a multiple of 32 |
| 128 to 159 | 00 00 00 3f … | 8 float32 values; 00 00 00 3f is 0.5 |

## A GPT-2 model in the file

The keys name the architecture ("gpt2"), the context length, the width, the number of blocks and of heads, the epsilon of the layer normalization, and the tokenizer: the tokens, their types and the merge rules.
The tensor names are the names llama.cpp uses for GPT-2.
A matrix stored by PyTorch with shape (out, in) has the sizes [in, out] in the file: the row length first. The bytes are the same.
A quantized matrix is a sequence of blocks along each row (see [Quantized Weights](quant.md)). In the file, the scale of each block is a float16 at the start of the block.

A reader can treat the types like this:

| Types | What the reader can do |
|---|---|
| F32, F16, BF16 | Turn the values into float32. |
| Q8, Q4, Q1 | Keep the blocks packed, and multiply with them directly. |
| The other quantized types, for example the K types | Expand the blocks into Q8. |

## See also

The bytes of a quantized matrix are in [Quantized Weights](quant.md).
[Writing Text](generate.md) draws tokens from a model loaded out of this file.
