// Package gguf reads and writes GGUF files, the model files of ggml and llama.cpp.
//
// # The GGUF file
//
// All numbers are little-endian. The version is 3 (Open also reads version 2).
//
//	+------------------------------------------------------------------+
//	| HEADER                                                           |
//	|   uint32  magic           "GGUF" (0x46554747)                    |
//	|   uint32  version         3                                      |
//	|   uint64  tensor_count    T                                      |
//	|   uint64  kv_count        K                                      |
//	+------------------------------------------------------------------+
//	| KEYS AND VALUES (K times)                                        |
//	|   string  key             for example "general.architecture"     |
//	|   uint32  value_type      see the value types below              |
//	|   ...     value           size from value_type                   |
//	+------------------------------------------------------------------+
//	| TENSOR INFOS (T times)                                           |
//	|   string  name            for example "blk.0.attn_qkv.weight"    |
//	|   uint32  n_dims          1 to 4                                 |
//	|   uint64  ne[n_dims]      ne[0] changes fastest (row length)     |
//	|   uint32  type            ggml_type: F32, F16, Q8_0, Q4_K, ...   |
//	|   uint64  offset          from the start of TENSOR DATA,         |
//	|                           a multiple of the alignment            |
//	+------------------------------------------------------------------+
//	| PADDING                   zero bytes up to a multiple of the     |
//	|                           alignment (general.alignment, or 32)   |
//	+------------------------------------------------------------------+
//	| TENSOR DATA                                                      |
//	|   tensor 0 data  |  padding  |  tensor 1 data  |  padding  | ... |
//	+------------------------------------------------------------------+
//
// A string and an array:
//
//	string:  +---------------+----------------------------+
//	         | uint64 length | bytes (UTF-8, no 0 at end) |
//	         +---------------+----------------------------+
//
//	array:   +-------------------+--------------+---------------------+
//	         | uint32 value_type | uint64 count | count values        |
//	         +-------------------+--------------+---------------------+
//
// The value types:
//
//	 0 uint8    1 int8     2 uint16   3 int16    4 uint32   5 int32
//	 6 float32  7 bool     8 string   9 array   10 uint64  11 int64
//	12 float64
//
// # A matrix in the file
//
// A weight matrix of PyTorch with the shape (out, in) has ne = [in, out] in the file: the
// same bytes, one row of in values after the other. A quantized row is a sequence of blocks:
//
//	row of ne[0] values
//	+-----------+-----------+-----------+-----+
//	|  block 0  |  block 1  |  block 2  | ... |   ne[0] / block length blocks
//	+-----------+-----------+-----------+-----+
//
//	Q8_0 block, 32 values, 34 bytes:
//	+------------+--------------------------------+
//	| float16 d  | int8 q[32]                     |   value = q * d
//	+------------+--------------------------------+
//
//	Q4_0 block, 32 values, 18 bytes:
//	+------------+--------------------------------+
//	| float16 d  | uint8 qs[16]                   |
//	+------------+--------------------------------+
//	value j      = (low 4 bits of qs[j]  - 8) * d
//	value j + 16 = (high 4 bits of qs[j] - 8) * d
//
//	Q1_0 block, 128 values, 18 bytes:
//	+------------+--------------------------------+
//	| float16 d  | uint8 qs[16]                   |   d = mean of |x|
//	+------------+--------------------------------+
//	value j      = d if bit j%8 of qs[j/8] is 1, else -d
//
//	Q4_K block, 256 values, 144 bytes (8 sub-blocks of 32 values):
//	+------------+---------------+------------------+---------------------+
//	| float16 d  | float16 dmin  | uint8 scales[12] | uint8 qs[128]       |
//	+------------+---------------+------------------+---------------------+
//	value = d * scale[j] * q - dmin * min[j], with a 6-bit scale and min for sub-block j
//
// # The keys of a GPT-2 model
//
// llama.cpp reads a model of this package as the architecture "gpt2":
//
//	general.architecture                 "gpt2"
//	gpt2.context_length                  block_size
//	gpt2.embedding_length                n_embd
//	gpt2.feed_forward_length             4 * n_embd
//	gpt2.block_count                     n_layer
//	gpt2.attention.head_count            n_head
//	gpt2.attention.layer_norm_epsilon    1e-5
//	tokenizer.ggml.model                 "gpt2" (byte-level BPE), or "none"
//	tokenizer.ggml.pre                   "gpt-2", "llama-bpe", "qwen2" or "qwen35"
//	tokenizer.ggml.tokens                the text of each token (GPT-2 byte-to-unicode form)
//	tokenizer.ggml.token_type            1 normal, 3 control, 5 unused
//	tokenizer.ggml.merges                "left right" for each pair, lowest rank first
//	nanogpt_go.vocab                     the vocabulary file of nanogpt_go (uint8 array)
//
// And the tensors (C = n_embd, V = vocab_size, T = block_size, L = layer number):
//
//	token_embd.weight          [C, V]      wte (also the output layer)
//	position_embd.weight       [C, T]      wpe
//	blk.L.attn_norm.weight     [C]         ln_1        (and .bias)
//	blk.L.attn_qkv.weight      [C, 3C]     attn.c_attn (and .bias [3C])
//	blk.L.attn_output.weight   [C, C]      attn.c_proj (and .bias [C])
//	blk.L.ffn_norm.weight      [C]         ln_2        (and .bias)
//	blk.L.ffn_up.weight        [C, 4C]     mlp.c_fc    (and .bias [4C])
//	blk.L.ffn_down.weight      [4C, C]     mlp.c_proj  (and .bias [C])
//	output_norm.weight         [C]         ln_f        (and .bias)
package gguf
