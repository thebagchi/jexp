# Writes gguf/internal/testdata/ref.gguf with gguf-py, the Python package of llama.cpp.
# The file has keys of each value type, raw blocks of each tensor type with their values
# from gguf-py, and the quantization of gguf-py for the types that nanogpt_go writes.
#
# python tools/gguf_testdata.py --gguf_py ../llama.cpp/gguf-py

import argparse
import sys

import numpy as np

OUT        = "gguf/internal/testdata/ref.gguf"
BLOCKS     = 4
SEED       = 1
SRC_SHAPE  = (2, 128)

# The byte offsets of the float16 fields (d, dmin or m) in a block of each type.
HALF_FIELDS = {
    "Q4_0": [0],
    "Q4_1": [0, 2],
    "Q5_0": [0],
    "Q5_1": [0, 2],
    "Q8_0": [0],
    "Q2_K": [80, 82],
    "Q3_K": [108],
    "Q4_K": [0, 2],
    "Q5_K": [0, 2],
    "Q6_K": [208],
    "Q1_0": [0],
}

# The types that nanogpt_go writes, other than F32.
WRITE_TYPES = [
    "F16",
    "Q8_0",
    "Q4_0",
    "Q1_0",
]


# Reads the command line.
def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--gguf_py", required=True, help="the folder gguf-py of llama.cpp")
    p.add_argument("--out", default=OUT)
    return p.parse_args()


# Gives random blocks of a quantized type, with float16 fields of a normal size.
def random_blocks(rng, gguf, name):
    qtype           = gguf.GGMLQuantizationType[name]
    block_len, size = gguf.GGML_QUANT_SIZES[qtype]
    raw             = rng.integers(0, 256, size=(BLOCKS, size), dtype=np.uint8)
    for at in HALF_FIELDS[name]:
        half                = rng.normal(0, 0.05, size=BLOCKS).astype(np.float16)
        raw[:, at:at + 2]   = half.view(np.uint8).reshape(BLOCKS, 2)
    return qtype, raw.reshape(1, -1), BLOCKS * block_len


# Adds a key of each value type.
def add_keys(w):
    w.add_string("test.string", "GGUF ä")
    w.add_uint8("test.uint8", 200)
    w.add_int8("test.int8", -100)
    w.add_uint16("test.uint16", 60000)
    w.add_int16("test.int16", -30000)
    w.add_uint32("test.uint32", 4000000000)
    w.add_int32("test.int32", -2000000000)
    w.add_float32("test.float32", 1.5)
    w.add_uint64("test.uint64", 1 << 40)
    w.add_int64("test.int64", -(1 << 40))
    w.add_float64("test.float64", 0.1)
    w.add_bool("test.bool", True)
    w.add_array("test.strings", ["a", "bc", ""])
    w.add_array("test.int32s", [1, -2, 3])
    w.add_array("test.float32s", [0.5, 1.5])


# Adds raw blocks of each type and their values.
def add_blocks(w, rng, gguf):
    for name in HALF_FIELDS:
        qtype, raw, n = random_blocks(rng, gguf, name)
        values        = gguf.quants.dequantize(raw, qtype).reshape(n)
        w.add_tensor(f"blocks.{name}", raw, raw_dtype=qtype)
        w.add_tensor(f"blocks.{name}.f32", values.astype(np.float32))
    bf16 = rng.normal(0, 1, size=64).astype(np.float32)
    bf   = gguf.quants.quantize(bf16, gguf.GGMLQuantizationType.BF16)
    w.add_tensor("blocks.BF16", bf, raw_dtype=gguf.GGMLQuantizationType.BF16)
    w.add_tensor("blocks.BF16.f32", gguf.quants.dequantize(bf, gguf.GGMLQuantizationType.BF16))


# Adds random values and their quantization by gguf-py for the types that nanogpt_go writes.
def add_quants(w, rng, gguf):
    src = rng.normal(0, 1, size=SRC_SHAPE).astype(np.float32)
    src[0, :32] *= 1e-6  # small values: subnormal float16 scales
    src[1, 5] = 0
    w.add_tensor("quant.src", src)
    for name in WRITE_TYPES:
        qtype = gguf.GGMLQuantizationType[name]
        raw   = gguf.quants.quantize(src, qtype)
        w.add_tensor(f"quant.{name}", raw, raw_dtype=qtype)


# Writes the file.
def main():
    args = parse_args()
    sys.path.insert(0, args.gguf_py)
    import gguf
    rng = np.random.default_rng(SEED)
    w   = gguf.GGUFWriter(args.out, "test")
    add_keys(w)
    add_blocks(w, rng, gguf)
    add_quants(w, rng, gguf)
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
