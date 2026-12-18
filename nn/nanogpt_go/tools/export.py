# Export tool for nanogpt_go. It uses model.py of nanoGPT (../../nanogpt).
#
#   check  : make a small random nanoGPT model, run it in PyTorch and save the results,
#            so that "nanogpt_go check" can compare the Go model with PyTorch
#   weights: change a nanoGPT ckpt.pt (or the OpenAI GPT-2 weights) into a nanogpt_go model file
#   vocab  : write the vocabulary of a character data set (meta.pkl), of GPT-2 or GPT-4
#            (tiktoken), or of Llama 3 or Qwen (tokenizer.json)
#   encode : write the GPT-2 token ids of a text (tiktoken), to compare with the Go encoder
#   text   : write the first documents of a GPT-2 data set (for example openwebtext) as text,
#            to train other tokenizers on it
#   greedy : write the greedy continuation (top_k=1) of PyTorch, in the format of sample.py
#
# --gpt2 NAME (gpt2, gpt2-medium, gpt2-large, gpt2-xl) in place of --ckpt loads the OpenAI
# weights with GPT.from_pretrained of model.py (Hugging Face transformers; the data set
# is openwebtext).
#
# Examples:
#   python tools/export.py check --bias 1 --out checks/check_bias.json
#   python tools/export.py weights --ckpt ../nanogpt/out-shakespeare-char/ckpt.pt --out out-shakespeare-char/ckpt.bin
#   python tools/export.py vocab --dataset shakespeare_char
#   python tools/export.py vocab --gpt2
#   python tools/export.py text --dataset openwebtext --max_bytes 100000000 --out ../nanogpt/data/owt_text/input.txt
#   python tools/export.py text --dataset openwebtext --split val --max_bytes 0 --out ../nanogpt/data/owt_text/val.txt
#   python tools/export.py vocab --tokenizer qwen3/tokenizer.json --out vocab/qwen3.bin
#   python tools/export.py greedy --ckpt ../nanogpt/out-shakespeare-char/ckpt.pt --max_new_tokens 500
#   python tools/export.py weights --gpt2 gpt2 --out out-gpt2/ckpt.bin
import argparse
import contextlib
import json
import os
import pickle
import struct
import sys

import numpy as np
import torch

HERE    = os.path.dirname(os.path.abspath(__file__))
NANOGPT = os.path.normpath(os.path.join(HERE, "..", "..", "nanogpt"))
sys.path.insert(0, NANOGPT)
from model import GPT, GPTConfig  # noqa: E402

MODEL_MAGIC   = 20261211
VOCAB_MAGIC   = 20261212
FILE_VERSION  = 1
CHECK_VERSION = 2
CHECK_FORMAT  = "nanogpt_go check"
VOCAB_CHARS   = 0
VOCAB_BYTES   = 1
VOCAB_GPT4    = 6
VOCAB_QWEN2   = 7
VOCAB_QWEN35  = 8
DATASET_LEN   = 64
TEXT_PART     = 1 << 22
TEXT_PROGRESS = 500_000

# a part of the split pattern in tokenizer.json that only one kind has
SPLIT_KINDS = {
    r"\p{L}+|\p{N}{1,3}| ?[^\s\p{L}\p{N}]+":        VOCAB_GPT4,
    r"\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+":             VOCAB_QWEN2,
    r"[\p{L}\p{M}]+|\p{N}| ?[^\s\p{L}\p{M}\p{N}]+": VOCAB_QWEN35,
}

# the Go tensors in Go order, with the nanoGPT state_dict name of each; "{}" is the layer number
TENSORS = [
    ("wte",                "transformer.wte.weight"),
    ("wpe",                "transformer.wpe.weight"),
    ("ln_1.weight",        "transformer.h.{}.ln_1.weight"),
    ("ln_1.bias",          "transformer.h.{}.ln_1.bias"),
    ("attn.c_attn.weight", "transformer.h.{}.attn.c_attn.weight"),
    ("attn.c_attn.bias",   "transformer.h.{}.attn.c_attn.bias"),
    ("attn.c_proj.weight", "transformer.h.{}.attn.c_proj.weight"),
    ("attn.c_proj.bias",   "transformer.h.{}.attn.c_proj.bias"),
    ("ln_2.weight",        "transformer.h.{}.ln_2.weight"),
    ("ln_2.bias",          "transformer.h.{}.ln_2.bias"),
    ("mlp.c_fc.weight",    "transformer.h.{}.mlp.c_fc.weight"),
    ("mlp.c_fc.bias",      "transformer.h.{}.mlp.c_fc.bias"),
    ("mlp.c_proj.weight",  "transformer.h.{}.mlp.c_proj.weight"),
    ("mlp.c_proj.bias",    "transformer.h.{}.mlp.c_proj.bias"),
    ("ln_f.weight",        "transformer.ln_f.weight"),
    ("ln_f.bias",          "transformer.ln_f.bias"),
]


# the tensors of a model (or their gradients) as {Go name: float32 array}, in the Go order; the
# array of a layer tensor has all layers: (n_layer, ...). A tensor that is not in values (a bias
# when bias=False) is left out, as in the Go layout
def go_tensors(values, n_layer):
    tensors = {}
    for name, key in TENSORS:
        if "{}" in key:
            keys = [key.format(layer) for layer in range(n_layer)]
        else:
            keys = [key]
        if keys[0] not in values:
            continue
        layers        = [values[k].detach().float().cpu().numpy() for k in keys]
        tensors[name] = np.stack(layers) if "{}" in key else layers[0]
    return tensors


# put the tensors of a model into one flat float32 array, in the Go order
def flatten(values, n_layer):
    tensors = go_tensors(values, n_layer)
    return np.concatenate([t.ravel() for t in tensors.values()]).astype("<f4")


# write a numpy array to a file as little-endian bytes
def write_array(f, array, dtype):
    f.write(np.ascontiguousarray(array, dtype=dtype).tobytes())


# an array as a flat JSON list, with one row (the last dimension) on each line; str() of a
# float32 is the shortest text that gives the same float32 again
def json_rows(array, indent):
    array = np.asarray(array)
    rows  = array.reshape(-1, array.shape[-1])
    pad   = " " * indent
    lines = [f"{pad}  " + ", ".join(str(v) for v in row) for row in rows]
    return "[\n" + ",\n".join(lines) + f"\n{pad}]"


# tensors as a JSON object {name: flat list}
def json_tensors(tensors):
    items = [f'    "{name}": {json_rows(t, 4)}' for name, t in tensors.items()]
    return "{\n" + ",\n".join(items) + "\n  }"


# make a small random nanoGPT model, run one forward and backward pass and some AdamW steps, and save it all
def cmd_check(args):
    torch.manual_seed(args.seed)
    cfg = GPTConfig(
        block_size = args.block_size,
        vocab_size = args.vocab_size,
        n_layer    = args.n_layer,
        n_head     = args.n_head,
        n_embd     = args.n_embd,
        dropout    = 0.0,
        bias       = bool(args.bias),
    )
    model = GPT(cfg)
    model.train()
    B, T = args.batch_size, args.seq_len
    x = torch.randint(cfg.vocab_size, (B, T))
    y = torch.randint(cfg.vocab_size, (B, T))
    # a copy of the start values, because the AdamW steps change the parameters
    params = {name: t.copy() for name, t in go_tensors(model.state_dict(), cfg.n_layer).items()}

    # one forward pass and one backward pass
    logits, loss = model(x, y)
    loss.backward()
    grads = go_tensors({name: p.grad for name, p in model.named_parameters()}, cfg.n_layer)
    grads = {name: t.copy() for name, t in grads.items()}
    logits = logits.detach().numpy()
    loss = loss.item()

    # AdamW steps with gradient clip, from the same start values
    optimizer = model.configure_optimizers(args.weight_decay, args.learning_rate, (args.beta1, args.beta2), "cpu")
    losses, norms = [], []
    for _ in range(args.steps):
        optimizer.zero_grad(set_to_none=True)
        _, step_loss = model(x, y)
        step_loss.backward()
        norm = torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
        optimizer.step()
        losses.append(step_loss.item())
        norms.append(norm.item())

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    items = {
        "format":        json.dumps(CHECK_FORMAT),
        "version":       json.dumps(CHECK_VERSION),
        "block_size":    json.dumps(cfg.block_size),
        "vocab_size":    json.dumps(cfg.vocab_size),
        "n_layer":       json.dumps(cfg.n_layer),
        "n_head":        json.dumps(cfg.n_head),
        "n_embd":        json.dumps(cfg.n_embd),
        "bias":          json.dumps(cfg.bias),
        "batch_size":    json.dumps(B),
        "seq_len":       json.dumps(T),
        "learning_rate": json.dumps(args.learning_rate),
        "weight_decay":  json.dumps(args.weight_decay),
        "beta1":         json.dumps(args.beta1),
        "beta2":         json.dumps(args.beta2),
        "grad_clip":     json.dumps(args.grad_clip),
        "loss":          str(np.float32(loss)),
        "adamw_losses":  json_rows(np.array(losses, dtype=np.float32), 2),
        "adamw_norms":   json_rows(np.array(norms, dtype=np.float32), 2),
        "x":             json_rows(x.numpy(), 2),
        "y":             json_rows(y.numpy(), 2),
        "logits":        json_rows(logits, 2),
        "params":        json_tensors(params),
        "grads":         json_tensors(grads),
    }
    with open(args.out, "w") as f:
        f.write("{\n" + ",\n".join(f'  "{key}": {value}' for key, value in items.items()) + "\n}\n")
    count = sum(t.size for t in params.values())
    print(f"wrote {args.out}: {count:,} parameters, B={B}, T={T}, loss {loss:.6f}, {args.steps} AdamW steps")


# read a nanoGPT checkpoint; remove the "_orig_mod." prefix of a model from torch.compile
def load_ckpt(path):
    ckpt   = torch.load(path, map_location="cpu", weights_only=False)
    prefix = "_orig_mod."
    state  = {
        (k[len(prefix):] if k.startswith(prefix) else k): v
        for k, v in ckpt["model"].items()
    }
    return ckpt, state


# make the PyTorch model of a checkpoint, in eval mode
def ckpt_model(ckpt, state):
    model = GPT(GPTConfig(**ckpt["model_args"]))
    model.load_state_dict(state)
    model.eval()
    return model


# the name of the data set of a checkpoint, from the config of train.py
def ckpt_dataset(ckpt):
    return ckpt.get("config", {}).get("dataset", "")


# the model of --ckpt or --gpt2, in eval mode, with its model_args, data set name,
# iter_num and best_val_loss; GPT() prints to stdout, so its text goes to stderr
def source_model(args):
    if bool(args.ckpt) == bool(args.gpt2):
        sys.exit("give --ckpt PATH or --gpt2 NAME")
    with contextlib.redirect_stdout(sys.stderr):
        if args.gpt2:
            model = GPT.from_pretrained(args.gpt2, {"dropout": 0.0})
            model.eval()
            c     = model.config
            margs = {
                "block_size": c.block_size,
                "vocab_size": c.vocab_size,
                "n_layer":    c.n_layer,
                "n_head":     c.n_head,
                "n_embd":     c.n_embd,
                "bias":       c.bias,
            }
            return model, margs, "openwebtext", 0, 0.0
        ckpt, state = load_ckpt(args.ckpt)
        model       = ckpt_model(ckpt, state)
    best = ckpt.get("best_val_loss", 0.0)
    best = float(best.item() if torch.is_tensor(best) else best)
    return model, ckpt["model_args"], ckpt_dataset(ckpt), ckpt.get("iter_num", 0), best


# write a nanoGPT checkpoint or the GPT-2 weights as a nanogpt_go model file: header, then
# the parameters in Go order
def cmd_weights(args):
    model, margs, name, iter_num, best = source_model(args)
    params                             = flatten(model.state_dict(), margs["n_layer"])
    dataset                            = name.encode()
    if len(dataset) > DATASET_LEN:
        sys.exit(f"dataset name is too long: {dataset!r}")
    header = struct.pack(
        "<11if64s144x",
        MODEL_MAGIC,
        FILE_VERSION,
        margs["block_size"],
        margs["vocab_size"],
        margs["n_layer"],
        margs["n_head"],
        margs["n_embd"],
        int(margs["bias"]),
        0,
        iter_num,
        0,
        best,
        dataset,
    )
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "wb") as f:
        f.write(header)
        write_array(f, params, "<f4")
    print(f"wrote {args.out}: {params.size:,} parameters, dataset {name!r}, "
          f"iter {iter_num}, best val loss {best:.4f}")


# a list of tokens from a dict of id and bytes; an id with no token gives an empty token
def token_list(table):
    return [table.get(i, b"") for i in range(max(table) + 1)]


# the tokens of a tiktoken encoding as bytes
def tiktoken_tokens(name):
    import tiktoken
    enc   = tiktoken.get_encoding(name)
    table = {i: tok for tok, i in enc._mergeable_ranks.items()}
    table.update({i: tok.encode() for tok, i in enc._special_tokens.items()})
    return token_list(table)


# the byte of each character in a byte-level tokenizer.json (bytes_to_unicode of GPT-2)
def byte_chars():
    same  = [*range(33, 127), *range(161, 173), *range(174, 256)]
    other = [b for b in range(256) if b not in same]
    table = {chr(b): b for b in same}
    table.update({chr(256 + i): b for i, b in enumerate(other)})
    return table


# the kind and the tokens of a Hugging Face tokenizer.json; the split pattern gives the kind
def json_tokens(path):
    with open(path, encoding="utf-8") as f:
        data = json.load(f)
    pattern = json.dumps(data["pre_tokenizer"])
    kinds   = [kind for text, kind in SPLIT_KINDS.items() if json.dumps(text)[1:-1] in pattern]
    if data["model"]["type"] != "BPE" or len(kinds) != 1:
        sys.exit(f"{path}: not a BPE with a split pattern of Llama 3 or Qwen")
    chars = byte_chars()
    table = {i: bytes(chars[c] for c in tok) for tok, i in data["model"]["vocab"].items()}
    table.update({t["id"]: t["content"].encode() for t in data["added_tokens"]})
    return kinds[0], token_list(table)


# the kind and the tokens of a vocabulary as bytes: from tiktoken, from a tokenizer.json, or
# from meta.pkl of a data set
def vocab_tokens(args):
    if args.gpt2:
        return VOCAB_BYTES, tiktoken_tokens("gpt2")
    if args.gpt4:
        return VOCAB_GPT4, tiktoken_tokens("cl100k_base")
    if args.tokenizer:
        return json_tokens(args.tokenizer)
    with open(os.path.join(NANOGPT, "data", args.dataset, "meta.pkl"), "rb") as f:
        meta = pickle.load(f)
    itos = meta["itos"]
    return VOCAB_CHARS, [itos[i].encode() for i in range(meta["vocab_size"])]


# write a vocabulary file: header, then the length and the bytes of each token
def cmd_vocab(args):
    if sum(map(bool, (args.gpt2, args.gpt4, args.dataset, args.tokenizer))) != 1:
        sys.exit("give one of --dataset NAME, --gpt2, --gpt4 and --tokenizer FILE")
    if args.tokenizer and not args.out:
        sys.exit("--tokenizer needs --out FILE")
    kind, tokens = vocab_tokens(args)
    name         = "gpt2" if args.gpt2 else "gpt4" if args.gpt4 else args.dataset
    out          = args.out or os.path.join("vocab", name + ".bin")
    os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
    with open(out, "wb") as f:
        f.write(struct.pack("<4i", VOCAB_MAGIC, FILE_VERSION, kind, len(tokens)))
        for tok in tokens:
            f.write(struct.pack("<H", len(tok)))
            f.write(tok)
    print(f"wrote {out}: {len(tokens):,} tokens")


# write the GPT-2 token ids of a text, separated by commas
def cmd_encode(args):
    import tiktoken
    enc = tiktoken.get_encoding("gpt2")
    print(",".join(str(i) for i in enc.encode(args.text, allowed_special={"<|endoftext|>"})))


# give the GPT-2 token ids of each document of a token file, one document after the other;
# the file can be larger than the memory, so the function reads it in parts
def documents(ids, end_token):
    start = 0
    size  = TEXT_PART
    while start < len(ids):
        part = np.asarray(ids[start:start + size])
        ends = np.flatnonzero(part == end_token)
        if len(ends) == 0 and start + size < len(ids):
            size *= 2  # a document that is longer than the part
            continue
        if len(ends) == 0:
            yield part.tolist()
            return
        for i, end in enumerate(ends):
            first = 0 if i == 0 else ends[i - 1] + 1
            yield part[first:end].tolist()
        start += int(ends[-1]) + 1


# write the first documents of the GPT-2 tokens of a data set as text, at most max_bytes bytes
# (0: all documents); an empty line separates two documents, and the text has only complete
# documents; --out - writes the text to the standard output, and the progress to stderr
def cmd_text(args):
    import tiktoken
    enc  = tiktoken.get_encoding("gpt2")
    ids  = np.memmap(os.path.join(NANOGPT, "data", args.dataset, f"{args.split}.bin"), dtype=np.uint16, mode="r")
    size = 0
    docs = 0
    log  = sys.stderr if args.out == "-" else sys.stdout
    with open(sys.stdout.fileno() if args.out == "-" else args.out, "wb", closefd=args.out != "-") as f:
        for doc in documents(ids, enc.eot_token):
            raw = enc.decode(doc).encode()
            if args.max_bytes and size + len(raw) + 2 > args.max_bytes:
                break
            if docs > 0:
                f.write(b"\n\n")
                size += 2
            f.write(raw)
            size += len(raw)
            docs += 1
            if docs % TEXT_PROGRESS == 0:
                print(f"{docs:,} documents, {size:,} bytes", file=log, flush=True)
    print(f"wrote {args.out}: {docs:,} documents, {size:,} bytes", file=log)


# the encode and decode functions of sample.py for a data set
def codec(dataset):
    meta_path = os.path.join(NANOGPT, "data", dataset, "meta.pkl")
    if dataset and os.path.exists(meta_path):
        with open(meta_path, "rb") as f:
            meta = pickle.load(f)
        stoi, itos = meta["stoi"], meta["itos"]
        return (lambda s: [stoi[c] for c in s]), (lambda ids: "".join(itos[i] for i in ids))
    import tiktoken
    enc = tiktoken.get_encoding("gpt2")
    return (lambda s: enc.encode(s, allowed_special={"<|endoftext|>"})), enc.decode


# write the greedy continuation of PyTorch (float32, CPU), as sample.py prints it
def cmd_greedy(args):
    if args.threads:
        torch.set_num_threads(args.threads)
    model, _, dataset, _, _ = source_model(args)
    encode, decode          = codec(dataset)
    ids            = [int(i) for i in args.start_ids.split(",")] if args.start_ids else encode(args.start)
    x              = torch.tensor(ids, dtype=torch.long)[None, ...]
    with torch.no_grad():
        y = model.generate(x, args.max_new_tokens, temperature=1.0, top_k=1)
    sys.stdout.write(decode(y[0].tolist()) + "\n---------------\n")


# read the command line
def parse_args():
    parser = argparse.ArgumentParser(description="export tool for nanogpt_go")
    sub = parser.add_subparsers(dest="command", required=True)

    check = sub.add_parser("check", help="write a PyTorch reference file for 'nanogpt_go check'")
    check.add_argument("--out", default="checks/check.json")
    check.add_argument("--seed", type=int, default=1337)
    check.add_argument("--bias", type=int, default=1)
    check.add_argument("--block_size", type=int, default=64)
    check.add_argument("--vocab_size", type=int, default=97)
    check.add_argument("--n_layer", type=int, default=2)
    check.add_argument("--n_head", type=int, default=4)
    check.add_argument("--n_embd", type=int, default=48)
    check.add_argument("--batch_size", type=int, default=3)
    check.add_argument("--seq_len", type=int, default=29)
    check.add_argument("--steps", type=int, default=5)
    check.add_argument("--learning_rate", type=float, default=3e-3)
    check.add_argument("--weight_decay", type=float, default=0.1)
    check.add_argument("--beta1", type=float, default=0.9)
    check.add_argument("--beta2", type=float, default=0.95)
    check.add_argument("--grad_clip", type=float, default=1.0)
    check.set_defaults(func=cmd_check)

    weights = sub.add_parser("weights", help="change a nanoGPT ckpt.pt into a nanogpt_go model file")
    weights.add_argument("--ckpt", default="")
    weights.add_argument("--gpt2", default="", help="gpt2, gpt2-medium, gpt2-large or gpt2-xl")
    weights.add_argument("--out", required=True)
    weights.set_defaults(func=cmd_weights)

    vocab = sub.add_parser("vocab", help="write a vocabulary file")
    vocab.add_argument("--dataset", default="")
    vocab.add_argument("--gpt2", action="store_true")
    vocab.add_argument("--gpt4", action="store_true", help="cl100k_base of tiktoken")
    vocab.add_argument("--tokenizer", default="", help="tokenizer.json of Llama 3, Qwen 2, 3 or 3.5")
    vocab.add_argument("--out", default="")
    vocab.set_defaults(func=cmd_vocab)

    encode = sub.add_parser("encode", help="write the GPT-2 token ids of a text")
    encode.add_argument("text")
    encode.set_defaults(func=cmd_encode)

    text = sub.add_parser("text", help="write the first documents of a GPT-2 data set as text")
    text.add_argument("--dataset", default="openwebtext")
    text.add_argument("--split", default="train", choices=["train", "val"])
    text.add_argument("--max_bytes", type=int, default=100_000_000, help="0: all documents")
    text.add_argument("--out", required=True)
    text.set_defaults(func=cmd_text)

    greedy = sub.add_parser("greedy", help="write the PyTorch greedy continuation of a checkpoint")
    greedy.add_argument("--ckpt", default="")
    greedy.add_argument("--gpt2", default="", help="gpt2, gpt2-medium, gpt2-large or gpt2-xl")
    greedy.add_argument("--start", default="\n")
    greedy.add_argument("--start_ids", default="")
    greedy.add_argument("--max_new_tokens", type=int, default=500)
    greedy.add_argument("--threads", type=int, default=0)
    greedy.set_defaults(func=cmd_greedy)
    return parser.parse_args()


# run the selected command
def main():
    args = parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
