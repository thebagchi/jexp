# Writes the test files of the weights command: small nanoGPT checkpoints (ckpt.pt), saved as
# train.py saves them (model, optimizer, model_args, iter_num, best_val_loss, config), and for
# each the model file of "tools/export.py weights --ckpt". The Go test reads each checkpoint
# and compares its model file with the one of export.py, byte for byte.
#
# The checkpoints:
#   bias  : biases, the "_orig_mod." prefix of torch.compile, best_val_loss as a tensor
#   nobias: no biases, no prefix, best_val_loss as a float
#   half  : the model in float16 (HalfStorage), best_val_loss as a tensor
#
# python tools/ckpt_testdata.py            (from the nanogpt_go folder, with torch)

import argparse
import os
import sys

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import export  # noqa: E402

OUT    = "weights/internal/testdata"
SEED   = 1337
ITERS  = 7
CASES  = {
    "bias": {
        "bias":    True,
        "prefix":  "_orig_mod.",
        "best":    torch.tensor(1.2345),
        "dtype":   torch.float32,
        "dataset": "shakespeare_char",
    },
    "nobias": {
        "bias":    False,
        "prefix":  "",
        "best":    2.5,
        "dtype":   torch.float32,
        "dataset": "owt",
    },
    "half": {
        "bias":    True,
        "prefix":  "",
        "best":    torch.tensor(3.25),
        "dtype":   torch.float16,
        "dataset": "shakespeare",
    },
}
SIZE   = {
    "n_layer":    2,
    "n_head":     2,
    "n_embd":     8,
    "block_size": 8,
    "vocab_size": 11,
}


# read the command-line options
def parse_args():
    p = argparse.ArgumentParser(description="write the test files of the weights command")
    p.add_argument("--out", default=OUT, help=f"folder of the files (default {OUT})")
    return p.parse_args()


# make a small model, run one training step, and give the checkpoint dict of train.py
def make_checkpoint(case):
    torch.manual_seed(SEED)
    args      = dict(SIZE, bias=case["bias"], dropout=0.0)
    model     = export.GPT(export.GPTConfig(**args))
    optimizer = model.configure_optimizers(0.1, 1e-3, (0.9, 0.95), "cpu")
    x         = torch.randint(SIZE["vocab_size"], (2, SIZE["block_size"]))
    _, loss   = model(x, torch.roll(x, 1, dims=1))
    loss.backward()
    optimizer.step()
    model     = model.to(case["dtype"])
    state     = {case["prefix"] + k: v for k, v in model.state_dict().items()}
    config    = {
        "dataset":       case["dataset"],
        "learning_rate": 1e-3,
        "compile":       bool(case["prefix"]),
        "out_dir":       "out",
        "max_iters":     ITERS,
    }
    return {
        "model":         state,
        "optimizer":     optimizer.state_dict(),
        "model_args":    args,
        "iter_num":      ITERS,
        "best_val_loss": case["best"],
        "config":        config,
    }


# write each checkpoint and its model file of export.py
def main():
    args = parse_args()
    os.makedirs(args.out, exist_ok=True)
    for name, case in CASES.items():
        ckpt = os.path.join(args.out, f"ckpt_{name}.pt")
        torch.save(make_checkpoint(case), ckpt)
        out  = os.path.join(args.out, f"ckpt_{name}.bin")
        export.cmd_weights(argparse.Namespace(ckpt=ckpt, gpt2=None, out=out))


if __name__ == "__main__":
    main()
