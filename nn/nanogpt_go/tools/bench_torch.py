# PyTorch version of "nanogpt_go bench": the same model sizes, random tokens, and one
# training iteration of forward pass, backward pass, gradient clip and AdamW update.
# It uses model.py of nanoGPT (../../nanogpt). The report has the columns of
# "nanogpt_go bench", so that the two results compare line for line.
#
# Examples:
#   python tools/bench_torch.py --device cpu --threads 6
#   python tools/bench_torch.py --device cuda
#   python tools/bench_torch.py --device cuda --dtype bfloat16 --compile 1
#   python tools/bench_torch.py --n_layer 6 --n_head 6 --n_embd 384 --block_size 256 --batch_size 8
import argparse
import contextlib
import os
import statistics
import sys
import time

import torch

HERE    = os.path.dirname(os.path.abspath(__file__))
NANOGPT = os.path.normpath(os.path.join(HERE, "..", "..", "nanogpt"))
sys.path.insert(0, NANOGPT)
from model import GPT, GPTConfig  # noqa: E402

SEED            = 1337
FLOPS_PER_PARAM = 6
FLOPS_ATTENTION = 12
LEARNING_RATE   = 1e-3
BETAS           = (0.9, 0.99)
WEIGHT_DECAY    = 0.1
GRAD_CLIP       = 1.0
DTYPES          = {
    "float32":  torch.float32,
    "bfloat16": torch.bfloat16,
    "float16":  torch.float16,
}


# wait for the GPU, so that the clock measures the work and not only the launch
def sync(device):
    if device == "cuda":
        torch.cuda.synchronize()


# make the model and the AdamW optimizer as train.py does (fused AdamW on cuda)
def make_model(args):
    config = GPTConfig(
        block_size = args.block_size,
        vocab_size = args.vocab_size,
        n_layer    = args.n_layer,
        n_head     = args.n_head,
        n_embd     = args.n_embd,
        dropout    = 0.0,
        bias       = bool(args.bias),
    )
    with contextlib.redirect_stdout(sys.stderr):
        model     = GPT(config).to(args.device)
        optimizer = model.configure_optimizers(WEIGHT_DECAY, LEARNING_RATE, BETAS, args.device)
    return model, optimizer


# run warmup + iters iterations and give the times (s) of the measured iterations
def measure(args, model, optimizer):
    x        = torch.randint(args.vocab_size, (args.batch_size, args.block_size), device=args.device)
    y        = torch.randint(args.vocab_size, (args.batch_size, args.block_size), device=args.device)
    step     = torch.compile(model) if args.compile else model
    autocast = contextlib.nullcontext()
    if args.dtype != "float32":
        autocast = torch.autocast(device_type=args.device, dtype=DTYPES[args.dtype])
    times = {
        "forward":  [],
        "backward": [],
        "update":   [],
        "iter":     [],
    }
    for it in range(args.warmup + args.iters):
        sync(args.device)
        t0 = time.perf_counter()
        with autocast:
            _, loss = step(x, y)
        sync(args.device)
        t1 = time.perf_counter()
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), GRAD_CLIP)
        sync(args.device)
        t2 = time.perf_counter()
        optimizer.step()
        sync(args.device)
        t3 = time.perf_counter()
        if it >= args.warmup:
            times["forward"].append(t1 - t0)
            times["backward"].append(t2 - t1)
            times["update"].append(t3 - t2)
            times["iter"].append(t3 - t0)
    return {name: statistics.median(values) for name, values in times.items()}


# print the model line, the header and the result line in the format of nanogpt_go bench
def report(args, model, times):
    n      = model.get_num_params()
    tokens = args.batch_size * args.block_size
    flops  = tokens * (FLOPS_PER_PARAM * n + FLOPS_ATTENTION * args.n_layer * args.n_embd * args.block_size)
    kind   = f"{args.device}/{args.dtype}" + ("+compile" if args.compile else "")
    print(f"model: n_layer {args.n_layer}, n_head {args.n_head}, n_embd {args.n_embd}, "
          f"block_size {args.block_size}, vocab_size {args.vocab_size}, bias {bool(args.bias)}; "
          f"batch_size {args.batch_size}")
    print(f"{n / 1e6:.2f}M parameters; {args.iters} iterations after {args.warmup} warmup "
          f"(median times); torch {torch.__version__}")
    print(f"{'kernels':>22} {'threads':>7} {'forward':>10} {'backward':>10} {'update':>10} "
          f"{'iter ms':>10} {'tok/s':>10} {'GFLOP/s':>9}")
    print(f"{kind:>22} {torch.get_num_threads():>7} {times['forward'] * 1e3:>10.2f} "
          f"{times['backward'] * 1e3:>10.2f} {times['update'] * 1e3:>10.2f} "
          f"{times['iter'] * 1e3:>10.2f} {tokens / times['iter']:>10.0f} "
          f"{flops / times['iter'] / 1e9:>9.2f}")


# read the options; the defaults are the CPU example of the nanoGPT README, as in nanogpt_go bench
def parse_args():
    parser = argparse.ArgumentParser(description="PyTorch version of nanogpt_go bench")
    parser.add_argument("--device", default="cpu", choices=["cpu", "cuda"])
    parser.add_argument("--dtype", default="float32", choices=list(DTYPES))
    parser.add_argument("--compile", type=int, default=0)
    parser.add_argument("--threads", type=int, default=0, help="CPU threads; 0 keeps the torch default")
    parser.add_argument("--n_layer", type=int, default=4)
    parser.add_argument("--n_head", type=int, default=4)
    parser.add_argument("--n_embd", type=int, default=128)
    parser.add_argument("--block_size", type=int, default=64)
    parser.add_argument("--vocab_size", type=int, default=65)
    parser.add_argument("--batch_size", type=int, default=12)
    parser.add_argument("--bias", type=int, default=0)
    parser.add_argument("--iters", type=int, default=20)
    parser.add_argument("--warmup", type=int, default=3)
    return parser.parse_args()


# measure one configuration and print the report
def main():
    args = parse_args()
    torch.manual_seed(SEED)
    if args.threads > 0:
        torch.set_num_threads(args.threads)
    if args.device == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32       = True
    model, optimizer = make_model(args)
    times            = measure(args, model, optimizer)
    report(args, model, times)


if __name__ == "__main__":
    main()
