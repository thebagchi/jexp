# Train one small model for each tokenizer of nanogpt_go on the same text, evaluate each
# model and print a table. The best tokenizer is the one with the fewest bits per byte.
#
# The steps:
#   1. "nanogpt_go tokens --save" trains the tokenizers and writes the data sets
#   2. "nanogpt_go train" trains one model for each tokenizer, with the same settings
#   3. "nanogpt_go train --eval_only --eval_exact" evaluates the best model file of each
#      training on all tokens of val.bin, and gives the bits per byte
#
# A model is in out-NAME-TOKENIZER, with its logs and its settings. If you start the script
# again with the same settings, it uses the models that are ready and trains the others.
#
# Examples (in the nanogpt_go folder):
#   python tools/compare_tokenizers.py
#   python tools/compare_tokenizers.py --tokenizers bytebpe superbpe
#   python tools/compare_tokenizers.py --name shk4k --vocab_size 4000
#   python tools/compare_tokenizers.py --name shksame --block_bytes 160
#   python tools/compare_tokenizers.py --name owt --input ../nanogpt/data/owt_text/input.txt \
#       --max_bytes 100000000 --max_iters 20000 --eval_interval 1000
import argparse
import hashlib
import json
import os
import re
import statistics
import subprocess
import sys

ROOT       = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
DATA       = os.path.join("..", "nanogpt", "data")
CONFIG     = os.path.join("..", "nanogpt", "config", "train_shakespeare_char.py")
TOKENIZERS = [
    "char",
    "byte",
    "bytebpe",
    "spbpe",
    "unigram",
    "wordpiece",
    "superbpe",
    "gpt4bpe",
]
COLUMNS    = [
    "Tokenizer",
    "Vocabulary",
    "Parameters (M)",
    "Block (tokens)",
    "Bytes per token",
    "Best step",
    "Loss per token",
    "Bits per byte",
    "ms per iteration",
]
STEP       = re.compile(r"^step (\d+): train loss ([\d.]+), val loss ([\d.]+)")
EXACT      = re.compile(r"^exact val: ([\d,]+) tokens, loss ([\d.]+), ([\d,]+) bytes, ([\d.]+) bits per byte")
DEFAULTS   = {
    "max_bytes": 10_000_000,
}
ITERATION  = re.compile(r"^iter \d+: .* time ([\d.]+)ms")
PARAMETERS = re.compile(r"^number of parameters: ([\d.]+)M")


# run nanogpt_go, write its output to a log file and show the lines that start with show
def run(command, log, show):
    partial = log + ".part"
    with open(partial, "w") as f:
        with subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True) as p:
            for line in p.stdout:
                f.write(line)
                if line.startswith(show):
                    print(f"  {line.rstrip()}", flush=True)
    if p.returncode != 0:
        with open(partial) as f:
            sys.exit(f"the command failed: {' '.join(command)}\n{f.read()[-2000:]}")
    os.replace(partial, log)


# read the lines of a file
def lines_of(path):
    with open(path) as f:
        return f.read().splitlines()


# the folder of the model of a tokenizer
def folder(args, tokenizer):
    return f"out-{args.name}-{tokenizer}"


# the values that change the result: a model with other values is a different model
def settings_of(args):
    with open(args.input, "rb") as f:
        text = hashlib.sha256(f.read()).hexdigest()
    names = [
        "vocab_size",
        "max_bytes",
        "max_iters",
        "eval_interval",
        "eval_iters",
        "batch_size",
        "block_size",
        "block_bytes",
        "n_layer",
        "n_head",
        "n_embd",
        "seed",
    ]
    settings         = {name: getattr(args, name) for name in names}
    settings["text"] = text
    return settings


# stop if a folder has a model with other settings, before the script writes a file
def check_folders(args, settings):
    for tokenizer in args.tokenizers:
        out  = folder(args, tokenizer)
        path = os.path.join(out, "settings.json")
        if not os.path.exists(out):
            continue
        if not os.path.exists(path):
            sys.exit(f"{out} is not a folder of this script: use a different --name")
        with open(path) as f:
            saved = json.load(f)
        # the settings of an older version of this script: no max_bytes, and final_iters
        saved.pop("final_iters", None)
        for name, value in DEFAULTS.items():
            saved.setdefault(name, value)
        if saved != settings:
            sys.exit(f"{out} has a model with other settings: use a different --name")


# train the tokenizers, write the data sets and give (vocabulary, bytes per token) of each
def make_data(args):
    command = [
        args.binary,
        "tokens",
        f"--input={args.input}",
        f"--vocab_size={args.vocab_size}",
        f"--max_bytes={args.max_bytes}",
        f"--save={args.name}",
    ]
    out = subprocess.run(command, capture_output=True, text=True)
    if out.returncode != 0:
        sys.exit(f"the command failed: {' '.join(command)}\n{out.stdout}{out.stderr}")
    test  = int(re.search(r"test: (\d+) bytes", out.stdout).group(1))
    sizes = {}
    for line in out.stdout.splitlines():
        words = line.split()
        if words and words[0] in TOKENIZERS:
            sizes[words[0]] = (int(words[1]), test / int(words[2]))
    missing = [t for t in args.tokenizers if t not in sizes]
    if missing:
        sys.exit(f"{args.binary} does not have the tokenizers {missing}: build it again")
    return sizes


# the tokens in one sequence: the same for all tokenizers, or the same quantity of text
def block_of(args, bytes_per_token):
    if args.block_bytes == 0:
        return args.block_size
    return max(1, round(args.block_bytes / bytes_per_token))


# train the model of a tokenizer and evaluate its best model file, if this is not ready
def train(args, settings, tokenizer, block):
    out    = folder(args, tokenizer)
    common = [
        args.binary,
        "train",
        CONFIG,
        f"--dataset={args.name}_{tokenizer}",
        f"--out_dir={out}",
        "--device=cpu",
        "--compile=False",
        "--dropout=0.0",
        f"--batch_size={args.batch_size}",
        f"--block_size={block}",
        f"--seed={args.seed}",
    ]
    os.makedirs(out, exist_ok=True)
    with open(os.path.join(out, "settings.json"), "w") as f:
        json.dump(settings, f, indent=2)
    log = os.path.join(out, "train.log")
    if not os.path.exists(log):
        command = common + [
            f"--n_layer={args.n_layer}",
            f"--n_head={args.n_head}",
            f"--n_embd={args.n_embd}",
            f"--max_iters={args.max_iters}",
            f"--lr_decay_iters={args.max_iters}",
            f"--eval_interval={args.eval_interval}",
            f"--eval_iters={args.eval_iters}",
        ]
        run(command, log, "step")
    log = os.path.join(out, "exact.log")
    if not os.path.exists(log):
        # from a model file, the iteration is 0: the evaluation does not write a model file
        command = common + [
            f"--init_from={os.path.join(out, 'ckpt.bin')}",
            "--eval_only=True",
            "--eval_exact=True",
            "--eval_iters=1",  # the train loss is not used
        ]
        print("  the last evaluation, with the best model file:", flush=True)
        run(command, log, "step")


# read the logs of a model and make its row of the table
def row_of(args, tokenizer, vocab, bytes_per_token, block):
    log    = lines_of(os.path.join(folder(args, tokenizer), "train.log"))
    steps  = [(float(m[3]), int(m[1])) for m in map(STEP.match, log) if m and int(m[1]) > 0]
    times  = [float(m[1]) for m in map(ITERATION.match, log) if m]
    size   = next(m[1] for m in map(PARAMETERS.match, log) if m)
    final  = lines_of(os.path.join(folder(args, tokenizer), "exact.log"))
    exact  = next(m for m in map(EXACT.match, final) if m)
    loss   = float(exact[2])
    return {
        "Tokenizer":        tokenizer,
        "Vocabulary":       f"{vocab:,}",
        "Parameters (M)":   size,
        "Block (tokens)":   str(block),
        "Bytes per token":  f"{bytes_per_token:.3f}",
        "Best step":        f"{min(steps)[1]:,}",
        "Loss per token":   f"{loss:.4f}",
        "Bits per byte":    f"{float(exact[4]):.3f}",
        "ms per iteration": f"{statistics.median(times):.1f}",
    }


# print the table in Markdown, the best tokenizer first
def print_table(rows):
    rows.sort(key=lambda row: float(row["Bits per byte"]))
    print()
    print(f"| {' | '.join(COLUMNS)} |")
    print(f"|{'---|' * len(COLUMNS)}")
    for row in rows:
        print(f"| {' | '.join(row[c] for c in COLUMNS)} |")


# read the command line
def parse():
    p = argparse.ArgumentParser(description="Train and evaluate one model for each tokenizer.")
    p.add_argument("--binary", default="./nanogpt_go", help="the nanogpt_go program")
    p.add_argument("--input", default=os.path.join(DATA, "shakespeare", "input.txt"), help="text file")
    p.add_argument("--name", default="shk", help="start of the names of the data sets and the models")
    p.add_argument("--tokenizers", nargs="+", choices=TOKENIZERS, default=TOKENIZERS)
    p.add_argument("--vocab_size", type=int, default=1000)
    p.add_argument("--max_bytes", type=int, default=10_000_000, help="use this part of the text")
    p.add_argument("--max_iters", type=int, default=2000)
    p.add_argument("--eval_interval", type=int, default=250)
    p.add_argument("--eval_iters", type=int, default=20, help="batches of an evaluation in the training")
    p.add_argument("--batch_size", type=int, default=12)
    p.add_argument("--block_size", type=int, default=64, help="tokens in one sequence")
    p.add_argument("--block_bytes", type=int, default=0, help="bytes in one sequence, in place of --block_size")
    p.add_argument("--n_layer", type=int, default=4)
    p.add_argument("--n_head", type=int, default=4)
    p.add_argument("--n_embd", type=int, default=128)
    p.add_argument("--seed", type=int, default=1337)
    args = p.parse_args()
    if args.max_iters < args.eval_interval:
        p.error("--max_iters must be --eval_interval or more: the first model file comes at that step")
    # the programs run in the nanogpt_go folder, because the vocabulary files are there
    if os.sep in args.binary and args.binary != p.get_default("binary"):
        args.binary = os.path.abspath(args.binary)
    if args.input != p.get_default("input"):
        args.input = os.path.abspath(args.input)
    return args


# train and evaluate the tokenizers one after the other
def main():
    args = parse()
    os.chdir(ROOT)
    settings = settings_of(args)
    check_folders(args, settings)
    sizes = make_data(args)
    rows  = []
    for i, tokenizer in enumerate(args.tokenizers):
        vocab, bytes_per_token = sizes[tokenizer]
        block                  = block_of(args, bytes_per_token)
        print(f"{tokenizer} ({i + 1} of {len(args.tokenizers)})", flush=True)
        train(args, settings, tokenizer, block)
        rows.append(row_of(args, tokenizer, vocab, bytes_per_token, block))
    print_table(rows)


if __name__ == "__main__":
    main()
