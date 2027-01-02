# nanogpt_go: GPT-2 in pure Go

nanogpt_go trains and runs GPT-2 models on the CPU.
It follows nanoGPT (`model.py`, `train.py`, `sample.py`) and llm.c.
It uses only the Go standard library and Go assembly.
It reads the `train.bin` and `val.bin` files of nanoGPT.

This guide tells you how to build the program, how to use each command and what results to expect.
The full description of the code and the work log are in `gpt/doc.go`.

## 1. What nanogpt_go does

nanogpt_go can:

- train a GPT model from random weights, with the settings of `train.py`;
- continue a training run from a model file (`init_from=resume`);
- measure the loss of a model on a data set (`eval_only=True`);
- write new text with a model, with the settings of `sample.py`;
- load the OpenAI GPT-2 weights and the weights of a nanoGPT `ckpt.pt`;
- write a model as a GGUF file for llama.cpp, and write text with a GGUF file;
- compare its results with nanoGPT in PyTorch;
- measure its speed.

The program runs on Linux arm64 (for example the Jetson Orin Nano) and on Linux amd64 (x86 PCs).
It also builds for macOS.

## 2. What you need

| Item | Use |
|---|---|
| Go 1.27 or later | Build the program. |
| The nanoGPT folder, next to `nanogpt_go` (`../nanogpt`) | Optional: the config files, and `model.py` for the reference files. |
| Python 3 with `torch`, `numpy` and `tiktoken` | The reference files of the tests and the comparisons with PyTorch only (`tools/*.py`). |
| Python package `transformers` | `tools/export.py` only. |

The Go program does not need Python.
It writes the data sets (`prepare`), the vocabulary files (`vocab`) and the model files (`weights`).
Python is necessary only to make the reference files and to compare the results with PyTorch.

The program keeps the data sets at `../nanogpt/data/<dataset>/`.
To use a different folder, add `--data_root=<folder>` to the `prepare` and `train` commands.

For example, prepare the Shakespeare text with one token for each character (in the `nanogpt_go` folder):

```bash
./nanogpt_go prepare --dataset=shakespeare_char
```

The command downloads the text, and writes `train.bin`, `val.bin` and the vocabulary file `vocab/shakespeare_char.bin`.
The files are the same as those of the `prepare.py` scripts of nanoGPT, byte for byte.
The command keeps the downloads in the user cache folder (`--cache=<folder>` changes it).
The data sets:

| `--dataset` | Tokens | Size |
|---|---|---|
| `shakespeare_char` | One token for each character (65 tokens). | 1.1 million tokens. |
| `shakespeare` | GPT-2 tokens. The command first writes `vocab/gpt2.bin`. | 338,025 tokens. |
| `openwebtext` | GPT-2 tokens, an end-of-text token after each document. | 9.0 billion tokens (17 GB) from 80 Parquet files of 290 MB. |

For `openwebtext`, the command does one Parquet file at a time:

1. It downloads the file into the folder of the data set, and checks its SHA-256.
2. It adds the tokens of each document to `train.bin` or `val.bin`.
3. It deletes the file, and records the file in `prepare_by_file.json`.

Thus, the command needs only the disk space of the result and of one file.
If the command stops (an error, the network, Ctrl+C), start it again.
It continues after the last file that is done. It first cuts `train.bin` and `val.bin` back to the sizes of that file.
With `--files=N`, the command does at most N files, and then it stops.

A document goes to `val.bin` with a probability of 0.0005 (seed 2357), as in `prepare.py`.
But `prepare.py` makes this choice over all documents at once, and the command makes it for each file.
Thus, its `val.bin` (4.4 million tokens) has different documents than the `val.bin` of `prepare.py`.
On our Jetson Orin Nano, the command encodes one file in approximately 2.5 seconds: 195 to 214 MB/s of text with 6 goroutines, and approximately 3 seconds with 4 (`--threads=4`).
The download of a file takes approximately 1 minute at 4 MB/s.

## 3. Build and test

Do these steps in the `nanogpt_go` folder.

1. Build the program:

   ```bash
   go build -o nanogpt_go .
   ```

2. Run the tests:

   ```bash
   go test ./...
   ```

3. Compare the Go model with nanoGPT in PyTorch:

   ```bash
   ./nanogpt_go check checks/check_bias.json checks/check_nobias.json
   ```

   The last line must be `check: all comparisons passed`.
   The differences must be float32 rounding only (approximately 1e-7 for the logits).

## 4. The commands

The command line is:

```
nanogpt_go [--threads=N] [--kernels=NAME] [--int8] [--kv-f32 | --kv-q8 | --kv-q4 | --kv-q1] <command> [arguments]
```

| Command | What it does |
|---|---|
| `train [config.py] [--key=value ...]` | Trains a model or measures its loss, as `train.py`. |
| `sample [options]` | Writes text with a model file or a GGUF file, as `sample.py`. |
| `check <file> [<file> ...]` | Compares the Go model with the PyTorch results in the reference files. |
| `bench [options]` | Measures the time of a training iteration. |
| `tokens --input=FILE [options]` | Trains the tokenizers on a text and compares them. With `--kinds=NAME,...`, it trains only these tokenizers (section 5.3). |
| `encode --vocab=FILE --input=FILE --out=FILE [options]` | Changes a text file of any size into a token file. With `--input_tokens=FILE`, it encodes the documents of a token file again. With `--doc_sep=TEXT`, it puts a start token before each document of the text. With `--out_dir=DIR` in place of `--out`, it writes `train.bin` and `val.bin` (section 5.3). |
| `gguf --model=FILE [options]` | Writes a model file as a GGUF file for llama.cpp. With `--show=FILE`, it shows the keys and the tensors of a GGUF file. |
| `prepare --dataset=NAME [options]` | Writes a data set (`train.bin`, `val.bin`) and its vocabulary file, as the `prepare.py` scripts of nanoGPT. |
| `vocab --gpt2 \| --gpt4 \| --tokenizer=FILE [--out=FILE]` | Writes a vocabulary file (section 5.2). |
| `weights --gpt2=NAME \| --ckpt=FILE --out=FILE` | Writes the model file of an OpenAI GPT-2 model or of a nanoGPT `ckpt.pt` (sections 6 and 7). |

To see the options of `sample`, `bench`, `tokens`, `encode`, `gguf`, `prepare`, `vocab` and `weights`, add `-h`, for example `./nanogpt_go sample -h`.

The seven global options:

- `--threads=N` sets the number of goroutines. The default is one goroutine for each CPU.
- `--kernels=NAME` selects the matrix kernels: `neon` (arm64), `avx2` or `sse` (amd64), or `go` (all platforms).
  The default is the fastest set for the CPU.
- `--int8` changes the activations into 8-bit values for the Q8_0, Q4_0 and Q1_0 weights when the model writes text, as llama.cpp does.
  The matrix products are then faster, but the results are not the same as with float32 activations.
- `--kv-q8` keeps the KV cache of `sample` as Q8_0 blocks, as llama.cpp does with `-ctk q8_0 -ctv q8_0`.
  The cache then needs approximately half the memory of the default float16 cache, and writing after a long prompt is faster.
  The results are not the same as with the default cache (see section 7.1).
- `--kv-f32` keeps the KV cache of `sample` as float32 values, as llama.cpp does with `-ctk f32 -ctv f32`.
  The cache then needs twice the memory of the default float16 cache.
- `--kv-q4` keeps the KV cache of `sample` as Q4_0 blocks, as llama.cpp does with `-ctk q4_0 -ctv q4_0`.
  The cache then needs approximately a third of the memory of the default float16 cache, but the loss is larger than with `--kv-q8`.
- `--kv-q1` keeps the KV cache of `sample` as 1-bit values: the sign of each value and one float32 scale for each 64 values.
  The cache then needs approximately a tenth of the memory of the default float16 cache, but the loss is the largest.
  The head size of the model must be a multiple of 64; else the model uses the default cache.

Use only one of `--kv-f32`, `--kv-q8`, `--kv-q4` and `--kv-q1`.

The `train` command reads the same config files and `--key=value` arguments as `train.py`.
It reads a config file as text, and it does not run it.
In place of a config file, you can give `--preset=NAME`. A preset has the settings of a config file of nanoGPT, without the `wandb_*` settings:

| `--preset` | The settings of |
|---|---|
| `train_shakespeare_char` | `config/train_shakespeare_char.py` |
| `train_gpt2` | `config/train_gpt2.py` |
| `finetune_shakespeare` | `config/finetune_shakespeare.py`. It starts from `out-gpt2-xl/ckpt.bin`. |
| `eval_gpt2`, `eval_gpt2_medium`, `eval_gpt2_large`, `eval_gpt2_xl` | `config/eval_gpt2*.py`. Each starts from `out-<model>/ckpt.bin`, for example `out-gpt2/ckpt.bin`. |

The command applies the presets, the config files and the `--key=value` arguments in their order. Thus, a later argument changes a value of the preset.
The log shows each value of the preset.
It also has eight settings of its own: `data_root` (default `../nanogpt/data`), `vocab` (default `vocab/<dataset>.bin`), `seed` (default `1337`), `eval_exact` (default `False`), `bos_bestfit` (default `False`), `n_params` (not set), `depth` (not set) and `target_param_data_ratio` (default `12`).

With `--vocab=FILE`, the training uses a vocabulary file with a different name or in a different folder.
The model file keeps only the name of the data set. Thus, give the same file to `sample` and `gguf` with `--vocab=FILE`.
If the vocabulary file has more tokens than the model, `sample` and `gguf` stop with an error.

With `--n_params=10M`, the training makes a new model with approximately this number of parameters.
The model has `n_embd` = 64 × `n_layer` and `n_head` = `n_layer`, and the training selects the number of layers that gives the nearest count.
The log shows the size that it selected. The value can have the suffix K, M or B.
You cannot use `n_params` together with `n_layer`, `n_head` or `n_embd`, or with `init_from` other than `scratch`.

With `--depth=4`, the training makes a new model with 4 layers, 4 heads and `n_embd` = 64 × 4 = 256, as `--depth` of nanochat.
The rules for `n_params` also apply to `depth`, and you cannot use `depth` together with `n_params`.

The setting `depth` also gives the schedule of the training, as nanochat does:

- `max_iters` = `target_param_data_ratio` × the scaling parameters / the tokens per iteration.
  The scaling parameters are the parameters of the blocks and of `lm_head` (it shares `wte`). `wpe` and `ln_f` do not count.
- `lr_decay_iters` = `max_iters`.
- `learning_rate` and `min_lr` are multiplied by √(768 / `n_embd`). For `depth` 4, the factor is 1.73.

Each of these four settings keeps the value that you give.
The log shows each step of the calculation, and the settings that give the same schedule without `depth`.
It also shows the number of passes over `train.bin`.
With more than one pass, the training repeats the data and it can overfit. The ratio of nanochat assumes new data.
Use these settings with `init_from` `resume`, because `depth` is only for a new model.
You can use `target_param_data_ratio` only together with `depth`.

Before the first step, the training compares its memory estimate with the available memory.
If the estimate (with a margin of 10 % and 128 MiB) is larger, the training stops with an error that gives the two numbers.

With `--eval_exact=True`, the evaluation reads all tokens of `val.bin` one time, in order, in place of `eval_iters` random batches.
Thus, two evaluations of the same model give the same validation loss.
The log then has one more line: the number of tokens, the loss and the bits per byte.
The bits per byte need the vocabulary file `vocab/<dataset>.bin` (or the file of `--vocab`). The special token `<|endoftext|>` has no bytes, and the evaluation does not count it.
The training loss still comes from `eval_iters` random batches.

With `--bos_bestfit=True`, each row of a batch has only whole documents, as the data loader of nanochat.
Each row starts with the start token of a document. Thus, each token can see the start of its document.
The training keeps a buffer of 1,000 documents. For each place in a row, it takes the largest document that fits.
If no document fits, it cuts the shortest document to fill the row, and it does not use the rest of that document.
The rows have no padding.
The start token comes from the vocabulary file of the data set. Without a vocabulary file, it is `<|endoftext|>` of GPT-2 (50256).
In `openwebtext`, this token is between the documents.
The training reads `train.bin` in order from a random place. Each evaluation reads such rows from a random place of each split.
After each evaluation, the log shows the part of the document tokens that the training did not use.
Without `eval_exact`, each evaluation line also gives the bits per byte of the random batches of `val.bin`, if the vocabulary file exists.
For a data set without its own vocabulary file, the training uses `vocab/gpt2.bin`.
It reads `device`, `dtype`, `compile`, `backend`, `dropout` and `wandb_*`, but it does not use them.
For each of these values, it prints a note.

## 5. Train a small model on Shakespeare

This example is the CPU example of the nanoGPT README: 4 layers, 4 heads, width 128, block 64, batch 12, 2,000 iterations.

1. Prepare the data set and the vocabulary file `vocab/shakespeare_char.bin` (in the `nanogpt_go` folder):

   ```bash
   ./nanogpt_go prepare --dataset=shakespeare_char
   ```

2. Train the model:

   ```bash
   ./nanogpt_go train --preset=train_shakespeare_char --device=cpu \
     --compile=False --eval_iters=20 --log_interval=1 --block_size=64 \
     --batch_size=12 --n_layer=4 --n_head=4 --n_embd=128 --max_iters=2000 \
     --lr_decay_iters=2000 --dropout=0.0 --out_dir=out-cpu-test
   ```

   On our Jetson Orin Nano (6 threads), one iteration takes approximately 40 ms.
   The nanoGPT README gives a val loss of approximately 1.88.
   Our run gave val loss 1.9065 at step 2000.
   The difference comes from the small number of eval batches and from the random batches.

3. Write text with the model:

   ```bash
   ./nanogpt_go sample --out_dir=out-cpu-test
   ```

The program writes the model file to `<out_dir>/ckpt.bin`.
To continue the training, add `--init_from=resume` and a larger `--max_iters`.

CAUTION: Do not use the `out_dir` of a different model. The program writes over the `ckpt.bin` in it.

### 5.1 Compare the tokenizers

nanogpt_go has 8 tokenizers. All of them are Go code in `tokenizer/`:

| Name | Method | Example of a model |
|---|---|---|
| `char` | Each character is a token. | nanoGPT `shakespeare_char` |
| `byte` | Each byte is a token. | ByT5 |
| `bytebpe` | Byte pair encoding, starts with bytes. | GPT-2 |
| `spbpe` | Byte pair encoding of SentencePiece, starts with characters. | Llama 2 |
| `unigram` | Unigram model of SentencePiece. It finds the most probable tokens. | T5 |
| `wordpiece` | WordPiece. It uses the longest token first. | BERT |
| `superbpe` | SuperBPE. Byte pair encoding in 2 stages. A token can have more than one word, for example " of the". | The models of the SuperBPE paper (arXiv 2503.13423) |
| `gpt4bpe` | `bytebpe` with the newer rules of GPT-4 to split the text into words, numbers and other parts. | GPT-4, Llama 3 |

1. Train the tokenizers on the same text and compare them:

   ```bash
   ./nanogpt_go tokens --input=../nanogpt/data/shakespeare/input.txt --vocab_size=1000
   ```

   The command trains on the first 90% of the text and measures on the last 10%.
   It stops with an error if the tokens do not give the same text again.
   This is the result on our Jetson Orin Nano:

   | Tokenizer | Vocabulary | Tokens | Bytes per token | Training (s) | Encoding (MB/s) |
   |---|---|---|---|---|---|
   | `char` | 65 | 111,539 | 1.000 | 0.10 | 482 |
   | `byte` | 256 | 111,539 | 1.000 | 0.03 | 33.2 |
   | `bytebpe` | 1,000 | 49,643 | 2.247 | 0.05 | 34.0 |
   | `spbpe` | 1,000 | 47,358 | 2.355 | 0.07 | 29.6 |
   | `unigram` | 1,000 | 49,449 | 2.256 | 0.47 | 28.7 |
   | `wordpiece` | 1,000 | 49,977 | 2.232 | 0.05 | 75.0 |
   | `superbpe` | 1,000 | 44,072 | 2.531 | 0.16 | 25.3 |
   | `gpt4bpe` | 1,000 | 45,917 | 2.429 | 0.05 | 33.7 |

   The training of `unigram` uses all CPU cores (6 in this table). With one core, it takes 1.44 s.
   The global option `--threads=N` sets the number of cores, for example `./nanogpt_go --threads=2 tokens --input=...`.
   The tokens are the same for each number of cores.

   `superbpe` makes the first 90% of its tokens inside words, as `bytebpe`.
   Then it makes tokens that can have more than one word.
   To change the number of tokens in the first stage, use `--transition`.
   For example, `--transition=800` makes 800 tokens in the first stage.

2. Train one small model for each tokenizer, and evaluate the models:

   ```bash
   python tools/compare_tokenizers.py
   ```

   The script writes the data sets `../nanogpt/data/shk_<name>` and the vocabulary files `vocab/shk_<name>.bin`.
   Then it trains the 8 models one after the other, with the settings of section 5.
   It evaluates the best model file of each training on all tokens of `val.bin` (`--eval_exact=True`), and prints a table.
   On our Jetson Orin Nano, this takes approximately 20 minutes.
   If you stop the script, start it again with the same settings. It keeps the models that are ready.

3. Compare the values in the column "Bits per byte". A smaller value is better.

This is the result on our Jetson Orin Nano (2,000 iterations):

| Tokenizer | Vocabulary | Parameters (M) | Bytes per token | Best step | Loss per token | Bits per byte | ms per iteration |
|---|---|---|---|---|---|---|---|
| `gpt4bpe` | 1,000 | 0.92 | 2.429 | 1,750 | 4.0177 | 2.386 | 46.2 |
| `wordpiece` | 1,000 | 0.92 | 2.232 | 1,750 | 3.7006 | 2.392 | 47.2 |
| `spbpe` | 1,000 | 0.92 | 2.355 | 1,750 | 3.9175 | 2.400 | 47.4 |
| `superbpe` | 1,000 | 0.92 | 2.531 | 2,000 | 4.2134 | 2.402 | 48.5 |
| `bytebpe` | 1,000 | 0.92 | 2.247 | 1,750 | 3.7423 | 2.403 | 47.1 |
| `unigram` | 1,000 | 0.92 | 2.256 | 1,750 | 3.7950 | 2.427 | 47.4 |
| `byte` | 256 | 0.82 | 1.000 | 2,000 | 1.8835 | 2.717 | 41.4 |
| `char` | 65 | 0.80 | 1.000 | 2,000 | 1.9048 | 2.748 | 40.5 |

Most models were best at step 1,750, before the last step. Thus, the models start to learn the training text too exactly (overfitting).

CAUTION: Do not compare the losses per token. A token of one tokenizer is longer than a token of a different tokenizer.

The value is: the sum of the losses of all tokens / ln(2) / the number of bytes of these tokens.

The comparison has these limits:

- Each model sees 64 tokens at a time. Thus, a tokenizer with longer tokens sees more text. To give each model the same quantity of text, use `--block_bytes=160 --name=shksame`. The models of `char` and `byte` then need more time for each iteration.
- The result of one training changes a little with the random numbers. To measure this change, train again with `--seed=1 --name=shkseed1`.
- The text is small (1 MB). The result can be different for a larger text or a larger model.

Other useful options are `--tokenizers`, `--vocab_size` and `--max_iters`. For a list of all options, use `--help`.
If you change a setting, also give a new `--name`.

To write text with one of the models, use its folder:

```bash
./nanogpt_go sample --out_dir=out-shk-superbpe
```

#### Compare the tokenizers on OpenWebText

OpenWebText is a larger text than Shakespeare. Use the first 100 MB of it.

1. Prepare OpenWebText with `./nanogpt_go prepare --dataset=openwebtext`. The command writes the GPT-2 tokens to `train.bin`.

2. Write the first 100 MB of OpenWebText as text (in the `nanogpt_go` folder):

   ```bash
   python tools/export.py text --dataset openwebtext --max_bytes 100000000 \
     --out ../nanogpt/data/owt_text/input.txt
   ```

   The file has only complete documents (20,173 documents). An empty line separates two documents.

3. Train and evaluate one model for each tokenizer:

   ```bash
   python tools/compare_tokenizers.py --name owt --input ../nanogpt/data/owt_text/input.txt \
     --max_bytes 100000000 --max_iters 20000 --eval_interval 1000
   ```

   The tokenizers train on the first 90 MB. The evaluation uses the last 10 MB.
   Each model does 20,000 iterations (15 million tokens). This is less than one pass through the training text.
   The last evaluation uses all 4 million tokens of `val.bin` (10 million for `char` and `byte`).
   On our Jetson Orin Nano, the script takes approximately 2 hours and 40 minutes.
   It needs approximately 4 GiB of memory and writes approximately 850 MB of data sets.

This is the result on our Jetson Orin Nano:

| Tokenizer | Vocabulary | Parameters (M) | Bytes per token | Best step | Loss per token | Bits per byte | Bits per byte, `--seed=1` | ms per iteration |
|---|---|---|---|---|---|---|---|---|
| `bytebpe` | 1,000 | 0.92 | 2.453 | 20,000 | 3.4219 | 2.013 | 2.012 | 46.4 |
| `spbpe` | 1,000 | 0.92 | 2.436 | 20,000 | 3.3986 | 2.013 | 2.025 | 46.6 |
| `gpt4bpe` | 1,000 | 0.92 | 2.488 | 20,000 | 3.4710 | 2.013 | 2.013 | 46.6 |
| `unigram` | 1,000 | 0.92 | 2.396 | 20,000 | 3.3507 | 2.018 | 2.016 | 46.4 |
| `wordpiece` | 1,000 | 0.92 | 2.424 | 19,000 | 3.3949 | 2.020 | 2.025 | 46.4 |
| `superbpe` | 1,000 | 0.92 | 2.548 | 20,000 | 3.5754 | 2.024 | 2.038 | 46.7 |
| `byte` | 256 | 0.82 | 1.000 | 19,000 | 1.5378 | 2.219 | 2.240 | 41.2 |
| `char` | 3,113 | 1.19 | 1.008 | 19,000 | 1.5667 | 2.242 | 2.224 | 61.5 |

The result shows these points:

- The 6 tokenizers with parts of words are approximately 10% better than `byte` and `char`. The same is true for Shakespeare.
- The difference between the 6 tokenizers with parts of words is less than 1%. Their order is different for Shakespeare.
- A second training with other random numbers (`--seed=1`) changes the bits per byte of one tokenizer by up to 0.021 (1%). This change is as large as the difference between the 6 tokenizers with parts of words. Thus, the data does not give one best tokenizer. With the two seeds, `bytebpe` and `gpt4bpe` are at 2.012 to 2.013, and `superbpe` is the worst of the 6. The order of `byte` and `char` also changes with the seed.
- The text has 3,113 different characters. Thus, the `char` model has a larger vocabulary and more parameters, and each iteration takes more time.
- Almost all models were best at the last evaluation. More iterations will make all models better.

#### Encode a large text

The `tokens` command keeps all of the text in memory. For a larger text, use the `encode` command.
It reads the text in parts of 4 MiB, encodes the parts in parallel, and writes the token ids in the order of the text.
Each part ends after an empty line (the end of a document), if the part has one.

This example encodes all of OpenWebText with the SuperBPE vocabulary of the comparison above.
The text goes from `tools/export.py` to `encode` through a pipe (`-`). Thus, the 40 GB of text are not written to the disk:

```bash
mkdir -p ../nanogpt/data/owtfull_superbpe
cp vocab/owt_superbpe.bin vocab/owtfull_superbpe.bin
for split in train val; do
  python tools/export.py text --dataset openwebtext --split $split --max_bytes 0 --out - |
    ./nanogpt_go encode --vocab=vocab/owtfull_superbpe.bin --input=- \
      --out=../nanogpt/data/owtfull_superbpe/$split.bin
done
```

Then use `--dataset=owtfull_superbpe` with `train`.

On our Jetson Orin Nano, `encode` does 82 MB/s with 6 goroutines, and 15.6 MB/s with one.
The result is the same for each number of goroutines.
A token file has uint16 values. Thus, the vocabulary can have at most 65,536 tokens.

#### Encode the documents of a token file

`encode` can also read the documents of a token file of another vocabulary, in place of a text file.
In `train.bin` of `openwebtext`, the token `<|endoftext|>` of GPT-2 is between the documents.
`encode` decodes each document with GPT-2 and encodes it again with the new vocabulary.
Before each document, it puts the start token of the new vocabulary (for example `<|bos|>`).
Thus, the training can use `--bos_bestfit=True` with the new data set. No text file and no Python script are necessary:

```bash
mkdir -p ../nanogpt/data/owt_ours
for split in train val; do
  ./nanogpt_go encode --vocab=vocab/owt_ours.bin --input_tokens=../nanogpt/data/openwebtext/$split.bin \
    --out=../nanogpt/data/owt_ours/$split.bin
done
```

- `--input_vocab=FILE` is the vocabulary of the token file. The default is `vocab/gpt2.bin`.
- `--max_bytes=N` stops after the document that reaches N bytes of text. The default `0` encodes all documents.
- The new vocabulary must have a start token. A vocabulary from `tokens --specials=nanogpt_go` has `<|bos|>`.

With `--vocab=vocab/gpt2.bin`, the result is the input file with `<|endoftext|>` before each document in place of after it.
For `val.bin` of `openwebtext` (4,419,819 tokens), all other tokens are the same as the tokens of tiktoken.
On our Jetson Orin Nano, this command does 208 MB/s of text with 6 goroutines (1 GB of `train.bin`), and 41.8 MB/s with one.
The numbers above (82 MB/s and 15.6 MB/s) are for text from `tools/export.py` through a pipe.

### 5.2 Use the vocabulary of a different model

The Go encoder can use the vocabularies of GPT-2, GPT-4, Llama 3, Qwen 2, Qwen 3 and Qwen 3.5.
The `vocab` command writes the vocabulary file (in the `nanogpt_go` folder):

```bash
./nanogpt_go vocab --gpt2
./nanogpt_go vocab --gpt4
./nanogpt_go vocab --tokenizer=tokenizer.json --out=vocab/qwen3.bin
```

`--gpt2` downloads the vocabulary `r50k_base` of tiktoken, and `--gpt4` downloads `cl100k_base`. The command checks the SHA-256 of each download.
`--tokenizer` reads the `tokenizer.json` file of a Llama 3 or Qwen model from Hugging Face.
Without `--out`, the command writes `vocab/gpt2.bin` or `vocab/gpt4.bin`.
The files are the same as those of `python tools/export.py vocab`, byte for byte.

In a Go program, `tokenizer.LoadVocab("vocab/qwen3.bin")` reads the file.

NOTE: The encoder changes only the special token `<|endoftext|>` into one id. It reads all other special tokens, for example `<|im_start|>`, as normal text.

NOTE: The Qwen tokenizers first change the text to the Unicode form NFC. The Go encoder does not do this. Most texts are in this form.

### 5.3 Train a model from your own text

All steps of this example are `nanogpt_go` commands. No Python script and no other tool are necessary.
The example uses the Shakespeare text. An empty line comes after each speech, thus each speech is one document.
You can use a different UTF-8 text file in the same steps.

1. Get the text (in the `nanogpt_go` folder):

   ```bash
   ./nanogpt_go prepare --dataset=shakespeare
   ```

   The command downloads `../nanogpt/data/shakespeare/input.txt`.

2. Train the vocabulary:

   ```bash
   ./nanogpt_go tokens --input=../nanogpt/data/shakespeare/input.txt --kinds=bytebpe \
     --vocab_size=2048 --specials=nanogpt_go --save=shk_docs
   ```

   - `--kinds=bytebpe` trains only the byte-level BPE tokenizer. Without `--kinds`, the command trains and compares all eight tokenizers.
   - `--specials=nanogpt_go` adds `<|bos|>` and the chat tokens as the last ids of the vocabulary.
   - `--save=shk_docs` writes the vocabulary file `vocab/shk_docs_bytebpe.bin`. It also writes a data set without start tokens. Step 3 writes over this data set.
   - The command uses only the first 10,000,000 bytes of the text (`--max_bytes`).

3. Encode the documents:

   ```bash
   ./nanogpt_go encode --vocab=vocab/shk_docs_bytebpe.bin \
     --input=../nanogpt/data/shakespeare/input.txt --doc_sep='\n\n' \
     --out_dir=../nanogpt/data/shk_docs_bytebpe
   ```

   - `--doc_sep` is the text at the end of each document. You can use the escapes of Go, for example `\n` and `\t`.
   - `encode` puts the start token `<|bos|>` before each document, and it does not encode the separators. The text of a special token in a document stays normal text.
   - `--out_dir` writes `train.bin` and `val.bin` in the folder. `val.bin` gets the last 10% of the tokens (`--val_part`), from the start of a document.
   - Give the folder the name of the vocabulary file. Then `train` and `sample` find `vocab/<dataset>.bin` without `--vocab` (section 4).

   On our Jetson Orin Nano, the command wrote 383,689 tokens in 0.04 seconds: 345,364 in `train.bin` and 38,325 in `val.bin`.

4. Train the model with whole documents in each row (`--bos_bestfit=True`, see section 4):

   ```bash
   ./nanogpt_go train --dataset=shk_docs_bytebpe --bos_bestfit=True --out_dir=out-shk-docs \
     --n_layer=4 --n_head=4 --n_embd=128 --block_size=128 --batch_size=16 \
     --gradient_accumulation_steps=1 --max_iters=500 --lr_decay_iters=500 --warmup_iters=50 \
     --learning_rate=1e-3 --min_lr=1e-4 --dropout=0.0 --eval_interval=250 --eval_iters=20
   ```

   On our Jetson Orin Nano (6 threads), the model has 1.05M parameters.
   One iteration takes approximately 128 ms (16,000 tokens per second), and the 500 iterations take 71 seconds.
   At step 500, the validation gave 2.67 bits per byte.

5. Write text with the model:

   ```bash
   ./nanogpt_go sample --out_dir=out-shk-docs --start="ROMEO:" --num_samples=1 --max_new_tokens=80
   ```

   The text has `<|bos|>` between the speeches, because the model learned the start of each document.

6. Write a GGUF file for llama.cpp, and write text with it (see section 7.1):

   ```bash
   ./nanogpt_go gguf --model=out-shk-docs/ckpt.bin --type=q8_0
   ./nanogpt_go sample --init_from=out-shk-docs/ckpt.gguf --start="ROMEO:" --num_samples=1
   ```

A Go program can do the same steps with the packages of the commands.
For example, `tokens.Options` has `WithKinds`, `WithSpecials` and `WithSave`, and `encode.Options` has `WithDocSep` and `WithOutDir`.

## 6. GPT-2 124M

1. Write the GPT-2 model file and the GPT-2 vocabulary file (in the `nanogpt_go` folder):

   ```bash
   ./nanogpt_go weights --gpt2=gpt2 --out=out-gpt2/ckpt.bin
   ./nanogpt_go vocab --gpt2
   ```

   The `weights` command downloads `model.safetensors` of the model from Hugging Face (548 MB), and checks its SHA-256.
   It keeps the download in the user cache folder (`--cache=<folder>` changes it).
   The file `model.safetensors.sha256` keeps the SHA-256, the size and the time of the download.
   If the size and the time do not change, the next run does not read the file again to check it.
   The model file has 124,439,808 parameters (498 MB).
   It is the same as the file of `python tools/export.py weights --gpt2 gpt2`, byte for byte.
   For the larger models, use `--gpt2=gpt2-medium`, `gpt2-large` or `gpt2-xl`.

2. Prepare OpenWebText (section 2), then measure the loss with the settings of `config/eval_gpt2.py`:

   ```bash
   ./nanogpt_go train --preset=eval_gpt2 --out_dir=out-gpt2-eval
   ```

   The evaluation needs approximately 1.5 GiB of memory.
   With `--eval_iters=500`, it does 500 batches on each split.
   On our Jetson Orin Nano (6 threads), this takes approximately 5 hours.
   For a fast test, set `--eval_iters=2`.

3. Write text:

   ```bash
   ./nanogpt_go sample --init_from=out-gpt2/ckpt.bin \
     --start="Hello, I am a language model," --num_samples=3 --max_new_tokens=200
   ```

   The program changes the prompt into GPT-2 tokens. The token ids are the same as those of `tiktoken`.
   If you do not give `--start`, the text starts from a new line, as in `sample.py`.
   To give token ids in place of text, use `--start_ids`, for example `--start_ids=15496,11`.
   On our Jetson Orin Nano, 3 samples of 200 tokens take approximately 135 seconds.

   `--top_k` (default 200) keeps only the most probable tokens for each new token.
   `--top_p` then keeps the smallest set of the most probable tokens that has a sum of at least `top_p` of the probability, as `top_p` of Hugging Face `transformers`.
   It always keeps one token or more. The default 1 keeps all tokens.
   On our Jetson Orin Nano, `--top_p=0.9` adds approximately 0.7 ms to each token with `--top_k=0`, and no measurable time with `--top_k=200`.

   `--repetition_penalty` changes the logits of the tokens that are already in the prompt or in the text, as `repetition_penalty` of Hugging Face `transformers`.
   A logit `v` less than 0 becomes `v * p`. A different logit becomes `v / p`.
   A value more than 1, for example 1.2, gives fewer repeated tokens. The default 1 changes nothing.
   The penalty comes before the temperature, `--top_k` and `--top_p`.
   On our Jetson Orin Nano, it adds approximately 2 µs to each token after 1,000 different tokens.

   `sample` writes the text of each token when the token is ready. Thus, the text comes while the model writes it.
   When a token ends inside a UTF-8 character, the bytes of that character wait for the next token.
   In Go code, `gpt.GenerateOptions.WithToken` gives each new token to your function.

   With `--num_samples` more than 1, the prompt runs only one time. The next samples use the KV cache of the prompt and its last logits. The text is the same as with a new run of the prompt for each sample.
   After a context shift (`--ctx_shift`) the cache does not have the prompt. Then the next sample runs the prompt again.

   With `--batch` more than 1, `sample` writes that number of samples at the same time: each step of the model gives one new token for each sample.
   A step with more samples takes more time, but less time than one step for each sample. Thus, the samples are ready sooner.
   The samples take their tokens from the same random source in turn. Thus, the text is not the same as with `--batch=1` (the default), but the same seed gives the same text again.
   The text of a batch comes when all the samples of the batch end.

CAUTION: Training of GPT-2 124M with batch 8 and block 1024 needs more than 15 GB (14.3 GiB) of memory.
A device with 8 GB of memory can only evaluate the model and write text with it.

### 6.1 Results

The results on our Jetson Orin Nano 8 GB, with the settings of `config/eval_gpt2.py` (1,000 batches):

| Run | Train loss | Val loss | Time |
|---|---|---|---|
| nanogpt_go, CPU (`neon`, 6 threads) | 3.1001 | 3.1209 | 4 h 58 min |
| nanoGPT in PyTorch, GPU (float32) | 3.1066 | 3.1245 | 13 min 42 s |
| nanoGPT README | 3.11 | 3.12 | |

Our `val.bin` comes from `prepare --dataset=openwebtext` (section 2).
It has different documents than the `val.bin` of `prepare.py`.
Go and PyTorch also use different random batches.
Thus, the losses agree only within the noise of the batches.

## 7. Load a nanoGPT model

To use a model that `train.py` trained, change its `ckpt.pt` into a model file:

```bash
./nanogpt_go weights --ckpt=../nanogpt/out-shakespeare-char/ckpt.pt \
  --out=out-shakespeare-char/ckpt.bin
./nanogpt_go sample --out_dir=out-shakespeare-char
```

The `weights` command reads the PyTorch file without Python. It changes float16 and bfloat16 tensors into float32.
The model file is the same as the file of `python tools/export.py weights --ckpt`, byte for byte.

With `--top_k=1`, the Go text is the same as the PyTorch text, byte for byte.
To get the PyTorch text, use `python tools/export.py greedy --ckpt <ckpt.pt>`.

### 7.1 GGUF files for llama.cpp

GGUF is the model file format of llama.cpp. The `gguf` command writes a model file as a GGUF file:

```bash
./nanogpt_go gguf --model=out-gpt2/ckpt.bin --vocab=vocab/gpt2.bin --out=gpt2-q8_0.gguf --type=q8_0
```

- `--type` sets the type of the matrices: `f32` (the default), `f16`, `q8_0`, `q4_0` or `q1_0`.
  `q1_0` keeps only the sign of each weight and one scale for 128 weights. It needs a width (`n_embd`) that is a multiple of 128.
  The layernorms, the biases and the position embedding stay `f32`.
  With `q4_0` and `q1_0`, the token table (`token_embd`, also the output layer) stays `q8_0`. llama.cpp also keeps the output layer in more bits.
- The default vocabulary is `vocab/<dataset>.bin`, as for `sample`.
- The default output file is the model file with the extension `.gguf`.
- `--show=FILE` writes the keys and the tensors of a GGUF file.
- The global option `--threads=N` sets the number of CPU cores for the conversion, for example `./nanogpt_go --threads=2 gguf --model=out-gpt2/ckpt.bin`.
  The default is all cores. The file is the same for each number of cores.
  `sample` and `train` also use this option when they read a model.

The file has the architecture `gpt2` of llama.cpp. Thus, the programs of llama.cpp can use it, for example:

```bash
llama-completion -m gpt2-q8_0.gguf -p "The city council" -n 30
llama-perplexity -m gpt2-q8_0.gguf -f input.txt -c 1024
llama-quantize gpt2-f32.gguf gpt2-q4_k_m.gguf Q4_K_M
```

llama.cpp can encode a text only with these vocabularies: `bytebpe`, `gpt4bpe` and the GPT-2 vocabulary.
For the other tokenizers, the file has the tokenizer `none`. llama.cpp then reads the weights, but it cannot encode a text.

The `sample` command reads a GGUF file if the name ends with `.gguf`. The file can also come from `llama-quantize`:

```bash
./nanogpt_go sample --init_from=gpt2-q4_k_m.gguf --start="The city council" --num_samples=1
```

- `sample` reads the types F32, F16, BF16, Q1_0, Q4_0, Q4_1, Q5_0, Q5_1, Q8_0, Q2_K, Q3_K, Q4_K, Q5_K and Q6_K.
- The Q8_0, Q4_0 and Q1_0 matrices stay quantized in memory. The matrix products use them directly.
  The matrices of the other quantized types change into Q8_0. The F32, F16 and BF16 matrices change into float32.
- `--quant=f32` changes all values into float32. `--quant=q8_0`, `q4_0` or `q1_0` quantizes the matrices of a float model, also of a model file of nanogpt_go.
  With `q4_0` and `q1_0`, the token table stays Q8_0, as in the `gguf` command.
- The vocabulary comes from the file: the key `nanogpt_go.vocab`, or the tokens and the merge rules of a byte-level BPE.
  The merge rules must make the tokens in the order of their ids, as in GPT-2.
- The file must have the architecture `gpt2`. Other architectures, for example Llama, are not available.

We checked the GGUF files with llama.cpp:

- llama.cpp and nanogpt_go give the same token ids for a text of 20 KB, with the vocabularies `bytebpe`, `gpt4bpe` and GPT-2.
- With `f32` matrices, `llama-perplexity` and nanogpt_go give the same perplexity: the difference is less than 0.01%. llama.cpp uses the tanh form of GELU. nanogpt_go uses the exact form.
- The `q8_0` file of nanogpt_go is the same, byte for byte, as the `q8_0` file that `llama-quantize` makes from the `f32` file.

We measured the global option `--int8` on our Jetson Orin Nano (6 threads, power mode MAXN SUPER, the memory clock fixed at 3199 MHz) with GPT-2 124M,
on 2026-12-26 at commit edea320 (the mean of 2 runs). The test `TestModelReadme` in `gpt/model_test.go` gives the speeds and the losses of the tables.
The speed is in tokens per second. "One token" is a forward pass with one token. "Prompt 16" is a forward pass over 16 tokens.
"Loss" is the mean loss of the next token for 400 windows of 16 tokens of `testdata/readme.txt`.
The `f16` row uses a GGUF file with F16 matrices. `sample` changes F16 into float32 when it reads the file.
"RAM" is the largest resident memory of the `sample` process for one sample: 64 new tokens after a prompt of one token, and 4 new tokens after the text of `testdata/readme.txt` (the model sees the last 1,024 tokens, the full context).

| Matrices | Memory of the weights | RAM, 64 tokens | RAM, 1,024 tokens | One token | One token, `--int8` | Prompt 16 | Prompt 16, `--int8` | Loss | Loss, `--int8` |
|---|---|---|---|---|---|---|---|---|---|
| `f32` | 474 MB | 589 MB | 741 MB | 57 | 57 | 381 | 375 | 5.306 | 5.306 |
| `f16` | 474 MB | 549 MB | 705 MB | 57 | 56 | 377 | 383 | 5.306 | 5.306 |
| `q8_0` | 153 MB | 178 MB | 319 MB | 77 | 196 | 378 | 890 | 5.315 | 5.286 |
| `q4_0` | 123 MB | 141 MB | 275 MB | 81 | 262 | 371 | 753 | 5.361 | 5.338 |
| `q1_0` | 95 MB | 94 MB | 241 MB | 106 | 270 | 384 | 528 | 11.11 | 11.15 |

The earlier measurement (2026-12-24, commit b702c40, the mean of 2 runs), with the same method:

| Matrices | One token | One token, `--int8` | Prompt 16 | Prompt 16, `--int8` |
|---|---|---|---|---|
| `f32` | 57 | 58 | 381 | 383 |
| `f16` | 56 | 57 | 374 | 378 |
| `q8_0` | 77 | 190 | 380 | 783 |
| `q4_0` | 80 | 254 | 363 | 684 |
| `q1_0` | 106 | 256 | 369 | 498 |

The result shows these points:

- `--int8` has no effect on `f32` and `f16`, because their matrices are float32 values.
- With `--int8`, one token is 2.5 to 3.2 times faster.
- Without `--int8`, a prompt of 16 tokens is almost as fast with quantized matrices as with `f32`. For 2 tokens or more (4 for `q1_0`), the CPU decodes 4 rows of a quantized matrix one time into float32 values, and then uses them for all tokens. The CPU reads fewer bytes from the memory than with `f32`.
- For a prompt of 16 tokens, `--int8` is 2.4 times faster with `q8_0`, 2.0 times faster with `q4_0`, and 1.4 times faster with `q1_0`.
- The weights stay quantized in memory. `--int8` changes only the inputs of the matrix products into 8-bit values: for GPT-2, 864 bytes for each token in place of 3,072 bytes.
- `--int8` changes the loss by less than 0.05.
- In the `q4_0` and `q1_0` rows, the token table (also the output layer, 38.6 million of the 124 million weights) stays `q8_0`. With all matrices in `q4_0`, the loss was 1.96 more. With all matrices in `q1_0`, the loss was 6.45 more. The token table in `q8_0` costs 19 MB for `q4_0` and 36 MB for `q1_0`.
- `q4_0` is now almost as good as `f32`. `q1_0` still makes GPT-2 124M much worse. A model of this size needs more bits for each weight.
- The RAM is more than the memory of the weights. The process also keeps the vocabulary, the buffers of the activations, the KV cache and the free memory of the Go heap. The buffers of the activations grow with the prompt. The KV cache grows with the prompt and the new tokens (see below). For the full context, the activations need approximately 100 MB more. `--int8` keeps a second copy of the `q8_0` and `q4_0` matrices, with 4 rows in turn, as the integer dot products read them (as llama.cpp does). The `q1_0` matrices have no second copy, but their token table (`q8_0`) has one. The RAM for 64 tokens with `--int8` is 296 MB for `q8_0` (178 MB without), 220 MB for `q4_0` (141 MB) and 134 MB for `q1_0` (94 MB).
- `--int8` applies only to forward passes with few tokens: fewer than 4 tokens for each thread. A prompt of more than 24 tokens uses the float32 matrix product.

`sample` keeps a KV cache: the keys and the values of all earlier positions. The prompt runs one time. Then each new token is a forward pass of one row.
We measured the speed of writing 16 and 128 tokens after a prompt of one token, with `top_k` 200, on the same Jetson (6 threads, the same memory clock, the same date and commit), in tokens per second.
The time includes the selection of each token: approximately 0.07 ms for the 50,257 scores of GPT-2.

| Matrices | Write 16 | Write 16, `--int8` | Write 128 | Write 128, `--int8` |
|---|---|---|---|---|
| `f32` | 57 | 56 | 56 | 56 |
| `f16` | 57 | 56 | 57 | 56 |
| `q8_0` | 77 | 198 | 75 | 184 |
| `q4_0` | 80 | 260 | 78 | 240 |
| `q1_0` | 106 | 265 | 103 | 246 |

The earlier measurement (2026-12-24, commit b702c40, the mean of 2 runs), with the same method:

| Matrices | Write 16 | Write 16, `--int8` | Write 128 | Write 128, `--int8` |
|---|---|---|---|---|
| `f32` | 57 | 57 | 56 | 56 |
| `f16` | 56 | 57 | 56 | 56 |
| `q8_0` | 77 | 188 | 75 | 178 |
| `q4_0` | 79 | 248 | 78 | 233 |
| `q1_0` | 105 | 256 | 101 | 240 |

The result shows these points:

- Without the KV cache, writing 128 tokens was 6 to 7 tokens/s for all types, because each new token calculated all earlier tokens again.
- Each new token is one row. Thus, `--int8` applies to all new tokens: with `q8_0`, `q4_0` and `q1_0`, writing is 2.4 to 3.3 times faster.
- Since 2027-01-02, the `neon` kernels change the quantized weights into float32 values with one table lookup for each 4 values in place of two widening steps. Writing without `--int8` is then 9% faster with `q8_0` (79.8 against 73.2 tokens/s) and 12% faster with `q4_0` (83.9 against 75.0), after a prompt of 512 tokens (the median of 5 runs). The results are the same bits. `--int8` does not use these kernels, thus its speeds do not change.
- The KV cache needs 36 KiB for each token of the sample (37.7 MB for 1,024 tokens), because it keeps float16 values (see below). Before 2026-12-26, it kept float32 values and needed 72 KiB for each token.
- After 1,024 tokens, the positions move. Then each new token calculates the full window again, as without the cache (but see `--ctx_shift` below).

The `sample` option `--ctx_size=N` sets the number of positions that the model sees, as `-c` of llama.cpp (default 0: the `block_size` of the model, 1,024 for GPT-2).
The prompt, the activations and the KV cache then use at most N positions. The text is the same as with a model of `block_size` N (`CropBlockSize`).
We measured `q4_0` with `--int8` on the same Jetson (the mean of 2 runs, 2026-12-28):

| Run | `--ctx_size` | RAM (MB) | Time (s) |
|---|---|---|---|
| 16 new tokens after `testdata/readme.txt` (longer than 1,024 tokens) | 1,024 | 377 | 26.2 |
| | 512 | 296 | 12.6 |
| | 256 | 261 | 6.6 |
| 512 new tokens after one token | 1,024 | 236 | 2.6 |
| | 256 | 331 | 103.2 |

- A prompt that is longer than the context does not use the KV cache: each new token calculates the full window. A smaller context makes this 2 to 4 times faster and needs 80 to 116 MB less RAM, but the model sees less of the prompt.
- If the text becomes longer than the context, each new token also calculates the full window. With 256 positions, 512 new tokens took 40 times longer than with 1,024 positions, and the buffers for 256 rows needed more RAM.

The `sample` option `--ctx_shift` (default off) keeps the KV cache in use when the window is full, as the "context shift" of llama.cpp.
When the window is full, the model keeps the last half of the window and calculates it again as a new prompt, at the positions 0 to N/2-1. Then the new tokens use the cache again.
GPT-2 has an embedding for each position (`wpe`). Thus the keys and the values of the kept tokens change with their new positions, and the model must calculate them again.
A prompt that is longer than the context also uses the cache: the model calculates the last N tokens of the prompt one time.
The text is then not the same as without `--ctx_shift`: after a shift, the model sees only the last half of the window. Before the window is full, the text is the same.
We measured `q4_0` with `--int8` on the same Jetson (the mean of 2 runs, 2026-12-28; 2,000 tokens without `--ctx_shift`: 1 run):

| Run | `--ctx_size` | RAM (MB) | Time (s) | RAM with `--ctx_shift` (MB) | Time with `--ctx_shift` (s) |
|---|---|---|---|---|---|
| 16 new tokens after `testdata/readme.txt` | 1,024 | 379 | 26.2 | 399 | 2.75 |
| | 256 | 262 | 6.6 | 270 | 0.89 |
| 512 new tokens after one token | 256 | 330 | 103.2 | 258 | 2.92 |
| 2,000 new tokens after one token | 1,024 | 448 | 1,592 | 326 | 12.6 |

- With `--ctx_shift`, a long prompt is 7 to 10 times faster, because the 16 new tokens use the cache. The cache needs 8 to 20 MB more RAM.
- With `--ctx_shift`, a text that is longer than the context is 35 to 126 times faster and needs 72 to 122 MB less RAM. Each shift calculates N/2 tokens again, one time for each N/2 new tokens.
- With `--kv-q8`, `--ctx_shift` has the same speed and needs 4 to 18 MB less RAM (mean of 2 runs): 16 tokens after `testdata/readme.txt` 384 MB, 2.72 s; with `--ctx_size=256` 265 MB, 0.87 s; 512 tokens with `--ctx_size=256` 254 MB, 2.89 s; 2,000 tokens 308 MB, 11.7 s.

A shift makes the text worse, because after a shift the model sees only the last half of the window.
We measured the mean loss of the first 2,048 tokens of `testdata/readme.txt` (`q4_0`, `--int8`), each token after the tokens before it, as `sample` sees them: with a full window for each token (without `--ctx_shift`), and with the shift.
The test `TestModelShiftLoss` in `gpt/model_test.go` gives these values. The table shows the tokens after the first window, because before it the two are the same:

| `--ctx_size` | Loss without `--ctx_shift` | Loss with `--ctx_shift` | Difference | Perplexity |
|---|---|---|---|---|
| 256 | 3.529 | 3.691 | +0.163 | +18 % |
| 512 | 3.339 | 3.385 | +0.046 | +5 % |
| 1,024 | 3.291 | 3.327 | +0.035 | +4 % |

- With the default context of 1,024 positions, the shift costs 4 % in perplexity, and makes a long text 126 times faster. With 256 positions, it costs 18 %.
- The Q8 cache (`--kv-q8`) gives the same loss with the shift as the float16 cache (3.691 at 256 positions).
- The test `TestGenerateShift` checks that each new token is the token of the model on the window that the shift keeps.

A long context makes each new token slower. The attention of a new token reads the keys and the values of all earlier positions. After 944 positions, this is 68 MB for each token with float32 values.
Since 2026-12-26 (commit d533e7b), the KV cache keeps the keys and the values as float16 values, as llama.cpp does by default. This halves the memory of the cache and the bytes that each new token reads.
The kernel set `go` keeps float32 values, because the conversion in Go costs more time than it saves (`q4_0`, `--int8`: 29 against 34 tokens/s after 880 tokens).

We measured the speed of writing 128 tokens after a prompt of 880 tokens of `testdata/readme.txt` with `top_k` 200, on the same Jetson (6 threads, the same memory clock, the mean of 2 runs), in tokens per second.
The time does not include the prompt. The test `TestModelContext` in `gpt/model_test.go` gives the speeds. The float32 cache is commit 5e72daa, the float16 cache is commit d533e7b.

| Matrices | float32 cache | float32 cache, `--int8` | float16 cache | float16 cache, `--int8` |
|---|---|---|---|---|
| `f32` | 48 | 48 | 53 | 52 |
| `f16` | 47 | 47 | 52 | 52 |
| `q8_0` | 61 | 117 | 70 | 147 |
| `q4_0` | 63 | 137 | 71 | 182 |
| `q1_0` | 77 | 140 | 90 | 188 |

We also measured the largest resident memory of the `sample` process for 512 new tokens after a prompt of one token, in MB (the mean of 2 runs):

| Matrices | float32 cache | float32 cache, `--int8` | float16 cache | float16 cache, `--int8` |
|---|---|---|---|---|
| `f32` | 635 | 632 | 615 | 615 |
| `f16` | 603 | 601 | 586 | 585 |
| `q8_0` | 228 | 348 | 210 | 333 |
| `q4_0` | 177 | 265 | 162 | 251 |
| `q1_0` | 142 | 179 | 123 | 162 |

The result shows these points:

- With the float16 cache, writing after a long prompt is 1.1 to 1.35 times faster. The gain is largest with `--int8`, because there the matrix products take the least time.
- With the float16 cache and `--int8`, writing after 880 tokens is approximately 1.3 times slower than after one token (`q4_0`: 182 against 240 tokens/s in the table above).
- For 512 new tokens, the float16 cache needs approximately 18 MB less RAM. For 64 new tokens, the difference is 2.3 MB, less than the noise of the measurement.
- The RAM for 1,024 tokens (the first table) does not change, because a prompt of the full window does not use the KV cache.
- The float16 values change the loss of 880 tokens through the cache by less than 0.0001 (the test `TestModelCacheLoss`, `f32` and `q4_0` without `--int8`). With `--int8`, the change is in the range of the changes that `--int8` itself makes.

Since 2026-12-27, the global option `--kv-q8` keeps the keys and the values as Q8_0 blocks: 32 int8 values and one float32 scale for each block.
This is 1.125 bytes for each value: 20.25 KiB for each token (21.2 MB for 1,024 tokens) against 36 KiB for the float16 cache.
The cache keeps the rows of each head together. The scores q · k change q into Q8_0 blocks and use the integer dot products of `--int8`.
The sum of the values multiplies each int8 value by its scale and its weight in float32.
All kernel sets (also `go`) can use the Q8 cache. It applies only if the size of a head is a multiple of 32 (GPT-2: 64). The default is the float16 cache.

We measured the speed of writing 128 tokens after a prompt of 880 tokens with the same method (the mean of 2 runs, in tokens per second).
The float16 cache is the default cache, the Q8 cache is `--kv-q8`.

| Matrices | float16 cache | float16 cache, `--int8` | Q8 cache | Q8 cache, `--int8` |
|---|---|---|---|---|
| `f32` | 52 | 53 | 54 | 55 |
| `f16` | 52 | 53 | 53 | 53 |
| `q8_0` | 69 | 149 | 71 | 158 |
| `q4_0` | 71 | 182 | 74 | 204 |
| `q1_0` | 91 | 184 | 93 | 200 |

We also measured the largest resident memory of the `sample` process for 512 new tokens after a prompt of one token, in MB (2026-12-28, the mean of 2 runs):

| Matrices | float16 cache | float16 cache, `--int8` | Q8 cache | Q8 cache, `--int8` |
|---|---|---|---|---|
| `f32` | 599 | 601 | 592 | 586 |
| `f16` | 565 | 563 | 557 | 555 |
| `q8_0` | 188 | 319 | 180 | 310 |
| `q4_0` | 149 | 235 | 143 | 228 |
| `q1_0` | 106 | 149 | 98 | 139 |

And for 1,000 new tokens, with the measurement before 2026-12-28 (float16 cache, commit cbaa5eb) in the first two columns:

| Matrices | Before | Before, `--int8` | float16 cache | float16 cache, `--int8` | Q8 cache | Q8 cache, `--int8` |
|---|---|---|---|---|---|---|
| `f32` | 662 | 662 | 613 | 617 | 598 | 599 |
| `f16` | | | 581 | 581 | 565 | 568 |
| `q8_0` | 256 | 378 | 205 | 334 | 189 | 319 |
| `q4_0` | 206 | 291 | 167 | 252 | 152 | 236 |
| `q1_0` | 152 | 207 | 123 | 165 | 106 | 148 |

The result shows these points:

- With the Q8 cache and `--int8`, writing after 880 tokens is 1.06 to 1.12 times faster (`q4_0`: 204 against 182 tokens/s). Without `--int8`, the gain is 2% to 3%.
- The attention of one new token reads fewer bytes from the memory. The benchmark `BenchmarkCachedLayers` (the attention of 12 layers after 1,024 positions, 6 threads) takes 1.2 ms with the Q8 cache against 1.6 to 1.8 ms with the float16 cache.
- The first token (the prompt of 880 tokens) takes up to 30 ms more (1.32 to 1.36 s), because the cache changes the keys and the values into Q8_0 blocks.
- With the Q8 cache, the RAM is 6 to 15 MB less for 512 new tokens and 13 to 18 MB less for 1,000 new tokens. The cache itself is 8.5 MB and 16.6 MB smaller.
- Before 2026-12-28, each new token made approximately 40 KB of garbage in the Go heap: the closures and the jobs of the parallel regions, and the matrices of the quantized layers. No garbage collection ran while the model wrote, thus the resident memory grew by approximately 40 MB for 1,000 tokens.
  Now the parallel regions use buffers that stay. The test `TestForwardCachedAllocs` makes sure that a new token makes no heap object, and the test `TestModelMemory` in `gpt/model_test.go` measures the memory of `Generate`.
  The RAM for 1,000 new tokens is 29 to 52 MB less (`q4_0`: 167 against 206 MB). The speed did not change.
- Also before 2026-12-28, `sample` did not use the Q8 cache: `Eval` set the cache back to float16 after `--kv-q8`. An earlier version of the table for 512 tokens thus showed no difference between the two caches.
- The Q8 values change the loss of 880 tokens through the cache by 0.002 to 0.003 (`f32` and `q4_0` without `--int8`). This is approximately 40 times the change of the float16 values, but less than the changes that `--int8` itself makes (-0.024 to +0.007).

Since 2027-01-01, the global option `--kv-f32` keeps the keys and the values as float32 values also with the SIMD kernels.
Thus you can compare the float32, float16 and Q8 caches with the same code, and also the Q4 (`--kv-q4`) and Q1 (`--kv-q1`) caches of 2027-01-01.
We measured them again with `TestModelContext`: the speed of writing 128 tokens after a prompt of 64, 256, 512 and 880 tokens of `testdata/readme.txt`, with `top_k` 200, in tokens per second (the mean of 2 runs).
A prompt of 1,024 tokens fills the window, thus the next token does not use the cache. After 880 + 128 tokens, the cache has 1,008 positions.
Each cell gives the float32 cache / the float16 cache (the default) / the Q8 cache / the Q4 cache / the Q1 cache.

On our Jetson Orin Nano (6 threads, the `neon` kernels, 2027-01-01):

| Matrices | 64 tokens | 256 tokens | 512 tokens | 880 tokens |
|---|---|---|---|---|
| `f32` | 58.8 / 61.0 / 61.2 / 61.2 / 61.5 | 57.8 / 59.9 / 61.0 / 60.2 / 60.6 | 54.8 / 58.6 / 60.0 / 60.1 / 60.3 | 51.0 / 56.2 / 58.8 / 58.8 / 59.2 |
| `f16` | 60.8 / 60.9 / 61.3 / 61.2 / 61.5 | 58.0 / 59.1 / 61.1 / 61.0 / 61.0 | 55.3 / 59.0 / 60.4 / 60.1 / 60.3 | 51.7 / 56.2 / 58.5 / 57.5 / 59.4 |
| `q8_0`, `--int8` | 193.0 / 205.6 / 206.7 / 208.5 / 209.3 | 175.0 / 193.3 / 198.6 / 198.8 / 200.9 | 150.1 / 183.2 / 191.8 / 191.2 / 193.5 | 128.0 / 166.3 / 172.4 / 178.8 / 181.7 |
| `q4_0`, `--int8` | 254.4 / 270.4 / 271.0 / 277.1 / 275.1 | 216.8 / 250.8 / 263.6 / 263.2 / 269.6 | 185.0 / 226.5 / 251.7 / 250.2 / 253.4 | 155.8 / 204.8 / 222.3 / 227.9 / 233.4 |
| `q1_0`, `--int8` | 255.7 / 280.1 / 284.9 / 280.6 / 289.4 | 216.7 / 257.8 / 265.4 / 272.6 / 276.0 | 188.1 / 235.8 / 253.5 / 253.1 / 259.9 | 155.4 / 209.4 / 224.4 / 232.4 / 242.9 |

We also measured the largest resident memory of the `sample` process on the Jetson for 512 and 1,000 new tokens after a prompt of one token, in MB (the mean of 2 runs, float32 / float16 / Q8 / Q4 / Q1 cache):

| Matrices | 512 new tokens | 1,000 new tokens |
|---|---|---|
| `f32` | 610 / 598 / 592 / 585 / 580 | 653 / 617 / 598 / 594 / 583 |
| `f16` | 583 / 563 / 556 / 555 / 547 | 619 / 581 / 567 / 559 / 548 |
| `q8_0`, `--int8` | 338 / 320 / 311 / 300 / 302 | 372 / 337 / 320 / 310 / 302 |
| `q4_0`, `--int8` | 256 / 238 / 227 / 220 / 220 | 290 / 253 / 237 / 229 / 219 |
| `q1_0`, `--int8` | 165 / 148 / 139 / 132 / 130 | 200 / 165 / 148 / 138 / 130 |

The result shows these points:

- The float32 cache is the slowest cache. Its loss grows with the context: after 880 tokens on the Jetson, it writes 0.74 to 0.77 times as fast as the float16 cache with the quantized matrices (`--int8`), and 0.91 to 0.92 times as fast with the `f32` and `f16` matrices. After 64 tokens, the difference is at most 9%.
- The smaller the cache, the faster the writing after a long prompt. After 880 tokens on the Jetson, the Q8 cache writes 1.04 to 1.09 times as fast as the float16 cache, the Q4 cache 1.02 to 1.11 times, and the Q1 cache 1.05 to 1.16 times.
- The Q4 and Q1 caches change the loss much more than the Q8 cache. The loss of 880 tokens through the cache changes by -0.002 to +0.007 with the Q8 cache, by +0.013 to +0.042 with the Q4 cache, and by +2.55 to +2.66 with the Q1 cache (`f32` and `q4_0` matrices, with and without `--int8`). Thus the Q1 cache is not useful for text; it is there to complete the set of kinds.
- The faster the matrix products are, the more the cache changes the speed, because the attention then takes a larger part of the time of a token.
- The first token (the prompt) takes approximately the same time with all caches, because the quantized caches change the keys and the values into blocks. After 880 tokens on the Jetson (`q4_0`, `--int8`, the mean of 4 runs), it takes 1.31 s with the float16 cache, 1.32 s with the Q8 cache, and 1.34 to 1.35 s with the Q4 and Q1 caches.
- For 1,000 new tokens, the float32 cache needs 35 to 38 MB more RAM than the float16 cache. The Q8 cache needs 14 to 19 MB less, the Q4 cache 22 to 27 MB less, and the Q1 cache 33 to 35 MB less. The calculation gives 36, 15.7, 25.9 and 32.6 MB (72, 36, 20.25, 10.125 and 3.375 KiB for each token).
- With `--batch=N`, each sample has its own cache. Thus the differences in memory are N times larger.
- The kernel set `go` keeps float32 values with the default cache: `--kv-f32` does not change it. `--kv-q8`, `--kv-q4` and `--kv-q1` work with all kernel sets.

## 8. Speed

The `bench` command measures the time of the forward pass, the backward pass and the AdamW update.
It also gives tokens per second and GFLOP/s.

```bash
./nanogpt_go bench
./nanogpt_go bench --sweep=1,2,4,6
./nanogpt_go bench --kernel_sweep=neon,go
```

`tools/bench_torch.py` measures the same model in PyTorch.

The time of one iteration of the README CPU model (4 layers, width 128, block 64, batch 12) on our Jetson Orin Nano:

| Run | ms per iteration |
|---|---|
| nanogpt_go, `neon`, 6 threads | 37.6 |
| nanogpt_go, `neon`, 1 thread | 187.6 |
| nanoGPT in PyTorch, CPU, float32, 6 threads | 71.1 |

The GPT-2 evaluation on the CPU of the same device, for each batch of 8 x 1024 tokens:

| Run | Seconds per batch | Tokens per second |
|---|---|---|
| nanogpt_go, `neon`, 6 threads | 17.9 | 457 |
| nanoGPT in PyTorch, CPU, float32 | 19.6 | 417 |

For the best speed on the Jetson, set the CPU governor to `performance`, and keep the memory clock at its maximum.
The Jetson changes the memory clock with the load (2133 or 3199 MHz in MAXN SUPER). With 2133 MHz, writing with `q4_0` and `--int8` was 22% slower.
With one thread and the `schedutil` governor, the program needs up to 24% more time.

## 9. Differences from nanoGPT

- nanogpt_go has no dropout.
- It uses float32 only.
- The attention keeps the full weight matrix. nanoGPT uses Flash Attention.
- The random batches come from the Go generator (PCG), not from `torch.randint`.
- A config file can have only simple values and imports.
- The log line shows tokens per second in place of MFU.
- `eval_only=True` also stops after the first evaluation with `init_from=resume`.
- The vocabulary comes from `vocab/<dataset>.bin`, because Go cannot read `meta.pkl`.

## 10. The files

| Folder or file | Contents |
|---|---|
| `main.go`, `internal/` | The command line. |
| `gpt/` | The model: layers, forward and backward pass, AdamW, model files, text generation. `gpt/doc.go` has the full description and the work log. |
| `simd/algo/` | The kernels: matrix products, softmax, layernorm, GELU and AdamW, in Go and in Go assembly for each CPU. |
| `simd/arch/`, `simd/gen/` | The macros of the SIMD instructions and their generator. |
| `data/` | The token files (`train.bin`, `val.bin`). |
| `tokenizer/` | The tokenizers: characters, GPT-2 BPE, SentencePiece BPE and Unigram, WordPiece, SuperBPE, GPT-4 BPE. Encoders and trainers. |
| `tokens/` | The `tokens` command. It compares the tokenizers. |
| `gguf/` | The GGUF files of llama.cpp: read, write, the tensor types, and the `gguf` command. `gguf/doc.go` has a diagram of the file format. |
| `prepare/`, `weights/` | The `prepare`, `vocab` and `weights` commands: the data sets, the vocabulary files and the model files, without Python. |
| `internal/parquet/`, `internal/download/` | A reader of the text columns of Parquet files, and the downloads with a check of the SHA-256. |
| `train/`, `sample/`, `bench/`, `check/`, `encode/` | The commands. In Go code, use `NewOptions` and `Run`, for example `train.Run(ctx, train.NewOptions("shakespeare_char").WithMaxIters(100), gpt.NewExec())`. `WithLog` sets the writer of the output of a command. `WithProgress` sets a function that gets the progress values. The name of each package starts with `github.com/thebagchi/jexp/nn/nanogpt_go/`. |
| `progress/` | The progress values of the commands: the step, the units that are done, and the total. |
| `api/nanogpt.proto` | The high-level API as gRPC services, for quick reference: one rpc for each command and for the model and tokenizer functions, with the options and their defaults. It is not compiled, and no server implements it yet. |
| `tools/export.py` | Writes the reference files and the GPT-2 token ids. It also writes the model files and the vocabulary files, to compare them with those of `weights` and `vocab`. |
| `tools/parquet_testdata.py`, `tools/ckpt_testdata.py` | Write the test files of `internal/parquet` with pyarrow, and of `weights` with PyTorch. |
| `tools/bench_torch.py` | The `bench` command in PyTorch. |
| `tools/gguf_testdata.py` | Writes the reference file of the `gguf` tests with `gguf-py`, the Python package of llama.cpp. |
| `tools/compare_tokenizers.py` | Trains and evaluates one model for each tokenizer. It needs only Python 3. |
| `tools/convention/` | Checks the code rules that the linter does not check. |
| `tools/benchcheck/`, `baseline/` | Compares the benchmarks with the baseline of each machine. |
| `tools/loopstat/` | Finds the hot loops in a CPU profile and counts the instructions of each loop. |
| `docs/` | The algorithms as pictures (SVG), with the steps in text. Start at `docs/README.md`. The other pages are in subfolders. |
| `checks/` | The reference files of the `check` command: JSON text with the settings, the start values and the PyTorch results of a small random model. |
| `out-*/ckpt.bin`, `vocab/*.bin` | Model files and vocabulary files. `weights`, `vocab`, `prepare` and `train` make them. |
| `LICENSE` | The MIT license. |

## 11. The SIMD generator

`simd/gen` writes the packages in `simd/arch`: one Go assembler macro for each intrinsic of Intel and of Arm NEON.
The repository has the output of the generator.
You need the generator only to write `simd/arch` again.
The comment of a macro gives the C declaration and the instructions, but it does not tell what the intrinsic does.
For the descriptions, refer to the Intel Intrinsics Guide and to the Arm documentation.
`simd/arch/intel/skipped.txt` lists the Intel intrinsics that have no macro, with the reason.

The comment of each Intel macro lists the CPU features of the intrinsic.
If the code of the macro needs one more feature, the comment has a line with the word CAUTION.

The generator makes sure that each macro uses all the parameters of its intrinsic.
For some constants, the compiler writes a simpler instruction without the constant. For example, `_mm_shuffle_pd(a, b, 3)` becomes `unpckhpd`.
The compiler can also write incorrect code. For example, gcc-13 does not use `a` in `_mm_mask3_fmadd_sd(a, b, c, k)`.
When the code does not use a parameter, the generator compiles the intrinsic again, first with other constants, then with clang-14.
It keeps the new code only if the code uses all the parameters and has only the instructions that the Intel data gives for the intrinsic.
For some intrinsics, the value of a constant selects the instruction. For example, `_mm_prefetch(p, 3)` is `prefetcht0` and `_mm_prefetch(p, 2)` is `prefetcht1`.
If the constant has a width of 3 bits or less, the generator writes one macro for each value, with the value at the end of the name: `SSE_MM_PREFETCH_3(p)` is `PREFETCHT0 p`.
If no compile gives such code, the intrinsic has no macro, and `skipped.txt` gives the parameter that the code does not use.

The generator reads 3 data files in `simd/gen/data/`.
The repository does not have these files, because the terms of Intel and Arm do not allow copies.

| File | Source |
|---|---|
| `intel.xml` | https://www.intel.com/content/dam/develop/public/us/en/include/intrinsics-guide/data-3-6-9.xml |
| `arm.json` | https://developer.arm.com/architectures/instruction-sets/intrinsics/data/intrinsics.json |
| `armops.json` | https://developer.arm.com/architectures/instruction-sets/intrinsics/data/operations.json |

When a data file is not there, the generator downloads it.
It checks the SHA-256 of `intel.xml` and the JSON format of the Arm files.
If the download fails, the generator stops and shows the URL and the path of the file.

CAUTION: In 2026, Arm moved its intrinsics site to support.arm.com. The two Arm URLs now give "404 Not Found". If you do not have a copy of the Arm files, use `-isa intel`. If you have a copy, keep a backup.

The generator also needs `gcc-13`, `clang-14` and `objdump` for the Intel intrinsics.
It downloads zig 0.17.1 when the `PATH` does not have it.

```bash
go run ./simd/gen -isa intel
```

## 12. Code checks

Do these checks after a change to the code:

```bash
go vet ./...
go test ./...
go test -race ./gpt/internal/ ./simd/algo/internal/
go tool golangci-lint run ./...
go tool golangci-lint run --build-tags purego ./...
go run ./tools/convention .
```

The linter must report 0 issues.
Also run the linter with `GOOS` and `GOARCH` set for linux and darwin, amd64 and arm64.
`tools/convention` also shows each function with a loop that no benchmark uses. Each function that does work on data must have a benchmark.

### 12.1 Fuzz tests

A fuzz test changes a correct file at random and gives it to a reader. The reader must give an error for a damaged file. It must not stop with a panic.
The binary file formats that the commands read have fuzz tests:

| Package | Fuzz test | The file |
|---|---|---|
| `gguf/internal` | `FuzzFile` | a GGUF file: the header, the tensors, the vocabulary and the model |
| `gpt/internal` | `FuzzLoad` | a model file (`ckpt.bin`) |
| `internal/parquet` | `FuzzFile`, `FuzzMeta`, `FuzzSnappy` | a Parquet file, its metadata, a snappy block |
| `tokenizer/internal` | `FuzzVocab` | a vocabulary file |
| `weights/internal` | `FuzzCheckpoint`, `FuzzUnpickle`, `FuzzSafe` | a `ckpt.pt` of PyTorch, its pickle, a safetensors file |

`go test ./...` runs each fuzz test only with its first inputs. To search for new inputs for one minute:

```
go test ./gguf/internal -run '^$' -fuzz '^FuzzFile$' -fuzztime 1m -fuzzminimizetime 10x
```

The option `-fuzzminimizetime 10x` is necessary: without it, Go uses up to one minute to make each new input smaller, and tests almost no inputs in that time.

### 12.2 Benchmarks

`tools/benchcheck` runs the benchmarks of each package 10 times and compares the results with the baseline of the machine.
The baseline of a machine is in `baseline/<machine>/`, one file for each package.
The name of the machine has the operating system, the architecture and the model of the CPU or the board, for example `linux-amd64-i7-12800h`.
The tokenizer benchmarks use the text in `testdata/readme.txt`. If you change this text, write the baselines of `tokenizer` and `encode` again.

```bash
go run ./tools/benchcheck                              # all packages
go run ./tools/benchcheck gpt tokenizer               # two packages
go run ./tools/benchcheck -bench=Gemm gpt              # some benchmarks only
go run ./tools/benchcheck -update gguf                 # write the baseline again
```

The tool compares the time (`sec/op`) and the heap objects (`allocs/op`) of each benchmark with `go tool benchstat`.
If a value is more than 5% worse and benchstat finds the change real (p < 0.05), the tool shows the line `slower` and the exit code is 1.
Use `-threshold` and `-alpha` to change these limits.

The tool keeps the results, the test binary and a CPU and a memory profile of each package in `-out` (default: `benchcheck` in the temporary directory).
To find the cause of a slower benchmark, open the profile:

```bash
go tool pprof -top /tmp/benchcheck/gpt.test /tmp/benchcheck/gpt.cpu
```

Run the tool before each commit that changes code that a benchmark measures.
Write the baseline again (`-update`) only when you change the speed on purpose.
On a machine with less than 12 GiB of memory, the tool sets `-short`: the benchmarks of the full GPT-2 124M model need about 5.3 GB, so they do not run.

A run of all packages takes about 70 minutes on a laptop CPU.
For a check of one change, give only the packages of the change.
Stop other programs during a run: other programs make the results less accurate, mostly for the benchmarks with many threads.

To find the hot loops of a profile, use `tools/loopstat`.
It finds each loop in the functions with the most samples and counts the instructions of the loop: loads, stores, vector, float and integer operations, branches, calls and bounds checks.
It also shows the instructions with the most samples, each with the instruction before it, because a sample often comes at the instruction after the one that waits.
The binary and the profile can come from another machine, for example a binary for linux/arm64 and a profile from the Jetson:

```bash
go run ./tools/loopstat -bin /tmp/benchcheck/gpt.test -prof /tmp/benchcheck/gpt.cpu
go run ./tools/loopstat -bin /tmp/benchcheck/gpt.test -prof /tmp/benchcheck/gpt.cpu -func Dot4 -show
```

On amd64, the disassembler of Go does not decode AVX instructions, so the counts of an assembly function with AVX are not correct.

## 13. License

nanogpt_go has the MIT license. Refer to `LICENSE`.
