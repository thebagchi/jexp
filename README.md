# jexp

This repository contains experiments with neural networks on small computers, for example the Jetson Orin Nano.

## Contents

| Folder | Contents |
|---|---|
| [`nn/nanogpt_go`](nn/nanogpt_go) | GPT-2 in pure Go: training, text generation and tokenizers on the CPU, with SIMD kernels for arm64 and amd64. |

## Start

You need Go 1.27 or later.

1. Get the code and build the program:

   ```bash
   git clone https://github.com/thebagchi/jexp.git
   cd jexp/nn/nanogpt_go
   go build -o nanogpt_go .
   ```

2. Compare the model with the results of PyTorch. The reference files are in the repository:

   ```bash
   ./nanogpt_go check checks/check_bias.json checks/check_nobias.json
   ```

3. Measure the speed of a training iteration on your computer:

   ```bash
   ./nanogpt_go bench
   ```

To train a model or to write text, you also need the data sets or the model files of [nanoGPT](https://github.com/karpathy/nanoGPT).
The [README of nanogpt_go](nn/nanogpt_go/README.md) gives the full procedure.

## Use the packages in your program

This repository is one Go module, `github.com/thebagchi/jexp`.
To add it to your module, run this command:

```bash
go get github.com/thebagchi/jexp@latest
```

This example splits a text into tokens:

```go
package main

import (
	"fmt"
	"log"

	"github.com/thebagchi/jexp/nn/nanogpt_go/tokenizer"
)

func main() {
	text := "the cat and the hat"

	// Make a vocabulary of at most 260 tokens from the text.
	vocab, err := tokenizer.Train(tokenizer.KindBytes, text, 260)
	if err != nil {
		log.Fatal(err)
	}

	ids, err := vocab.Encode(text)
	if err != nil {
		log.Fatal(err)
	}

	fmt.Println(ids)
	fmt.Println(vocab.Decode(ids))
}
```

## License

This repository has the MIT license. Refer to [`LICENSE`](LICENSE).
