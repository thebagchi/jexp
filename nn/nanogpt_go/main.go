// Command nanogpt_go is a GPT-2 model in pure Go: it follows nanoGPT and llm.c.
// The description of the model and the TODO list are in gpt/doc.go.
//
// Usage: nanogpt_go [--threads=N] [--kernels=NAME] <command> [arguments]
package main

import (
	"os"

	"github.com/thebagchi/jexp/nn/nanogpt_go/internal"
)

// main runs the command line and exits with its exit code.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func main() {
	os.Exit(internal.Run(os.Stderr, os.Args[1:]))
}
