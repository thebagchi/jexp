// Command benchcheck runs the benchmarks of each package (-count=10, -benchmem, a CPU and a
// memory profile) and compares the results with the baseline of the machine in
// baseline/<machine>/<package>.txt. A benchmark that is slower, or that makes more heap
// objects, by more than -threshold percent (p < -alpha) is an error: the exit code is 1.
// With -update it writes the results to the baseline instead. Run it in the directory
// nanogpt_go; the arguments are package directories (all packages with benchmarks when
// there is none).
//
//	go run ./tools/benchcheck                 # all packages, compare
//	go run ./tools/benchcheck gpt tokenizer   # two packages
//	go run ./tools/benchcheck -update gguf    # a new baseline for gguf
package main

import (
	"os"

	"github.com/thebagchi/jexp/nn/nanogpt_go/tools/benchcheck/internal"
)

func main() {
	os.Exit(internal.Main(os.Stdout, os.Stderr, os.Args[1:]))
}
