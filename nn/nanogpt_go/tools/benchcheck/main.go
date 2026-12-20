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
	"flag"
	"os"

	"github.com/thebagchi/jexp/nn/nanogpt_go/tools/benchcheck/internal"
)

func main() {
	opt := internal.DefaultOptions()

	flag.StringVar(&opt.Machine, "machine", opt.Machine, "the directory in baseline/")
	flag.StringVar(&opt.Bench, "bench", opt.Bench, "run only the benchmarks that match")
	flag.StringVar(&opt.BenchTime, "benchtime", opt.BenchTime, "the -benchtime of go test")
	flag.IntVar(&opt.Count, "count", opt.Count, "the number of runs of each benchmark")
	flag.BoolVar(&opt.Short, "short", opt.Short, "leave out GPT-2 124M (needs 5.3 GB)")
	flag.BoolVar(&opt.Update, "update", opt.Update, "write the results to the baseline")
	flag.StringVar(&opt.Out, "out", opt.Out, "the directory of the results and the profiles")
	flag.Float64Var(&opt.Threshold, "threshold", opt.Threshold, "the change in % that fails")
	flag.Float64Var(&opt.Alpha, "alpha", opt.Alpha, "the p-value below which a change is real")
	flag.Parse()

	opt.Packages = flag.Args()

	os.Exit(internal.Run(os.Stdout, opt))
}
