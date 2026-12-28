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
	def := internal.DefaultOptions()

	// The flags, with the defaults of DefaultOptions.
	var (
		machine   = flag.String("machine", def.Machine, "the directory in baseline/")
		bench     = flag.String("bench", def.Bench, "run only the benchmarks that match")
		benchTime = flag.String("benchtime", def.BenchTime, "the -benchtime of go test")
		count     = flag.Int("count", def.Count, "the number of runs of each benchmark")
		short     = flag.Bool("short", def.Short, "leave out GPT-2 124M (5.3 GB)")
		update    = flag.Bool("update", def.Update, "write the results to the baseline")
		out       = flag.String("out", def.Out, "directory of the results and profiles")
		threshold = flag.Float64("threshold", def.Threshold, "the change in % that fails")
		alpha     = flag.Float64("alpha", def.Alpha, "a change is real below this p-value")
	)

	flag.Parse()

	opt := internal.Options{
		Root:      def.Root,
		Machine:   *machine,
		Bench:     *bench,
		BenchTime: *benchTime,
		Count:     *count,
		Short:     *short,
		Update:    *update,
		Out:       *out,
		Threshold: *threshold,
		Alpha:     *alpha,
		Packages:  flag.Args(),
	}

	os.Exit(internal.Run(os.Stdout, opt))
}
