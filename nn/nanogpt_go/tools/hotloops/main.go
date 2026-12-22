// Command hotloops finds the hot loops in a CPU profile and counts the instructions of each
// loop: loads, stores, vector, float and integer operations, branches, calls and bounds
// checks. It also shows the instructions with the most samples. It reads the output of
// go tool pprof -disasm, and decodes the WORD instructions (SDOT, UDOT, SMMLA, ...) that
// the disassembler of Go shows as "?" with go tool objdump. The binary and the profile can
// come from an other machine (a binary for linux/arm64 on an amd64 PC).
//
//	go test -c -o /tmp/x.test ./gpt/internal
//	/tmp/x.test -test.run='^$' -test.bench=Forward -test.cpuprofile=/tmp/cpu.out
//	go run ./tools/hotloops -bin /tmp/x.test -prof /tmp/cpu.out
//	go run ./tools/hotloops -bin /tmp/x.test -prof /tmp/cpu.out -func Dot4 -show
package main

import (
	"flag"
	"os"

	"github.com/thebagchi/jexp/nn/nanogpt_go/tools/hotloops/internal"
)

func main() {
	opt := internal.DefaultOptions()

	flag.StringVar(&opt.Bin, "bin", opt.Bin, "the binary of the profile")
	flag.StringVar(&opt.Prof, "prof", opt.Prof, "the CPU profile")
	flag.StringVar(&opt.Disasm, "disasm", opt.Disasm, "a file with pprof -disasm output")
	flag.StringVar(&opt.Func, "func", opt.Func, "a regexp: only the functions that match")
	flag.IntVar(&opt.Top, "top", opt.Top, "the number of functions (most samples first)")
	flag.Float64Var(&opt.Min, "min", opt.Min, "show only what has this % of the time or more")
	flag.BoolVar(&opt.Show, "show", opt.Show, "show each instruction of each loop")
	flag.Parse()

	os.Exit(internal.Run(os.Stdout, opt))
}
