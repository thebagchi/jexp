// Command loopstat finds the hot loops in a CPU profile and counts the instructions of each
// loop: loads, stores, vector, float and integer operations, branches, calls and bounds
// checks. It also shows the instructions with the most samples. It reads the output of
// go tool pprof -disasm, and decodes the WORD instructions (SDOT, UDOT, SMMLA, ...) that
// the disassembler of Go shows as "?" with go tool objdump. The binary and the profile can
// come from an other machine (a binary for linux/arm64 on an amd64 PC).
//
//	go test -c -o /tmp/x.test ./gpt/internal
//	/tmp/x.test -test.run='^$' -test.bench=Forward -test.cpuprofile=/tmp/cpu.out
//	go run ./tools/loopstat -bin /tmp/x.test -prof /tmp/cpu.out
//	go run ./tools/loopstat -bin /tmp/x.test -prof /tmp/cpu.out -func Dot4 -show
package main

import (
	"flag"
	"os"

	"github.com/thebagchi/jexp/nn/nanogpt_go/tools/loopstat/internal"
)

func main() {
	def := internal.DefaultOptions()

	// The flags, with the defaults of DefaultOptions.
	var (
		bin    = flag.String("bin", def.Bin, "the binary of the profile")
		prof   = flag.String("prof", def.Prof, "the CPU profile")
		disasm = flag.String("disasm", def.Disasm, "a file with pprof -disasm output")
		fn     = flag.String("func", def.Func, "a regexp: only the functions that match")
		top    = flag.Int("top", def.Top, "the number of functions (most samples first)")
		least  = flag.Float64("min", def.Min, "show only what has this % of the time")
		show   = flag.Bool("show", def.Show, "show each instruction of each loop")
	)

	flag.Parse()

	opt := internal.Options{
		Bin:    *bin,
		Prof:   *prof,
		Disasm: *disasm,
		Func:   *fn,
		Top:    *top,
		Min:    *least,
		Show:   *show,
	}

	os.Exit(internal.Run(os.Stdout, opt))
}
