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
	"os"

	"github.com/thebagchi/jexp/nn/nanogpt_go/tools/loopstat/internal"
)

func main() {
	os.Exit(internal.Main(os.Stdout, os.Stderr, os.Args[1:]))
}
