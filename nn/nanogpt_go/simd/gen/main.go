// Command gen writes the SIMD reference of simd/arch: one Go assembler macro for each
// intrinsic of the Intel Intrinsics Guide, in one header for each CPU feature.
//
// The generator does not read the pseudocode of the guide to find the instructions of
// an intrinsic. It compiles each intrinsic with a C compiler and takes the instructions
// and the machine code that the compiler gives. A macro is correct when the Go assembler
// gives the same machine code. For the instructions that the Go assembler does not know,
// the macro writes the machine code with BYTE; zig cc is the reference assembler that
// shows where the register numbers go in that code.
//
// Usage:
//
//	gen [-intel FILE] [-arm FILE] [-armops FILE] [-out DIR] [-work DIR]
//	    [-zig CMD] [-debug NAME] [-isa intel|arm|all] [-goonly] [-hwtest]
//	    [-armhw DIR]
//
// The flow (files of gen/internal on the right):
//
//	main                     internal.Run(os.Stderr, os.Args[1:])
//	  |
//	Run                      parse the flags                          run.go,
//	  |                                                                core/options.go
//	  |
//	Generate                                                          gen.go
//	  |
//	  +-1-- LoadIntel        intel.xml: 7,146 intrinsics               x86/intel.go, xml.go
//	  |
//	  +-2-- UnitsOf          skip SVML and string literals; add the    x86/report.go,
//	  |                      VEX form of each SSE intrinsic            oracle.go
//	  |                      -> 6,973 units, one C function each
//	  |
//	  +-3-- Compile          ORACLE, in parallel by CPU feature. It    x86/compile.go
//	  |                      uses only the features of the Intel data;
//	  |                      a unit without a macro gets a second try
//	  |                      with the features of its family (Widen)
//	  |                        oracle.c.tmpl -> x.c
//	  |                        gcc-13 or clang-14 -O2 -S -> x.s
//	  |                        on errors: drop the failed functions,
//	  |                        retry, then split the group in two
//	  |                        assemble -> objdump -> code of each line
//	  |
//	  +-4-- LoadGoTable      Go assembler tests (amd64enc*.s) decoded  x86/gotable.go
//	  |                      -> Intel mnemonic to Go mnemonics
//	  |
//	  +-5-- ShapeOf          remove the moves of the calling           x86/abi.go, x86asm.go
//	  |                      convention -> core instructions, the
//	  |                      register of each parameter and of the
//	  |                      result; or fixed registers (mulx,
//	  |                      pcmpestri, ...); or why there is no macro.
//	  |                      A mask is always in a K register          x86/kmov.go
//	  |
//	  +-6-- FillCode         code of zig cc for the shapes whose       x86/bytemacro.go
//	  |                      instructions the compiler's assembler
//	  |                      does not know
//	  |
//	  +-7-- Choose           GO ASSEMBLER PROBE:                       x86/goconv.go,
//	  |                        each Go candidate (mnemonic, operand    probe.go
//	  |                        order, .BCST .Z rounding) in its own
//	  |                        TEXT of probe.s.tmpl
//	  |                        go tool asm -e, drop the rejected lines
//	  |                        go tool asm -S -> hex of each function
//	  |                        keep the candidate with the same code
//	  |
//	  |     CheckFeatures    GNU as with .arch: a macro that needs a   x86/features.go
//	  |                      feature that the Intel data does not name
//	  |                      gets a CAUTION line
//	  |
//	  +-8-- MacroOf          all core instructions have a Go form:     x86/macro.go
//	  |                      registers become parameters (a, b, k,
//	  |                      src, t0, views a_x, a_y), constants $(imm8)
//	  |
//	  +-9-- ByteMacros       some instruction has no Go form:          x86/bytemacro.go,
//	  |                                                                encode.go
//	  |                        for each field (register, constant,
//	  |                        rounding) assemble with zig cc once per
//	  |                        bit, that bit changed ({evex}, {vex3},
//	  |                        {rex} keep the length)
//	  |                        bytes that change -> a formula; check
//	  |                        it on random registers
//	  |                        -> BYTE $(0xe2 ^ (((dst)&8)<<4) ^ ...)
//	  |                        with register numbers as parameters
//	  |
//	  +-10- WriteHeaders     header.h.tmpl -> out/intel/internal/       x86/emit.go
//	  |                                         <feature>.h
//	  |                      names in capital snake case: SSE_MM_ADD_PS
//	  |
//	  +-11- RunChecks        END-TO-END CHECK, other registers:        x86/check.go
//	  |                        Go side: calls.s includes the headers
//	  |                          and calls each macro -> go tool asm
//	  |                        reference side: the same instructions
//	  |                          in Intel syntax -> gcc/clang, or
//	  |                          zig cc for BYTE macros
//	  |                        same code? -> work/check/failures.txt
//	  |
//	  +-12- WriteHeaders     only the macros that passed               emit.go
//	        WriteCalls       out/intel/internal/calls_amd64.s, .go:    x86/install.go
//	                         one Check<NAME> function for each macro,
//	                         so that go build checks every header again
//	        WriteSkipped     out/intel/skipped.txt: the intrinsics     x86/skipped.go
//	                         without a macro, and why
//
// The generator does not copy the descriptions of the data files into its output, because
// the terms of Intel and Arm do not allow copies.
//
// For NEON (-isa arm), the macros come from the instruction of each intrinsic in the Arm
// data (arm/gen.go). The Go equivalents come from the ASL of the operations in armops.json:
// the translator (arm/asl/parse.go, translate.go) gives one Go function for each
// operation, and a wrapper for each intrinsic (arm/asl/wrap.go, decode.go) sets the
// fields of the instruction and calls that function. -armhw DIR writes a test
// (arm/asl/hw.go) that compares the Go equivalents with the intrinsics of gcc on an arm64
// CPU. Put DIR beside the module, at the same path on that CPU.
package main

import (
	"os"

	"github.com/thebagchi/jexp/nn/nanogpt_go/simd/gen/internal"
)

// main runs the generator and exits with its exit code.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func main() {
	os.Exit(internal.Run(os.Stderr, os.Args[1:]))
}
