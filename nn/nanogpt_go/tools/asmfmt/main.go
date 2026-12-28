// Command asmfmt formats the handwritten Go assembly files (.s) and their headers (.h) as
// go.md asks: spaces in place of tabs, one instruction on each line without ';', a blank
// line before each macro of more than one line, and the '\' of each macro line one space
// after the longest line of the macro. Generated files ("Code generated ... DO NOT EDIT.")
// do not change. A folder means the .s and .h files below it. Without -l and -w, asmfmt
// writes the formatted text to the output.
//
//	go run ./tools/asmfmt -l .
//	go run ./tools/asmfmt -w simd/algo/internal
//	go run ./tools/asmfmt simd/algo/internal/quant_arm64.s
package main

import (
	"flag"
	"os"

	"github.com/thebagchi/jexp/nn/nanogpt_go/tools/asmfmt/internal"
)

func main() {
	def := internal.DefaultOptions()

	// The flags, with the defaults of DefaultOptions.
	var (
		list  = flag.Bool("l", def.List, "list the files that change (exit code 1)")
		write = flag.Bool("w", def.Write, "write the format to the files")
		tab   = flag.Int("tab", def.Tab, "the columns of a tab")
	)

	flag.Parse()

	opt := internal.Options{
		Paths: flag.Args(),
		Tab:   *tab,
		List:  *list,
		Write: *write,
	}

	os.Exit(internal.Run(os.Stdout, opt))
}
