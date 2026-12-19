// Command convention checks the code conventions of go.md that no linter of .golangci.yml
// checks: a block (a function body, a struct type, ...) is never on one line, and two or
// more local variables that get a value one after the other (name := value) are in one
// var block. With -fix it puts each such block on lines of its own and changes each such
// run of := statements into a var block.
package main

import (
	"flag"
	"os"

	"github.com/thebagchi/jexp/nn/nanogpt_go/tools/convention/internal"
)

func main() {
	var (
		fix = flag.Bool(
			"fix",
			false,
			"change the files: blocks on lines of their own, var blocks",
		)
		all = flag.Bool("generated", false, "check the generated files too")
	)

	flag.Parse()

	opt := internal.NewOptions().WithFix(*fix).WithGenerated(*all)
	os.Exit(internal.Run(os.Stdout, flag.Args(), opt))
}
