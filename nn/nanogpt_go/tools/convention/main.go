// Command convention checks the code conventions that no linter of .golangci.yml
// checks: a block (a function body, a struct type, ...) is never on one line. With -fix
// it puts each such block on lines of its own.
package main

import (
	"flag"
	"os"

	"github.com/thebagchi/jexp/nn/nanogpt_go/tools/convention/internal"
)

func main() {
	fix := flag.Bool("fix", false, "put each block that is on one line on lines of its own")
	all := flag.Bool("generated", false, "check the generated files too")

	flag.Parse()

	opt := internal.NewOptions().WithFix(*fix).WithGenerated(*all)
	os.Exit(internal.Run(os.Stdout, flag.Args(), opt))
}
