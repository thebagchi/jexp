package x86

import (
	"fmt"
	"go/format"
	"path/filepath"
	"sort"

	"github.com/thebagchi/jexp/nn/nanogpt_go/simd/gen/internal/core"
)

// WriteCalls writes into dir, the directory of the headers, the calls of the macros
// (calls_amd64.s and its Go declarations), so that the build of the package assembles
// every macro.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
//   - 2026-12-24 00:04: asmfmt, the format of the assembly files
func WriteCalls(dir string, checks []MacroCheck) error {
	paths, err := core.Glob(filepath.Join(dir, "*.h"))
	if err != nil {
		return err
	}

	headers := make([]string, len(paths))
	for i, p := range paths {
		headers[i] = filepath.Base(p)
	}

	sort.Strings(headers)

	calls := make([]core.CallView, len(checks))
	for i, c := range checks {
		calls[i] = core.NewCallView("Check"+c.macro.name, c.macro.name, c.call)
	}

	view := core.NewCallsView(headers, calls)

	for _, f := range []string{"calls_amd64.s", "calls_amd64.go"} {
		text, err := Render(f+".tmpl", view)
		if err != nil {
			return err
		}

		code := []byte(text)

		if filepath.Ext(f) == ".go" {
			if code, err = format.Source(code); err != nil {
				return fmt.Errorf("format %s: %w", f, err)
			}
		}

		if err := core.WriteOutput(filepath.Join(dir, f), code); err != nil {
			return err
		}
	}

	return nil
}
