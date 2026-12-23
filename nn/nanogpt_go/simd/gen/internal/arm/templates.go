package arm

import (
	"embed"

	"github.com/thebagchi/jexp/nn/nanogpt_go/simd/gen/internal/core"
)

// Templates holds the text templates of the files that this package writes.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
var (
	//go:embed tmpl/*.tmpl
	Templates embed.FS
)

// Render executes the template file of tmpl/ with the data.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func Render(name string, data any) (string, error) {
	return core.RenderFS(Templates, name, data)
}
