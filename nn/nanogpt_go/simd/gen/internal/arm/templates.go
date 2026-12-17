package arm

import (
	"embed"

	"github.com/thebagchi/jexp/nn/nanogpt_go/simd/gen/internal/core"
)

// Templates holds the text templates of the files that this package writes.
var (
	//go:embed tmpl/*.tmpl
	Templates embed.FS
)

// Render executes the template file of tmpl/ with the data.
func Render(name string, data any) (string, error) {
	return core.RenderFS(Templates, name, data)
}
