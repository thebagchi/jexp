package core

import (
	"fmt"
	"io/fs"
	"strings"
	"text/template"
)

// RenderFS executes the template file tmpl/<name> of fsys with the data. Each package of
// the generator embeds its own templates and renders them with this function.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func RenderFS(fsys fs.FS, name string, data any) (string, error) {
	funcs := template.FuncMap{
		"join": strings.Join,
	}

	t, err := template.New(name).Funcs(funcs).ParseFS(fsys, "tmpl/"+name)
	if err != nil {
		return "", fmt.Errorf("template %s: %w", name, err)
	}

	var out strings.Builder

	if err := t.Execute(&out, data); err != nil {
		return "", fmt.Errorf("template %s: %w", name, err)
	}

	return out.String(), nil
}
