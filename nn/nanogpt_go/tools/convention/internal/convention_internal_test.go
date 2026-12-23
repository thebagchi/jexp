package internal

import (
	"io"
	"os"
	"path/filepath"
	"testing"
)

// VarSource has three runs of := statements (a, b; c, d in a case; e, f after an
// statement) and statements that are not runs (a multi-value :=, a blank line between).
//
// Revisions:
//   - 2026-12-19 10:31: initial creation
const (
	VarSource = `package p

func F(m map[int]int) int {
	a := 1
	b := a + 1
	v, ok := m[a]
	g := 3

	h := 4

	switch {
	case ok:
		c := 5
		d := c
		return c + d
	}

	_ = v
	e := 6
	f := e
	return b + g + h + e + f
}
`
)

// VarFixed is VarSource after -fix.
//
// Revisions:
//   - 2026-12-19 10:31: initial creation
const (
	VarFixed = `package p

func F(m map[int]int) int {
	var (
		a = 1
		b = a + 1
	)

	v, ok := m[a]
	g := 3

	h := 4

	switch {
	case ok:
		var (
			c = 5
			d = c
		)

		return c + d
	}

	_ = v

	var (
		e = 6
		f = e
	)

	return b + g + h + e + f
}
`
)

// TestVarBlocks checks that the runs of := statements are found and that -fix changes
// them into var blocks with blank lines around them.
//
// Revisions:
//   - 2026-12-19 10:31: initial creation
func TestVarBlocks(t *testing.T) {
	t.Parallel()

	file := filepath.Join(t.TempDir(), "p.go")
	if err := os.WriteFile(file, []byte(VarSource), FileMode); err != nil {
		t.Fatal(err)
	}

	found, err := CheckFile(io.Discard, file, NewOptions())
	if err != nil || !found {
		t.Fatalf("check: found %v, %v", found, err)
	}

	if _, err := CheckFile(io.Discard, file, NewOptions().WithFix(true)); err != nil {
		t.Fatal(err)
	}

	got, err := os.ReadFile(file)
	if err != nil {
		t.Fatal(err)
	}

	if string(got) != VarFixed {
		t.Errorf("fixed file:\n%s\nwant:\n%s", got, VarFixed)
	}

	if found, err := CheckFile(io.Discard, file, NewOptions()); err != nil || found {
		t.Errorf("check after the fix: found %v, %v", found, err)
	}
}
