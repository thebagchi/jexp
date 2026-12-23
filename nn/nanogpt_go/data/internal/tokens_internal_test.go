package internal

import (
	"encoding/binary"
	"os"
	"path/filepath"
	"slices"
	"testing"
)

// TestWindow writes a token file and reads one window of it.
//
// Revisions:
//   - 2026-12-18 17:32: initial creation
func TestWindow(t *testing.T) {
	t.Parallel()

	path := filepath.Join(t.TempDir(), "val.bin")

	var raw []byte
	for id := range uint16(10) {
		raw = binary.LittleEndian.AppendUint16(raw, id*3)
	}

	if err := os.WriteFile(path, raw, 0o600); err != nil {
		t.Fatal(err)
	}

	toks, err := OpenTokens(path)
	if err != nil {
		t.Fatal(err)
	}

	defer func() {
		_ = toks.Close()
	}()

	x, y := make([]int32, 4), make([]int32, 4)
	toks.Window(x, y, 5)

	if want := []int32{15, 18, 21, 24}; !slices.Equal(x, want) {
		t.Errorf("x: got %v, want %v", x, want)
	}

	if want := []int32{18, 21, 24, 27}; !slices.Equal(y, want) {
		t.Errorf("y: got %v, want %v", y, want)
	}
}
