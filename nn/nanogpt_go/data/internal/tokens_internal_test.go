package internal

import (
	"encoding/binary"
	"errors"
	"math/rand/v2"
	"os"
	"path/filepath"
	"slices"
	"testing"

	"github.com/thebagchi/jexp/nn/nanogpt_go/internal/must"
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
	must.OK(t, toks.Window(x, y, 5))

	if want := []int32{15, 18, 21, 24}; !slices.Equal(x, want) {
		t.Errorf("x: got %v, want %v", x, want)
	}

	if want := []int32{18, 21, 24, 27}; !slices.Equal(y, want) {
		t.Errorf("y: got %v, want %v", y, want)
	}
}

// WriteTokens writes a token file with the ids 0..n-1 and opens it; the test closes it.
//
// No benchmark: test setup.
//
// Revisions:
//   - 2026-12-28 13:00: initial creation (from TestWindow)
func WriteTokens(t *testing.T, n uint16) *Tokens {
	t.Helper()

	var (
		path = filepath.Join(t.TempDir(), "val.bin")
		raw  []byte
	)

	for id := range n {
		raw = binary.LittleEndian.AppendUint16(raw, id)
	}

	must.OK(t, os.WriteFile(path, raw, 0o600))

	toks := must.Get(OpenTokens(path)).Of(t)
	t.Cleanup(func() {
		must.OK(t, toks.Close())
	})

	return toks
}

// MisuseCases gives the calls of Tokens with a wrong argument: each must give ErrInput.
//
// Revisions:
//   - 2026-12-28 13:00: initial creation
//   - 2026-12-31 22:22: Copy
func MisuseCases() map[string]func(*Tokens) error {
	var (
		rng  = rand.New(rand.NewPCG(1, 2))
		x, y = make([]int32, 4), make([]int32, 4)
	)

	return map[string]func(*Tokens) error{
		"at -1": func(t *Tokens) error {
			_, err := t.At(-1)

			return err
		},
		"at len": func(t *Tokens) error {
			_, err := t.At(t.Len())

			return err
		},
		"batch nil rng": func(t *Tokens) error {
			return t.Batch(nil, x, y, 4)
		},
		"batch seq 0": func(t *Tokens) error {
			return t.Batch(rng, x, y, 0)
		},
		"batch short y": func(t *Tokens) error {
			return t.Batch(rng, x, y[:3], 4)
		},
		"batch seq len": func(t *Tokens) error {
			return t.Batch(rng, x, y, t.Len())
		},
		"copy -1": func(t *Tokens) error {
			return t.Copy(x, -1)
		},
		"copy past the end": func(t *Tokens) error {
			return t.Copy(x, t.Len()-3)
		},
		"window -1": func(t *Tokens) error {
			return t.Window(x, y, -1)
		},
		"window end": func(t *Tokens) error {
			return t.Window(x, y, t.Len()-len(x))
		},
		"window short y": func(t *Tokens) error {
			return t.Window(x, y[:3], 0)
		},
	}
}

// TestTokensMisuse checks that a wrong argument gives ErrInput, on an open file, after
// Close and on a nil Tokens, and that Close can be called again and on the zero Tokens.
//
// Revisions:
//   - 2026-12-28 13:00: initial creation
func TestTokensMisuse(t *testing.T) {
	t.Parallel()

	for name, call := range MisuseCases() {
		t.Run(name, func(t *testing.T) {
			t.Parallel()

			var (
				open   = WriteTokens(t, 10)
				closed = WriteTokens(t, 10)
				states = map[string]*Tokens{
					"open":   open,
					"closed": closed,
					"nil":    nil,
				}
			)

			must.OK(t, closed.Close())

			for state, toks := range states {
				if err := call(toks); !errors.Is(err, ErrInput) {
					t.Errorf("%s: got %v, want %v", state, err, ErrInput)
				}
			}
		})
	}

	must.OK(t, new(Tokens).Close())
	must.OK(t, (*Tokens)(nil).Close())
}

// TestTokensClosed checks that the good calls work before Close, that the Tokens are empty
// after Close, and that a second Close gives no error.
//
// Revisions:
//   - 2026-12-28 13:00: initial creation
func TestTokensClosed(t *testing.T) {
	t.Parallel()

	var (
		toks = WriteTokens(t, 10)
		x, y = make([]int32, 4), make([]int32, 4)
	)

	must.OK(t, toks.Window(x, y, 5))
	must.OK(t, toks.Batch(rand.New(rand.NewPCG(1, 2)), x, y, 4))

	if got := must.Get(toks.At(9)).Of(t); got != 9 {
		t.Errorf("at 9: got %d, want 9", got)
	}

	must.OK(t, toks.Close())
	must.OK(t, toks.Close())

	if got := toks.Len(); got != 0 {
		t.Errorf("len after close: got %d, want 0", got)
	}
}

// TestCopy checks that Copy gives the tokens of a part of the file.
//
// Revisions:
//   - 2026-12-31 22:22: initial creation
func TestCopy(t *testing.T) {
	t.Parallel()

	var (
		toks = WriteTokens(t, 10)
		ids  = make([]int32, 4)
	)

	must.OK(t, toks.Copy(ids, 6))

	if want := []int32{6, 7, 8, 9}; !slices.Equal(ids, want) {
		t.Errorf("got %v, want %v", ids, want)
	}
}
