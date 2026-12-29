package internal

import (
	"errors"
	"os"
	"path/filepath"
	"slices"
	"testing"

	"github.com/thebagchi/jexp/nn/nanogpt_go/gpt"
	"github.com/thebagchi/jexp/nn/nanogpt_go/internal/must"
	"github.com/thebagchi/jexp/nn/nanogpt_go/tokenizer"
)

// TestExportMisuse checks that Export gives ErrModel, not a panic, for a nil, closed or zero
// model and for a nil or empty vocabulary, and that it writes no file then.
//
// Revisions:
//   - 2026-12-29 09:00: initial creation
func TestExportMisuse(t *testing.T) {
	t.Parallel()

	var (
		vocab  = SmallVocab(t)
		cfg    = gpt.NewConfig(16, vocab.Size()).WithLayers(1, 1, BlockLen)
		good   = must.Get(gpt.New(cfg)).Of(t)
		closed = must.Get(gpt.New(cfg)).Of(t)
	)

	must.Close(t, good)
	must.OK(t, closed.Close())

	for _, c := range []struct {
		name  string
		model *gpt.GPT
		vocab *tokenizer.Vocab
	}{
		{"nil model", nil, vocab},
		{"closed model", closed, vocab},
		{"zero model", new(gpt.GPT), vocab},
		{"nil vocabulary", good, nil},
		{"empty vocabulary", good, new(tokenizer.Vocab)},
	} {
		path := filepath.Join(t.TempDir(), "model.gguf")

		if err := Export(
			c.model,
			c.vocab,
			NewExportOptions(path),
		); !errors.Is(
			err,
			ErrModel,
		) {
			t.Errorf("%s: got %v, want %v", c.name, err, ErrModel)
		}

		if _, err := os.Stat(path); !errors.Is(err, os.ErrNotExist) {
			t.Errorf("%s: a file was written (%v)", c.name, err)
		}
	}
}

// SmallFile writes a file with a key of strings and one F32 tensor, and opens it; the test
// closes it.
//
// Revisions:
//   - 2026-12-29 09:00: initial creation
func SmallFile(t *testing.T) *File {
	t.Helper()

	var (
		path = filepath.Join(t.TempDir(), "small.gguf")
		b    = NewBuilder()
	)

	b.Set("a.strings", []string{"x", "yz"})
	must.OK(t, b.AddTensor("t", []int{BlockLen}, TypeF32, make([]float32, BlockLen)))
	must.OK(t, b.Write(path))

	g := must.Get(Open(path)).Of(t)
	t.Cleanup(func() {
		must.OK(t, g.Close())
	})

	return g
}

// TestFileCopies checks that a change of the results of Tensors, Value and Strings does
// not change the file.
//
// Revisions:
//   - 2026-12-29 09:00: initial creation
func TestFileCopies(t *testing.T) {
	t.Parallel()

	var (
		g          = SmallFile(t)
		none       Tensor
		value, ok1 = g.Value("a.strings")
		list, ok2  = g.Strings("a.strings")
	)

	if !ok1 || !ok2 {
		t.Fatal("no key a.strings")
	}

	g.Tensors()[0] = none
	list[1] = "changed"

	if s, ok := value.([]string); ok {
		s[0] = "changed"
	}

	if got := g.Tensors()[0].Name(); got != "t" {
		t.Errorf("tensor 0: got %q, want \"t\"", got)
	}

	if got, _ := g.Strings("a.strings"); !slices.Equal(got, []string{"x", "yz"}) {
		t.Errorf("a.strings: got %q, want [x yz]", got)
	}
}

// TestCloneValue checks that CloneValue copies the slices in an []any, and gives the other
// values as they are.
//
// Revisions:
//   - 2026-12-29 09:00: initial creation
func TestCloneValue(t *testing.T) {
	t.Parallel()

	var (
		inner  = []int32{1, 2}
		copied = CloneValue([]any{inner})
	)

	if list, ok := copied.([]any); ok {
		if s, ok := list[0].([]int32); ok {
			s[0] = 9
		}
	}

	if inner[0] != 1 || CloneValue(uint32(7)) != uint32(7) || CloneValue(nil) != nil {
		t.Errorf("inner %v: CloneValue does not copy the slices in an []any", inner)
	}
}

// TestFileClose checks that a second Close and Close of a nil File give nil, and that the
// tensor data gives os.ErrClosed after Close while the keys and the tensor list stay.
//
// Revisions:
//   - 2026-12-29 09:00: initial creation
func TestFileClose(t *testing.T) {
	t.Parallel()

	g := SmallFile(t)

	must.OK(t, g.Close())
	must.OK(t, g.Close())
	must.OK(t, (*File)(nil).Close())

	if _, err := g.ReadTensor("t"); !errors.Is(err, os.ErrClosed) {
		t.Errorf("ReadTensor: got %v, want %v", err, os.ErrClosed)
	}

	if _, _, err := g.RawTensor("t"); !errors.Is(err, os.ErrClosed) {
		t.Errorf("RawTensor: got %v, want %v", err, os.ErrClosed)
	}

	if len(g.Tensors()) != 1 || len(g.Keys()) == 0 {
		t.Errorf("after Close: %d tensors, %d keys", len(g.Tensors()), len(g.Keys()))
	}
}
