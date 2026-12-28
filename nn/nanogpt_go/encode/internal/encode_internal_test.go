package internal

import (
	"bytes"
	"encoding/binary"
	"errors"
	"io"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"testing"

	"github.com/thebagchi/jexp/nn/nanogpt_go/internal/must"
	"github.com/thebagchi/jexp/nn/nanogpt_go/tokenizer"
)

// TestEncode encodes README.md with several part sizes and goroutines, and checks that the
// tokens give the text again and that they are the tokens of the parts.
//
// Revisions:
//   - 2026-12-18 17:32: initial creation
//   - 2026-12-19 10:31: quantized matrices, Q1_0, SWAR decoders, var blocks
func TestEncode(t *testing.T) {
	t.Parallel()

	raw, err := os.ReadFile(filepath.Join("..", "..", "README.md"))
	if err != nil {
		t.Fatal(err)
	}

	text := strings.Repeat(string(raw)+"\n\n", 3)

	vocab, err := tokenizer.Train(tokenizer.KindSuperBPE, string(raw), 600)
	if err != nil {
		t.Fatal(err)
	}

	for _, workers := range []int{1, 3, 8} {
		for _, chunk := range []int{MinChunk, 5000, 1 << 20} {
			var (
				opt = NewOptions("", "", "").WithWorkers(workers).WithChunk(chunk)
				got = EncodeText(t, vocab, text, opt)
			)

			if vocab.Decode(got) != text {
				t.Errorf("workers %d, chunk %d: no round trip", workers, chunk)
			}

			want := PartTokens(t, vocab, text, chunk)
			if !slices.Equal(got, want) {
				t.Errorf("workers %d, chunk %d: other tokens", workers, chunk)
			}
		}
	}
}

// EncodeText runs Encode on a text and gives the token ids.
//
// Revisions:
//   - 2026-12-18 17:32: initial creation
func EncodeText(t *testing.T, vocab *tokenizer.Vocab, text string, opt Options) []int32 {
	t.Helper()

	var out bytes.Buffer

	j := Job{vocab: vocab, in: strings.NewReader(text), out: &out, log: io.Discard, opt: opt}

	s, err := Encode(t.Context(), j)
	if err != nil {
		t.Fatal(err)
	}

	if s.bytes != int64(len(text)) || s.tokens != int64(out.Len()/TokenBytes) {
		t.Errorf("stats %+v; want %d bytes, %d tokens", s, len(text), out.Len()/TokenBytes)
	}

	ids := make([]int32, out.Len()/TokenBytes)
	for i := range ids {
		ids[i] = int32(binary.LittleEndian.Uint16(out.Bytes()[TokenBytes*i:]))
	}

	return ids
}

// PartTokens encodes the parts of NextPart one after the other, without goroutines.
//
// Revisions:
//   - 2026-12-18 17:32: initial creation
func PartTokens(t *testing.T, vocab *tokenizer.Vocab, text string, chunk int) []int32 {
	t.Helper()

	var (
		ids   []int32
		carry []byte
		r     = strings.NewReader(text)
	)

	for {
		part, rest, err := NextPart(r, carry, chunk)

		got, encErr := vocab.Encode(part)
		if encErr != nil {
			t.Fatal(encErr)
		}

		ids = append(ids, got...)

		if err != nil {
			return ids
		}

		carry = rest
	}
}

// TestCutPoint checks the end of a part.
//
// Revisions:
//   - 2026-12-18 17:32: initial creation
func TestCutPoint(t *testing.T) {
	t.Parallel()

	cases := map[string]int{
		"ab\n\ncd\n\nef": 8,
		"ab\ncd":         3,
		"abcé":           3,
		"a":              1,
	}

	for text, want := range cases {
		if got := CutPoint([]byte(text)); got != want {
			t.Errorf("%q: got %d, want %d", text, got, want)
		}
	}
}

// PanicReader is a reader that panics, for TestEncodePanic.
//
// Revisions:
//   - 2026-12-28 11:00: initial creation
type PanicReader struct{}

// Read panics.
//
// Revisions:
//   - 2026-12-28 11:00: initial creation
func (PanicReader) Read([]byte) (int, error) {
	panic("read")
}

// TestEncodePanic checks that a panic of Split (a reader that panics) and of Work (no
// vocabulary) goes to the caller of Encode as a *safe.PanicError.
//
// Revisions:
//   - 2026-12-28 11:00: initial creation
func TestEncodePanic(t *testing.T) {
	t.Parallel()

	var (
		opt     = NewOptions("", "", "").WithWorkers(3).WithChunk(MinChunk)
		trained = must.Get(tokenizer.Train(tokenizer.KindSuperBPE, "some text", 260)).Of(t)
	)

	for name, in := range map[string]io.Reader{
		"Split": PanicReader{},
		"Work":  strings.NewReader(strings.Repeat("some text ", MinChunk)),
	} {
		vocab := trained
		if name == "Work" {
			vocab = nil
		}

		_ = must.Panic(t, func() {
			_, _ = Encode(t.Context(),
				Job{
					vocab: vocab,
					in:    in,
					out:   io.Discard,
					log:   io.Discard,
					opt:   opt,
				},
			)
		})
	}
}

// TestEncodeStop checks that Encode gives the cause of an ended context.
//
// Revisions:
//   - 2026-12-28 12:00: initial creation
func TestEncodeStop(t *testing.T) {
	t.Parallel()

	var (
		opt   = NewOptions("", "", "").WithWorkers(3).WithChunk(MinChunk)
		vocab = must.Get(tokenizer.Train(tokenizer.KindSuperBPE, "some text", 260)).Of(t)
		in    = strings.NewReader(strings.Repeat("some text ", MinChunk))
	)

	_, err := Encode(
		must.Canceled(t),
		Job{vocab: vocab, in: in, out: io.Discard, log: io.Discard, opt: opt},
	)
	if !errors.Is(err, must.ErrStop) {
		t.Errorf("error %v, want must.ErrStop", err)
	}
}
