package internal

import (
	"context"
	"errors"
	"io"
	"slices"
	"strings"
	"testing"

	"github.com/thebagchi/jexp/nn/nanogpt_go/gpt"
	"github.com/thebagchi/jexp/nn/nanogpt_go/internal/must"
	"github.com/thebagchi/jexp/nn/nanogpt_go/internal/progress"
	"github.com/thebagchi/jexp/nn/nanogpt_go/tokenizer"
)

// Writes records each call of Write (TestTokenWriter, TestRunStream); fail is the error of
// each call, nil for none.
//
// Revisions:
//   - 2027-01-01 09:13: initial creation
type Writes struct {
	parts []string
	fail  error
}

// Write records p.
//
// Revisions:
//   - 2027-01-01 09:13: initial creation
func (w *Writes) Write(p []byte) (int, error) {
	w.parts = append(w.parts, string(p))

	return len(p), w.fail
}

// TestCompleteUTF8 checks the bytes that CompleteUTF8 holds: only the start of a UTF-8
// character that the next bytes can complete.
//
// Revisions:
//   - 2027-01-01 09:13: initial creation
func TestCompleteUTF8(t *testing.T) {
	t.Parallel()

	for _, c := range []struct {
		b    string
		want int
	}{
		{"", 0},
		{"ab", 2},
		{"a\xc3", 1},
		{"a\xc3\xa9", 3},
		{"\xf0\x9f", 0},
		{"a\xf0\x9f\x98", 1},
		{"\xf0\x9f\x98\x80", 4},
		{"a\xff", 2},
		{"a\x80", 2},
		{"\x80\x80\x80", 3},
		{"\xf0\x9fa", 3},
	} {
		if got := CompleteUTF8([]byte(c.b)); got != c.want {
			t.Errorf("%q: %d, want %d", c.b, got, c.want)
		}
	}
}

// ByteVocab gives a vocabulary of the 256 bytes with the tokens "a\xc3" (256) and "\xa9b"
// (257): the character é is split between them.
//
// No benchmark: a test helper.
//
// Revisions:
//   - 2027-01-01 09:13: initial creation
func ByteVocab(tb testing.TB) *tokenizer.Vocab {
	tb.Helper()

	tokens := make([][]byte, 0, 258)
	for c := range 256 {
		tokens = append(tokens, []byte{byte(c)})
	}

	tokens = append(tokens, []byte("a\xc3"), []byte("\xa9b"))

	return must.Get(tokenizer.NewVocab(tokenizer.KindBytes, tokens)).Of(tb)
}

// TestTokenWriter checks the writes of a TokenWriter: the prompt is one write, a character
// split between tokens waits for its last byte, a byte that is not UTF-8 goes at once, Flush
// writes the start of a character that did not end, all writes together are the text of
// Decode, and a write error comes back.
//
// Revisions:
//   - 2027-01-01 09:13: initial creation
func TestTokenWriter(t *testing.T) {
	t.Parallel()

	var (
		vocab = ByteVocab(t)
		ids   = []int32{256, 257, 0xf0, 0x9f, 0x98, 0x80, 'x', 0xff, 'y', 0xe2, 0x82}
		w     Writes
		tw    = NewTokenWriter(&w, vocab)
	)

	must.OK(t, tw.Tokens([]int32{'h', 'i'}))

	for _, id := range ids {
		must.OK(t, tw.Token(id))
	}

	must.OK(t, tw.Flush())

	var (
		got  = strings.Join(w.parts, "")
		want = vocab.Decode(append([]int32{'h', 'i'}, ids...))
		cut  = []string{"hi", "a", "\u00e9b", "\U0001f600", "x", "\xff", "y", "\xe2\x82"}
	)

	if got != want || !slices.Equal(w.parts, cut) {
		t.Fatalf("writes %q (%q), want %q (%q)", w.parts, got, cut, want)
	}

	bad := NewTokenWriter(&Writes{parts: nil, fail: errTest}, vocab)
	if err := bad.Token('a'); !errors.Is(err, errTest) {
		t.Fatalf("write error: %v, want %v", err, errTest)
	}
}

// errTest is the error of the Writes of the tests.
//
// Revisions:
//   - 2027-01-01 09:13: initial creation
var (
	errTest = errors.New("test write error")
)

// TestRunStream checks that Run writes the samples in parts (each token when it is ready),
// with the same bytes as the text of Decode of Generate with the same options.
//
// Revisions:
//   - 2027-01-01 09:13: initial creation
func TestRunStream(t *testing.T) {
	t.Parallel()

	var (
		model, vocabPath = SmallModel(t)
		w                Writes
		opt              = NewOptions(model).WithVocab(vocabPath).WithSamples(2, 6).
					WithPrompt("the cat")
		ex = gpt.NewExec()
	)

	must.OK(t, Run(t.Context(), opt.WithLog(&w), ex))

	m, vocab, err := LoadModel(&opt, ex)
	must.OK(t, err)
	must.Close(t, m)
	must.OK(t, m.Apply(ex))
	m.Eval()

	var (
		prompt = must.Get(Prompt(&opt, vocab, m.Config().VocabSize())).Of(t)
		gen    = GenOptions(t.Context(), &opt)
		want   strings.Builder
	)

	for range 2 {
		ids := must.Get(m.Generate(prompt, gen)).Of(t)
		want.WriteString(vocab.Decode(ids) + "\n" + Separator + "\n")
	}

	if got := strings.Join(w.parts, ""); got != want.String() {
		t.Fatalf("text %q, want %q", got, want.String())
	}

	if len(w.parts) < 2*(1+6) {
		t.Fatalf("%d writes for 2 samples of 6 tokens: %q", len(w.parts), w.parts)
	}
}

// BenchmarkTokenWriter measures Token for the tokens of a text of 1,000 bytes with
// io.Discard (the cost of a new token without the write).
//
// Revisions:
//   - 2027-01-01 09:13: initial creation
func BenchmarkTokenWriter(b *testing.B) {
	var (
		vocab = ByteVocab(b)
		text  = strings.Repeat("a\xc3\xa9b \xf0\x9f\x98\x80 ", 100)
		ids   = must.Get(vocab.Encode(text)).Of(b)
		tw    = NewTokenWriter(io.Discard, vocab)
	)

	b.SetBytes(int64(len(text)))

	for b.Loop() {
		for _, id := range ids {
			_ = tw.Token(id)
		}
	}
}

// TestRunBatch checks Run with a batch of 3 samples: the same bytes as the text of Decode
// of GenerateSamples with the same options (each sample at the end of the batch), progress
// values 1 to 3, and with a context that ended, the cause of the context and the prompts of
// the samples that stopped, each with the separator line.
//
// Revisions:
//   - 2027-01-01 16:04: initial creation
func TestRunBatch(t *testing.T) {
	t.Parallel()

	var (
		model, vocabPath = SmallModel(t)
		w                Writes
		opt              = NewOptions(model).WithVocab(vocabPath).WithSamples(3, 6).
					WithPrompt("the cat").WithBatch(3)
		ex    = gpt.NewExec()
		steps []int64
	)

	must.OK(t, Run(t.Context(), opt.WithLog(&w).WithProgress(func(p progress.Progress) {
		steps = append(steps, p.Done())
	}), ex))

	m, vocab, err := LoadModel(&opt, ex)
	must.OK(t, err)
	must.Close(t, m)
	must.OK(t, m.Apply(ex))
	m.Eval()

	var (
		prompt = must.Get(Prompt(&opt, vocab, m.Config().VocabSize())).Of(t)
		gen    = GenOptions(t.Context(), &opt)
		seqs   = must.Get(m.GenerateSamples(prompt, 3, gen, nil)).Of(t)
		want   strings.Builder
	)

	for _, ids := range seqs {
		want.WriteString(vocab.Decode(ids) + "\n" + Separator + "\n")
	}

	if got := strings.Join(w.parts, ""); got != want.String() || !slices.Equal(steps,
		[]int64{1, 2, 3}) {
		t.Fatalf("text %q (progress %v), want %q", got, steps, want.String())
	}

	var (
		ctx, cancel = context.WithCancel(t.Context())
		stopped     strings.Builder
	)

	cancel()

	if err := Run(ctx, opt.WithLog(&stopped), ex); !errors.Is(err, context.Canceled) {
		t.Fatalf("a context that ended: %v, want %v", err, context.Canceled)
	}

	if n := strings.Count(stopped.String(), "the cat\n"+Separator+"\n"); n != 3 {
		t.Fatalf("a context that ended: %q has %d prompts, want 3", stopped.String(), n)
	}
}
