package internal

// The exact evaluation (eval_exact): all tokens of val.bin one time, in order, as
// evaluate_bpb in nanochat/loss_eval.py.

import (
	"context"
	"errors"
	"fmt"
	"io/fs"
	"math"

	"github.com/thebagchi/jexp/nn/nanogpt_go/data"
	"github.com/thebagchi/jexp/nn/nanogpt_go/tokenizer"
)

// Exact is the result of an evaluation (exact, or of random batches): the sum of the losses
// (nats) and the number of the predicted tokens; and the same for the tokens with text, with
// the number of their bytes.
//
// Revisions:
//   - 2026-12-18 17:32: initial creation
//   - 2026-12-30 09:00: also the bits per byte of the random batches (MeanLoss)
type Exact struct {
	nats     float64
	tokens   int
	textNats float64
	bytes    int
}

// Mean gives the mean loss of all predicted tokens.
//
// Revisions:
//   - 2026-12-18 17:32: initial creation
func (e Exact) Mean() float64 {
	return e.nats / float64(max(1, e.tokens))
}

// BitsPerByte gives the loss of the tokens with text in bits, divided by their bytes. It
// gives 0 without the bytes of the tokens.
//
// Revisions:
//   - 2026-12-18 17:32: initial creation
func (e Exact) BitsPerByte() float64 {
	if e.bytes == 0 {
		return 0
	}

	return e.textNats / math.Ln2 / float64(e.bytes)
}

// LoadTokenBytes reads the number of bytes of each token from the vocabulary file of the data
// set (VocabFiles: the setting vocab, or vocab/<dataset>.bin). Without that file it reads
// vocab/gpt2.bin (tokenizer.VocabPath), as VocabSize takes the size of the GPT-2 vocabulary
// then, but only for a model with the GPT-2 tokens (at least the tokens of that file, at most
// Gpt2VocabSize). Else, and without the files, it gives nil: the evaluation then gives no bits
// per byte. It runs after the model is made. With the setting vocab it writes that sample and
// gguf need the same file.
//
// Revisions:
//   - 2026-12-18 17:32: initial creation
//   - 2026-12-30 09:00: for each evaluation, not only eval_exact
//   - 2026-12-30 10:00: vocab/gpt2.bin for a data set without its own vocabulary file
//   - 2027-01-01 08:01: the setting vocab (VocabFiles)
func (t *Trainer) LoadTokenBytes() error {
	path, own := t.VocabFiles()
	if t.s.vocab != "" {
		t.Printf("vocab: %s; give it to sample and gguf with --vocab=%s\n", path, path)
	}

	v, err := tokenizer.LoadVocab(path)
	if errors.Is(err, fs.ErrNotExist) {
		t.Printf("eval: %s and %s do not exist; the log gives no bits per byte\n", own,
			path)

		return nil
	}

	if err != nil {
		return fmt.Errorf("token bytes: %w", err)
	}

	if n := t.m.Config().VocabSize(); path != own && (n < v.Size() || n > Gpt2VocabSize) {
		t.Printf("eval: %s does not exist, and the model has %d tokens, not those of %s; "+
			"the log gives no bits per byte\n", own, n, path)

		return nil
	}

	if path != own {
		t.Printf("eval: the bytes of the tokens from %s (%s does not exist)\n", path, own)
	}

	t.tokenBytes = v.TokenBytes()

	return nil
}

// ExactLoss evaluates each token of a split one time, in order: windows of block_size
// tokens, batch_size windows in each forward pass, then one shorter window for the last
// tokens. When ctx ends it stops before the next batch and gives the cause of ctx.
//
// Revisions:
//   - 2026-12-18 17:32: initial creation
//   - 2026-12-28 08:30: the errors of the model
//   - 2026-12-28 12:00: the context (stop at the next step)
//   - 2026-12-28 13:00: the errors of data.Tokens
func (t *Trainer) ExactLoss(ctx context.Context, split *data.Tokens) (Exact, error) {
	var (
		e     Exact
		n     = t.s.blockSize
		total = split.Len() - 1 // the last token has no target
	)

	for start := 0; start < total; {
		if ctx.Err() != nil {
			return e, fmt.Errorf(
				"exact loss at token %d: %w",
				start,
				context.Cause(ctx),
			)
		}

		rows := 0

		for rows < t.s.batchSize && start+n <= total {
			err := split.Window(
				t.ex[rows*n:(rows+1)*n],
				t.ey[rows*n:(rows+1)*n],
				start,
			)
			if err != nil {
				return e, fmt.Errorf("exact loss: %w", err)
			}

			rows, start = rows+1, start+n
		}

		if rows > 0 {
			if err := t.Score(&e, rows, n); err != nil {
				return e, err
			}

			continue
		}

		tail := total - start
		if err := split.Window(t.ex[:tail], t.ey[:tail], start); err != nil {
			return e, fmt.Errorf("exact loss: %w", err)
		}

		if err := t.Score(&e, 1, tail); err != nil {
			return e, err
		}

		start = total
	}

	return e, nil
}

// Score runs the model on the rows of the evaluation batch and adds the losses to e.
//
// Benchmark: BenchmarkExactLoss.
//
// Revisions:
//   - 2026-12-18 17:32: initial creation
//   - 2026-12-19 21:41: a benchmark for each function, convention check
//   - 2026-12-28 08:30: the errors of the model
//   - 2026-12-30 09:00: the sums in AddLosses
func (t *Trainer) Score(e *Exact, rows, seqLen int) error {
	_, err := t.m.Forward(t.ex[:rows*seqLen], t.ey[:rows*seqLen], rows, seqLen)
	if err != nil {
		return err
	}

	t.AddLosses(e)

	return nil
}

// AddLosses adds the losses of the last Forward (Losses, with the targets in ey) to e: all
// tokens, and the tokens with text with their bytes (tokenBytes).
//
// Benchmark: BenchmarkMeanLoss, BenchmarkExactLoss.
//
// Revisions:
//   - 2026-12-30 09:00: initial creation (from Score)
func (t *Trainer) AddLosses(e *Exact) {
	for i, loss := range t.m.Losses() {
		e.nats += float64(loss)
		e.tokens++

		if id := int(t.ey[i]); id < len(t.tokenBytes) && t.tokenBytes[id] > 0 {
			e.textNats += float64(loss)
			e.bytes += t.tokenBytes[id]
		}
	}
}

// PrintExact writes the result of an exact evaluation to the log.
//
// Revisions:
//   - 2026-12-18 17:32: initial creation
func (t *Trainer) PrintExact(e Exact) {
	if e.bytes == 0 {
		t.Printf("exact val: %s tokens, loss %.4f\n", Commas(e.tokens), e.Mean())

		return
	}

	t.Printf("exact val: %s tokens, loss %.4f, %s bytes, %.4f bits per byte\n",
		Commas(e.tokens), e.Mean(), Commas(e.bytes), e.BitsPerByte())
}
