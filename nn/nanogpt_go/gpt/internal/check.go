package internal

import (
	"errors"
	"fmt"
	"math"
	"slices"
)

// The errors of a wrong use of the model: ErrInput for a wrong argument, ErrState for a
// call in a wrong state or in a wrong order. ErrStopped is the error of Generate after the
// stop channel of WithStop is closed. ErrToken is the error of Generate when the function of
// WithToken gives an error (it wraps it) or panics, and of GenerateSamples for its done
// function too.
//
// Revisions:
//   - 2026-12-28 08:30: initial creation
//   - 2026-12-28 12:00: ErrStopped
//   - 2027-01-01 09:13: ErrToken
//   - 2027-01-01 09:36: ErrToken for the done function of GenerateSamples
var (
	ErrInput   = errors.New("bad input")
	ErrState   = errors.New("wrong state")
	ErrStopped = errors.New("stopped")
	ErrToken   = errors.New("function of Generate")
)

// CheckConfig gives ErrInput if a size of cfg is less than 1, or if n_embd is not a
// multiple of n_head.
//
// Revisions:
//   - 2026-12-28 08:30: initial creation (from the panic of NewSized)
func CheckConfig(cfg Config) error {
	sizes := []int{cfg.blockSize, cfg.vocabSize, cfg.nLayer, cfg.nHead, cfg.nEmbd}
	if slices.Min(sizes) < 1 {
		return fmt.Errorf("%w: block_size %d, vocab_size %d, n_layer %d, n_head %d, "+
			"n_embd %d: each size must be 1 or more", ErrInput, cfg.blockSize,
			cfg.vocabSize, cfg.nLayer, cfg.nHead, cfg.nEmbd)
	}

	if cfg.nEmbd%cfg.nHead != 0 {
		return fmt.Errorf(
			"%w: n_embd %d is not a multiple of n_head %d",
			ErrInput,
			cfg.nEmbd,
			cfg.nHead,
		)
	}

	return nil
}

// CheckModel gives ErrState for a model that New, NewQuantized or Load did not make, such
// as the zero value of GPT.
//
// Revisions:
//   - 2026-12-28 08:30: initial creation
func CheckModel(m *GPT) error {
	if m == nil || m.cfg.vocabSize == 0 {
		return fmt.Errorf(
			"%w: a model without weights: make it with New, NewQuantized or "+
				"Load",
			ErrState,
		)
	}

	return nil
}

// CheckShape gives ErrInput if batch or seqLen is less than 1, or if seqLen is more than
// block_size.
//
// Revisions:
//   - 2026-12-28 08:30: initial creation (from the panic of Prepare)
func CheckShape(m *GPT, batch, seqLen int) error {
	if batch < 1 || seqLen < 1 || seqLen > m.cfg.blockSize {
		return fmt.Errorf("%w: batch %d, sequence length %d: each must be 1 or more, the "+
			"sequence length at most block_size %d", ErrInput, batch, seqLen,
			m.cfg.blockSize)
	}

	return nil
}

// CheckTokens gives ErrInput if ids has less than n ids, or if an id of ids[:n] is not a
// token of the vocabulary of m (0 to vocab_size-1).
//
// No benchmark: slices.Min and slices.Max, one pass each.
//
// Revisions:
//   - 2026-12-28 08:30: initial creation
func CheckTokens(m *GPT, ids []int32, n int) error {
	if len(ids) < n {
		return fmt.Errorf("%w: %d token ids, need %d", ErrInput, len(ids), n)
	}

	if n == 0 {
		return nil
	}

	lo, hi := slices.Min(ids[:n]), slices.Max(ids[:n])
	if lo < 0 || int(hi) >= m.cfg.vocabSize {
		return fmt.Errorf("%w: token ids %d to %d, the vocabulary has the ids 0 to %d",
			ErrInput, lo, hi, m.cfg.vocabSize-1)
	}

	return nil
}

// CheckTrain gives ErrQuantized if m is quantized: op (for example "Backward") needs the
// float32 weights.
//
// Revisions:
//   - 2026-12-19 10:31: initial creation (MustTrain)
//   - 2026-12-28 08:00: a function, not a method (not public API)
//   - 2026-12-28 08:30: an error, not a panic (CheckTrain)
func CheckTrain(m *GPT, op string) error {
	if m.Quantized() {
		return fmt.Errorf("%w: %s needs the float32 weights", ErrQuantized, op)
	}

	return nil
}

// CheckOptions gives ErrInput for options that NewGenerateOptions cannot give: no random
// source, a negative number of new tokens or top k, a temperature that is not more than 0, a
// top p that is not in (0, 1], a repeat penalty that is not a float32 more than 0, and the
// errors of CheckBatch.
//
// Revisions:
//   - 2026-12-28 08:30: initial creation
//   - 2027-01-01 08:17: top p
//   - 2027-01-01 08:54: the repeat penalty
//   - 2027-01-01 16:04: the batch (CheckBatch)
func CheckOptions(opt GenerateOptions) error {
	switch {
	case opt.rng == nil:
		return fmt.Errorf("%w: no random source: make the options with NewGenerateOptions",
			ErrInput)
	case opt.maxNewTokens < 0 || opt.topK < 0:
		return fmt.Errorf(
			"%w: max_new_tokens %d, top_k %d: each must be 0 or more",
			ErrInput,
			opt.maxNewTokens,
			opt.topK,
		)
	case !(opt.temperature > 0):
		return fmt.Errorf("%w: temperature %v: it must be more than 0", ErrInput,
			opt.temperature)
	case !(opt.topP > 0 && opt.topP <= 1):
		return fmt.Errorf("%w: top_p %v: it must be more than 0 and at most 1", ErrInput,
			opt.topP)
	case !(float32(opt.penalty) > 0 && opt.penalty <= math.MaxFloat32):
		return fmt.Errorf("%w: repetition_penalty %v: it must be more than 0 (a float32)",
			ErrInput, opt.penalty)
	}

	return CheckBatch(opt)
}

// CheckBatch gives ErrInput for a negative batch, or a batch with the function of WithToken
// (the tokens of the samples of a batch come together).
//
// Revisions:
//   - 2027-01-01 16:04: initial creation
func CheckBatch(opt GenerateOptions) error {
	switch {
	case opt.batch < 0:
		return fmt.Errorf("%w: a batch of %d samples: it must be 0 or more", ErrInput,
			opt.batch)
	case opt.batch > 1 && opt.onToken != nil:
		return fmt.Errorf("%w: a batch of %d samples with a token function: use the done "+
			"function of GenerateSamples", ErrInput, opt.batch)
	}

	return nil
}
