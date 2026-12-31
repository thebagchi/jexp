// Package internal is the code of package data.
package internal

// The token files of nanoGPT (train.bin, val.bin): uint16 token ids, little-endian, with
// no header. On Linux the file is mapped into memory (mmap_linux.go), as np.memmap in
// train.py; on other systems it is read into memory (mmap_other.go).

import (
	"encoding/binary"
	"errors"
	"fmt"
	"math/rand/v2"
)

// TokenBytes is the size of one token id in a token file.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
const (
	TokenBytes = 2
)

// ErrTokenFile is the error for a token file with an odd size; ErrInput for a wrong
// argument of a method of Tokens (a position outside the file, a slice too short, no random
// source), also after Close.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
//   - 2026-12-28 13:00: ErrInput
var (
	ErrTokenFile = errors.New("token file size is not a multiple of 2")
	ErrInput     = errors.New("bad input")
)

// Tokens is an open token file.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
type Tokens struct {
	raw     []byte
	release func() error
}

// OpenTokens opens a token file.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func OpenTokens(path string) (*Tokens, error) {
	raw, release, err := MapFile(path)
	if err != nil {
		return nil, fmt.Errorf("open the tokens: %w", err)
	}

	if len(raw)%TokenBytes != 0 {
		_ = release()

		return nil, fmt.Errorf("%s: %w", path, ErrTokenFile)
	}

	return &Tokens{raw: raw, release: release}, nil
}

// Len gives the number of tokens; 0 after Close and for a nil Tokens.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
//   - 2026-12-28 13:00: 0 after Close and for a nil Tokens
func (t *Tokens) Len() int {
	if t == nil {
		return 0
	}

	return len(t.raw) / TokenBytes
}

// At gives token i; ErrInput for an i outside 0..Len-1.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
//   - 2026-12-28 13:00: ErrInput for an i outside the file
func (t *Tokens) At(i int) (int32, error) {
	if i < 0 || i >= t.Len() {
		return 0, fmt.Errorf("%w: token %d of %d", ErrInput, i, t.Len())
	}

	return int32(binary.LittleEndian.Uint16(t.raw[i*TokenBytes:])), nil
}

// Copy fills dst with the tokens from position start. It gives ErrInput for a start less than
// 0, or a dst that goes past the end of the file.
//
// Example:
//
//	ids := make([]int32, 1024)
//	if err := tokens.Copy(ids, 0); err != nil {
//		return err
//	}
//
// Benchmark: BenchmarkCopy.
//
// Revisions:
//   - 2026-12-31 22:22: initial creation
func (t *Tokens) Copy(dst []int32, start int) error {
	if start < 0 || start+len(dst) > t.Len() {
		return fmt.Errorf("%w: %d tokens from token %d of %d", ErrInput, len(dst), start,
			t.Len())
	}

	src := t.raw[start*TokenBytes : (start+len(dst))*TokenBytes]
	for i := range dst {
		dst[i] = int32(binary.LittleEndian.Uint16(src[i*TokenBytes:]))
	}

	return nil
}

// CopyTokens fills x with the first len(x) tokens of src and y with the tokens after them;
// src has len(x)+1 tokens and y at least len(x). It reads each token one time: y[j] is
// x[j+1]. The caller checks the lengths (Batch, Window).
//
// Benchmark: BenchmarkBatch, BenchmarkWindow.
//
// Revisions:
//   - 2026-12-28 13:00: initial creation (from Batch and Window)
func CopyTokens(x, y []int32, src []byte) {
	var (
		ys   = y[:len(x)]
		prev = int32(binary.LittleEndian.Uint16(src))
	)

	for j := range x {
		src = src[TokenBytes:]
		next := int32(binary.LittleEndian.Uint16(src))
		x[j], ys[j] = prev, next
		prev = next
	}
}

// Batch fills x and y with len(x)/seqLen rows, as get_batch in train.py: each row starts
// at a random position; y is x moved by one token. It gives ErrInput for a nil rng, a
// seqLen less than 1, a y shorter than x, or a Len that is not more than seqLen.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
//   - 2026-12-28 13:00: ErrInput for a wrong argument
func (t *Tokens) Batch(rng *rand.Rand, x, y []int32, seqLen int) error {
	switch {
	case rng == nil:
		return fmt.Errorf("%w: no random source", ErrInput)
	case seqLen < 1 || len(y) < len(x) || t.Len() <= seqLen:
		return fmt.Errorf("%w: %d inputs, %d targets, rows of %d tokens from %d tokens",
			ErrInput, len(x), len(y), seqLen, t.Len())
	}

	for row := range len(x) / seqLen {
		start := rng.IntN(t.Len() - seqLen)
		CopyTokens(x[row*seqLen:(row+1)*seqLen], y[row*seqLen:(row+1)*seqLen],
			t.raw[start*TokenBytes:(start+seqLen+1)*TokenBytes])
	}

	return nil
}

// Window fills x with len(x) tokens from position start, and y with the tokens after them
// (x moved by one token). It gives ErrInput for a y shorter than x, or a window that is not
// in the file: start 0 or more, start+len(x) less than Len.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
//   - 2026-12-28 13:00: ErrInput for a wrong argument
func (t *Tokens) Window(x, y []int32, start int) error {
	if len(y) < len(x) || start < 0 || start+len(x) >= t.Len() {
		return fmt.Errorf("%w: %d inputs and %d targets from token %d of %d", ErrInput,
			len(x), len(y), start, t.Len())
	}

	CopyTokens(x, y, t.raw[start*TokenBytes:(start+len(x)+1)*TokenBytes])

	return nil
}

// Close releases the memory of the file. Then the Tokens are empty (Len 0); Close can be
// called more than one time, also on the zero Tokens.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
//   - 2026-12-28 13:00: more than one time; empty after Close
func (t *Tokens) Close() error {
	if t == nil || t.release == nil {
		return nil
	}

	release := t.release
	t.raw, t.release = nil, nil

	if err := release(); err != nil {
		return fmt.Errorf("close the tokens: %w", err)
	}

	return nil
}
