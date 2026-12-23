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

// ErrTokenFile is the error for a token file with an odd size.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
var (
	ErrTokenFile = errors.New("token file size is not a multiple of 2")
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

// Len gives the number of tokens.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func (t *Tokens) Len() int {
	return len(t.raw) / TokenBytes
}

// At gives token i.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func (t *Tokens) At(i int) int32 {
	return int32(binary.LittleEndian.Uint16(t.raw[i*TokenBytes:]))
}

// Batch fills x and y with len(x)/seqLen rows, as get_batch in train.py: each row starts
// at a random position; y is x moved by one token. Len must be more than seqLen.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func (t *Tokens) Batch(rng *rand.Rand, x, y []int32, seqLen int) {
	for row := range len(x) / seqLen {
		start := rng.IntN(t.Len() - seqLen)
		xs, ys := x[row*seqLen:(row+1)*seqLen], y[row*seqLen:(row+1)*seqLen]

		for j := range seqLen {
			xs[j] = t.At(start + j)
			ys[j] = t.At(start + j + 1)
		}
	}
}

// Window fills x with len(x) tokens from position start, and y with the tokens after them
// (x moved by one token). start+len(x) must be less than Len.
//
// Revisions:
//   - 2026-12-18 17:32: initial creation
func (t *Tokens) Window(x, y []int32, start int) {
	for j := range x {
		x[j] = t.At(start + j)
		y[j] = t.At(start + j + 1)
	}
}

// Close releases the memory of the file.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func (t *Tokens) Close() error {
	if err := t.release(); err != nil {
		return fmt.Errorf("close the tokens: %w", err)
	}

	return nil
}
