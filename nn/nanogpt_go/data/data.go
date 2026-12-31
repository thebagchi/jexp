// Package data reads the token files of a data set: train.bin and val.bin of nanoGPT. Batches
// come from random places (Tokens.Batch, as train.py) or are rows of whole documents
// (Tokens.NewPacker, as the dataloader of nanochat).
package data

import (
	"github.com/thebagchi/jexp/nn/nanogpt_go/data/internal"
)

// Tokens is a token file (train.bin or val.bin), mapped into memory.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
type Tokens = internal.Tokens

// Packer makes batches of whole documents from a token file (Tokens.NewPacker): each row
// starts with the start token of a document and has the largest documents that fit, from a
// buffer of 1,000; when none fits, the shortest one is cut to fill the row. Lost gives the
// part of the document tokens that the cuts remove.
//
// Revisions:
//   - 2026-12-31 17:57: initial creation
type Packer = internal.Packer

// ErrTokenFile is the error for a token file with an odd size; ErrInput for a wrong
// argument of a method of Tokens (a position outside the file, a slice too short, no random
// source), also after Close.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
//   - 2026-12-28 13:00: ErrInput
var (
	ErrTokenFile = internal.ErrTokenFile
	ErrInput     = internal.ErrInput
)

// OpenTokens opens a token file (train.bin or val.bin).
//
// Example:
//
//	tokens, err := data.OpenTokens("../nanogpt/data/shakespeare/val.bin")
//	if err != nil {
//		return err
//	}
//
//	defer tokens.Close()
//
//	first, err := tokens.At(0)
//	if err != nil {
//		return err
//	}
//
//	fmt.Println(tokens.Len(), "tokens, the first is", first)
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
//   - 2026-12-28 13:00: At gives an error
func OpenTokens(path string) (*Tokens, error) {
	return internal.OpenTokens(path)
}
