// Package data reads the token files of a data set: train.bin and val.bin of nanoGPT.
package data

import (
	"github.com/thebagchi/jexp/nn/nanogpt_go/data/internal"
)

// Tokens is a token file (train.bin or val.bin), mapped into memory.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
type Tokens = internal.Tokens

// ErrTokenFile is the error for a token file with an odd size.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
var (
	ErrTokenFile = internal.ErrTokenFile
)

// OpenTokens opens a token file (train.bin or val.bin).
//
// Example:
//
//	tokens, err := data.OpenTokens("../nanogpt/data/shakespeare/val.bin")
//	if err != nil {
//		return err
//	}
//	defer tokens.Close()
//
//	fmt.Println(tokens.Len(), "tokens, the first is", tokens.At(0))
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func OpenTokens(path string) (*Tokens, error) {
	return internal.OpenTokens(path)
}
