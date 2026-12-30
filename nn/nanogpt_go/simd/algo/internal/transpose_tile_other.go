//go:build !amd64

package internal

// TransposeTileAlias is the columns of a tile of TransposeTiles when the rows of dst are a
// multiple of TransposeAliasBytes apart. On the kit 16 columns are the fastest: 3072x768 at
// 3.9 GB/s, against 3.0 for 8 columns and 3.5 for 32.
//
// Revisions:
//   - 2026-12-30 18:52: initial creation
const (
	TransposeTileAlias = 16
)
