//go:build amd64

package internal

// TransposeTileAlias is the columns of a tile of TransposeTiles when the rows of dst are a
// multiple of TransposeAliasBytes apart. On the PC 8 columns are the fastest: 3072x768 at
// 10.3 GB/s, against 4.0 for 16 and 32 columns.
//
// Revisions:
//   - 2026-12-30 18:52: initial creation
const (
	TransposeTileAlias = 8
)
