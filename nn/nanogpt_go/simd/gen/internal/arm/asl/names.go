package asl

// The names that the translator shares with the pseudocode of Intel: the logical
// operators of the pseudocode, and the names of C and Go types.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
const (
	OpAnd     = "AND"
	OpOr      = "OR"
	TypeVoid  = "void"
	CInt      = "int"
	TypInt    = "int"
	GoFloat32 = "float32"
	GoFloat64 = "float64"
	GoBF16    = "BF16"
)
