package internal

// The truth values of the pseudocode.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
const (
	TRUE  = 1
	FALSE = 0
)

// The rounding controls of an immediate (_MM_FROUND_*), and the rounding field of MXCSR
// (_MM_ROUND_*).
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
const (
	MM_FROUND_TO_NEAREST_INT = 0x0
	MM_FROUND_TO_NEG_INF     = 0x1
	MM_FROUND_TO_POS_INF     = 0x2
	MM_FROUND_TO_ZERO        = 0x3
	MM_FROUND_CUR_DIRECTION  = 0x4
	MM_FROUND_RAISE_EXC      = 0x0
	MM_FROUND_NO_EXC         = 0x8
	MM_ROUND_NEAREST         = 0x0000
	MM_ROUND_DOWN            = 0x2000
	MM_ROUND_UP              = 0x4000
	MM_ROUND_TOWARD_ZERO     = 0x6000
	MM_ROUND_MASK            = 0x6000
	MM_MASK_MASK             = 0x1F80
)

// The compare predicates of the floats (_CMP_*), as Cmp takes them.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
const (
	CMP_EQ_OQ    = 0x00
	CMP_LT_OS    = 0x01
	CMP_LE_OS    = 0x02
	CMP_UNORD_Q  = 0x03
	CMP_NEQ_UQ   = 0x04
	CMP_NLT_US   = 0x05
	CMP_NLE_US   = 0x06
	CMP_ORD_Q    = 0x07
	CMP_EQ_UQ    = 0x08
	CMP_NGE_US   = 0x09
	CMP_NGT_US   = 0x0A
	CMP_FALSE_OQ = 0x0B
	CMP_NEQ_OQ   = 0x0C
	CMP_GE_OS    = 0x0D
	CMP_GT_OS    = 0x0E
	CMP_TRUE_UQ  = 0x0F
	CMP_EQ_OS    = 0x10
	CMP_LT_OQ    = 0x11
	CMP_LE_OQ    = 0x12
	CMP_UNORD_S  = 0x13
	CMP_NEQ_US   = 0x14
	CMP_NLT_UQ   = 0x15
	CMP_NLE_UQ   = 0x16
	CMP_ORD_S    = 0x17
	CMP_EQ_US    = 0x18
	CMP_NGE_UQ   = 0x19
	CMP_NGT_UQ   = 0x1A
	CMP_FALSE_OS = 0x1B
	CMP_NEQ_OS   = 0x1C
	CMP_GE_OQ    = 0x1D
	CMP_GT_OQ    = 0x1E
	CMP_TRUE_US  = 0x1F
)

// The compare predicates of the integers (_MM_CMPINT_*), as Cmp takes them: CmpIntBase
// plus the predicate of the instruction.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
const (
	MM_CMPINT_EQ    = CmpIntBase + CmpIntEQ
	MM_CMPINT_LT    = CmpIntBase + CmpIntLT
	MM_CMPINT_LE    = CmpIntBase + CmpIntLE
	MM_CMPINT_FALSE = CmpIntBase + CmpIntFALSE
	MM_CMPINT_NE    = CmpIntBase + CmpIntNE
	MM_CMPINT_NLT   = CmpIntBase + CmpIntNLT
	MM_CMPINT_NLE   = CmpIntBase + CmpIntNLE
	MM_CMPINT_TRUE  = CmpIntBase + CmpIntTRUE
)

// The default value of MXCSR: all exceptions masked, round to nearest, no DAZ or FZ.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
const (
	MXCSRDefault = 0x1F80
)
