// Lane macros for the SSE2 kernels: the same names and meaning as lanes_arm64.h (the ISPC
// model: varying values and uniform values; the destination first, then the operands
// in math order). The macros take X registers (4 lanes). SSE2 has two operands (d op= b)
// and no FMA, floor or blend, so some macros are a few instructions and use LANE_TMP.
// The last operand (b) can be a memory operand of 16 bytes at a multiple of 16; a, d and
// m are registers. d must not be b, except where d is also a. Only SSE2: all amd64 CPUs.
//
// Each macro is one row (the name and arguments, the macros of simd/arch, the meaning),
// or one instruction on each line. The macros of simd/arch (arch_amd64.h) are named
// after their intrinsics. A line break ends a statement, also in a macro.

#include "arch_amd64.h"

// The scratch register of the macros.
#define LANE_TMP               X14

// The constants of the macros, 4 lanes each: the absolute-value mask (+0), the sign bit
// (+16) and 1.0 (+32).
DATA   lanesc<>+0(SB)/8,  $0x7fffffff7fffffff
DATA   lanesc<>+8(SB)/8,  $0x7fffffff7fffffff
DATA   lanesc<>+16(SB)/8, $0x8000000080000000
DATA   lanesc<>+24(SB)/8, $0x8000000080000000
DATA   lanesc<>+32(SB)/8, $0x3f8000003f800000
DATA   lanesc<>+40(SB)/8, $0x3f8000003f800000
GLOBL  lanesc<>(SB), RODATA|NOPTR, $48

// Moves. A copy has no intrinsic, so the copies (MOVUPS) are Go instructions; the
// pointer step of F_UNIFORM is ADDQ.
#define F_MOV(d, a)            MOVUPS a, d                                     // d = a (a can be memory)
#define F_ZERO(d)              SSE_MM_XOR_PS(d, d)                             // d = 0

// d = *p in all lanes; p += 4
#define F_UNIFORM(d, p)         \
        SSE_MM_LOAD1_PS(d, (p)) \
        ADDQ $4, p

// Float arithmetic.
// d = a + b
#define F_ADD(d, a, b)      \
        MOVUPS a, d         \
        SSE_MM_ADD_PS(d, b)

// d = a - b
#define F_SUB(d, a, b)      \
        MOVUPS a, d         \
        SSE_MM_SUB_PS(d, b)

// d = a * b
#define F_MUL(d, a, b)      \
        MOVUPS a, d         \
        SSE_MM_MUL_PS(d, b)

// d = a / b
#define F_DIV(d, a, b)      \
        MOVUPS a, d         \
        SSE_MM_DIV_PS(d, b)
#define F_SQRT(d, a)           SSE_MM_SQRT_PS(d, a)                            // d = sqrt(a)

// d = max(a, b)
#define F_MAX(d, a, b)      \
        MOVUPS a, d         \
        SSE_MM_MAX_PS(d, b)

// d = |a|
#define F_ABS(d, a)                      \
        MOVUPS a, d                      \
        SSE_MM_AND_PS(d, lanesc<>+0(SB))

// d = -a
#define F_NEG(d, a)                       \
        MOVUPS a, d                       \
        SSE_MM_XOR_PS(d, lanesc<>+16(SB))
#define F_TOINT(d, a)          SSE2_MM_CVTTPS_EPI32(d, a)                      // d = int32(a), toward zero

// d += a * b (two roundings)
#define F_FMA(d, a, b)                                                          \
        MOVUPS a, LANE_TMP                 /* tmp = a                        */ \
        SSE_MM_MUL_PS(LANE_TMP, b)         /* tmp = a * b                    */ \
        SSE_MM_ADD_PS(d, LANE_TMP)         /* d   = d + a * b                */

// d -= a * b (two roundings)
#define F_FMS(d, a, b)                                                          \
        MOVUPS a, LANE_TMP                 /* tmp = a                        */ \
        SSE_MM_MUL_PS(LANE_TMP, b)         /* tmp = a * b                    */ \
        SSE_MM_SUB_PS(d, LANE_TMP)         /* d   = d - a * b                */

// d = a * b + c; d must not be b or c.
#define F_MADD(d, a, b, c)                                                      \
        MOVUPS a, d                        /* d   = a                        */ \
        SSE_MM_MUL_PS(d, b)                /* d   = a * b                    */ \
        SSE_MM_ADD_PS(d, c)                /* d   = a * b + c                */

// d = floor(a) for |a| < 2^31: t = trunc(a), then t - 1 where a < t.
#define F_FLOOR(d, a)                                                           \
        SSE2_MM_CVTTPS_EPI32(LANE_TMP, a)  /* tmp = int32(a), toward zero    */ \
        SSE2_MM_CVTEPI32_PS(LANE_TMP, LANE_TMP) /* tmp = trunc(a)            */ \
        MOVUPS a, d                        /* d   = a                        */ \
        SSE_MM_CMPLT_PS(d, LANE_TMP)       /* d   = a < tmp ? ~0 : 0         */ \
        SSE_MM_AND_PS(d, lanesc<>+32(SB))  /* d   = a < tmp ? 1 : 0          */ \
        SSE_MM_SUB_PS(LANE_TMP, d)         /* tmp = tmp - d                  */ \
        MOVUPS LANE_TMP, d                 /* d   = floor(a)                 */

// d = a rounded to the nearest integer for |a| < 2^31 (the rounding mode of MXCSR, nearest
// for Go code).
#define F_ROUND(d, a)                                                           \
        SSE2_MM_CVTPS_EPI32(d, a)          /* d   = int32(a), to nearest     */ \
        SSE2_MM_CVTEPI32_PS(d, d)          /* d   = round(a)                 */

// Masks: F_SIGNMASK sets all bits of the lanes where the sign bit of a is set (a < 0 or
// a = -0); F_SELECT takes the bits of a where m is set, else the bits of b.
// d = a < 0 ? ~0 : 0
#define F_SIGNMASK(d, a)          \
        MOVUPS a, d               \
        SSE2_MM_SRAI_EPI32(d, 31)

#define F_SELECT(m, a, b)                                                       \
        MOVUPS m, LANE_TMP                 /* tmp = m                        */ \
        SSE_MM_ANDNOT_PS(LANE_TMP, b)      /* tmp = ~m & b                   */ \
        SSE_MM_AND_PS(m, a)                /* m   = m & a                    */ \
        SSE_MM_OR_PS(m, LANE_TMP)          /* m   = m ? a : b                */

// Int32 arithmetic.
// d = a + b
#define I_ADD(d, a, b)          \
        MOVUPS a, d             \
        SSE2_MM_ADD_EPI32(d, b)

// d = a << n
#define I_SHL(d, a, n)           \
        MOVUPS a, d              \
        SSE2_MM_SLLI_EPI32(d, n)

// Int32 comparisons for the text kernels.
// d = a == b ? ~0 : 0
#define I_EQ(d, a, b)             \
        MOVUPS a, d               \
        SSE2_MM_CMPEQ_EPI32(d, b)

// d = min(a, b); d must not be a or b (SSE2 has no PMINSD).
#define I_MIN(d, a, b)                                                          \
        MOVUPS a, LANE_TMP                 /* tmp = a                        */ \
        SSE2_MM_CMPGT_EPI32(LANE_TMP, b)   /* tmp = a > b ? ~0 : 0           */ \
        MOVUPS LANE_TMP, d                 /* d   = a > b                    */ \
        SSE2_MM_ANDNOT_SI128(LANE_TMP, a)  /* tmp = a where a <= b           */ \
        SSE2_MM_AND_SI128(d, b)            /* d   = b where a > b            */ \
        SSE2_MM_OR_SI128(d, LANE_TMP)      /* d   = min(a, b)                */

// Bytes: 16 unsigned values in a register. B_LE uses LANE_TMP; its d must not be a.
// d = a | b
#define B_OR(d, a, b)          \
        MOVUPS a, d            \
        SSE2_MM_OR_SI128(d, b)

// d = a - b
#define B_SUB(d, a, b)         \
        MOVUPS a, d            \
        SSE2_MM_SUB_EPI8(d, b)

// d = a == b ? ~0 : 0
#define B_EQ(d, a, b)            \
        MOVUPS a, d              \
        SSE2_MM_CMPEQ_EPI8(d, b)
#define B_MASK(r, a)           SSE2_MM_MOVEMASK_EPI8(r, a)                     // r = the top bit of each byte

// d = a <= b ? ~0 : 0
#define B_LE(d, a, b)                                                           \
        MOVUPS a, LANE_TMP                 /* tmp = a                        */ \
        SSE2_MM_MIN_EPU8(LANE_TMP, b)      /* tmp = min(a, b)                */ \
        MOVUPS LANE_TMP, d                 /* d   = min(a, b)                */ \
        SSE2_MM_CMPEQ_EPI8(d, a)           /* d   = min(a, b) == a           */

// The constant tables (gelu.h): 4 copies of each float32, so that a constant is a memory
// operand of all lanes. UNIFORM_DATA(i, bits) writes constant i of geluc<>.
#define UNIFORM_BYTES          16

#define UNIFORM_DATA(i, bits)                         \
        DATA geluc<>+(i)*UNIFORM_BYTES+0(SB)/4,  bits \
        DATA geluc<>+(i)*UNIFORM_BYTES+4(SB)/4,  bits \
        DATA geluc<>+(i)*UNIFORM_BYTES+8(SB)/4,  bits \
        DATA geluc<>+(i)*UNIFORM_BYTES+12(SB)/4, bits
