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
#define F_STORE(m, v, vf)      F_MOV(m, v)                                     // m = v (vf names v on arm64)
#define B_ANDM(d, a, m)        B_AND(d, a, m)                                  // d = a & m, m in memory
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

// The constant tables (gelu.h, expsum.h): 4 copies of each float32, so that a constant is
// a memory operand of all lanes. UNIFORM_DATA(t, i, bits) writes constant i of t<>.
#define UNIFORM_BYTES          16

#define UNIFORM_DATA(t, i, bits)                  \
        DATA t<>+(i)*UNIFORM_BYTES+0(SB)/4,  bits \
        DATA t<>+(i)*UNIFORM_BYTES+4(SB)/4,  bits \
        DATA t<>+(i)*UNIFORM_BYTES+8(SB)/4,  bits \
        DATA t<>+(i)*UNIFORM_BYTES+12(SB)/4, bits

// Int8 dot products (qdot.h). A register has LANE_PARTS part of 16 bytes: 4 bytes for
// each of its 4 int32 lanes (one lane for each row). SSE2 has no byte products, thus
// I8_DOT makes 16-bit values of the even and of the odd bytes (PMADDWD of each); it is
// exact for all values. The macros use LANE_ITMP .. LANE_ITMP3 (I_HSUM4 and F_LOAD4 also
// LANE_TMP); the constants are in lanesi<> (LANES_INT_TABLE).
#define LANE_BYTES             16
#define LANE_PARTS             1
#define LANE_ITMP              X11
#define LANE_ITMP2             X12
#define LANE_ITMP3             X13
#define LANE_K0F               lanesi<>+0(SB)                                  // 0x0f in each byte
#define LANE_K88               lanesi<>+16(SB)                                 // 0x88 in each byte
#define LANE_KBITS             lanesi<>+32(SB)                                 // 1, 2, 4 .. 128, again

// The constants of the int8 macros: one DATA line for each 8 bytes.
#define LANES_INT_TABLE                             \
        DATA lanesi<>+0(SB)/8,  $0x0f0f0f0f0f0f0f0f \
        DATA lanesi<>+8(SB)/8,  $0x0f0f0f0f0f0f0f0f \
        DATA lanesi<>+16(SB)/8, $0x8888888888888888 \
        DATA lanesi<>+24(SB)/8, $0x8888888888888888 \
        DATA lanesi<>+32(SB)/8, $0x8040201008040201 \
        DATA lanesi<>+40(SB)/8, $0x8040201008040201 \
        GLOBL lanesi<>(SB), RODATA|NOPTR, $48

// d = a & b
#define B_AND(d, a, b)          \
        MOVOU a, d              \
        SSE2_MM_AND_SI128(d, b)

// d = a ^ b
#define B_XOR(d, a, b)          \
        MOVOU a, d              \
        SSE2_MM_XOR_SI128(d, b)

// d = a >> n (16-bit lanes)
#define H_SHR(d, a, n)           \
        MOVOU a, d               \
        SSE2_MM_SRLI_EPI16(d, n)

// d = a - b
#define I_SUB(d, a, b)          \
        MOVOU a, d              \
        SSE2_MM_SUB_EPI32(d, b)
#define I_TOF(d, a)            SSE2_MM_CVTEPI32_PS(d, a)                       // d = float32(a)

// d += the sums of 4 products w * x in each int32 lane (signed bytes); w and x stay
#define I8_DOT(d, w, x)                                                         \
        MOVOU w, LANE_ITMP                 /* t1  = w                        */ \
        SSE2_MM_SLLI_EPI16(LANE_ITMP, 8)   /* the even bytes in the high     */ \
        SSE2_MM_SRAI_EPI16(LANE_ITMP, 8)   /* t1  = the even bytes of w      */ \
        MOVOU x, LANE_ITMP2                /* t2  = x                        */ \
        SSE2_MM_SLLI_EPI16(LANE_ITMP2, 8)  /* the even bytes in the high     */ \
        SSE2_MM_SRAI_EPI16(LANE_ITMP2, 8)  /* t2  = the even bytes of x      */ \
        SSE2_MM_MADD_EPI16(LANE_ITMP, LANE_ITMP2) /* t1 = the even products  */ \
        MOVOU w, LANE_ITMP2                /* t2  = w                        */ \
        SSE2_MM_SRAI_EPI16(LANE_ITMP2, 8)  /* t2  = the odd bytes of w       */ \
        MOVOU x, LANE_ITMP3                /* t3  = x                        */ \
        SSE2_MM_SRAI_EPI16(LANE_ITMP3, 8)  /* t3  = the odd bytes of x       */ \
        SSE2_MM_MADD_EPI16(LANE_ITMP2, LANE_ITMP3) /* t2 = the odd products  */ \
        SSE2_MM_ADD_EPI32(d, LANE_ITMP)    /* d   = d + t1                   */ \
        SSE2_MM_ADD_EPI32(d, LANE_ITMP2)   /* d   = d + t2                   */

// d += the sums of 4 products u * x in each int32 lane (u unsigned, at most 15)
#define U8_DOT(d, u, x)        I8_DOT(d, u, x)

// d = the 4 bytes of part s of the x at (r) in each lane
#define X_PART(d, s, r)                                                         \
        SSE_MM_LOAD_SS(d, 0+4*(s)(r))      /* d   = the 4 bytes, 0, 0, 0     */ \
        SSE2_MM_SHUFFLE_EPI32(d, d, 0)     /* d   = the 4 bytes in each lane */

// d = the 16 values of step s (0 or 1) of the 16 bytes of Q4 at p: the low 4 bits of
// byte j (value j) for step 0, the high 4 bits (value 16+j) for step 1, unsigned
#define B_NIBSTEP(d, p, s)                                                      \
        MOVOU p, d                         /* d   = the 16 bytes             */ \
        SSE2_MM_SRLI_EPI16(d, 4*(s))       /* d   = d >> 4s                  */ \
        SSE2_MM_AND_SI128(d, LANE_K0F)     /* d   = 4 bits in each byte      */

// d = the masks of the 16 values of step s (0 or 1) of the 4 bytes of Q1 at p: ~0 where
// bit j%8 of byte j/8 is 1, else 0
#define B_BITSTEP(d, p, s)                                                      \
        SSE_MM_LOAD_SS(d, p)               /* d   = b0 b1 b2 b3, 0 ..        */ \
        SSE2_MM_UNPACKLO_EPI8(d, d)        /* d   = b0 b0 b1 b1 ..           */ \
        SSE2_MM_UNPACKLO_EPI16(d, d)       /* d   = b0 x4, b1 x4 ..          */ \
        SSE2_MM_SHUFFLE_EPI32(d, d, 0x50+0xaa*(s)) /* b(2s) x8, b(2s+1) x8   */ \
        SSE2_MM_AND_SI128(d, LANE_KBITS)   /* d   = bit j%8 of the byte      */ \
        SSE2_MM_CMPEQ_EPI8(d, LANE_KBITS)  /* d   = the bit is 1             */

// a0 = lane k the sum of the 4 lanes of ak (a2 changes)
#define I_HSUM4(a0, a1, a2, a3)                                                 \
        MOVOU a0, LANE_TMP                 /* tmp = a0                       */ \
        SSE2_MM_UNPACKLO_EPI32(a0, a1)     /* a0  = a0.0 a1.0 a0.1 a1.1      */ \
        SSE2_MM_UNPACKHI_EPI32(LANE_TMP, a1) /* tmp = a0.2 a1.2 a0.3 a1.3    */ \
        SSE2_MM_ADD_EPI32(a0, LANE_TMP)    /* a0  = a0, a1 by halves         */ \
        MOVOU a2, LANE_TMP                 /* tmp = a2                       */ \
        SSE2_MM_UNPACKLO_EPI32(a2, a3)     /* a2  = a2.0 a3.0 a2.1 a3.1      */ \
        SSE2_MM_UNPACKHI_EPI32(LANE_TMP, a3) /* tmp = a2.2 a3.2 a2.3 a3.3    */ \
        SSE2_MM_ADD_EPI32(a2, LANE_TMP)    /* a2  = a2, a3 by halves         */ \
        MOVOU a0, LANE_TMP                 /* tmp = a0                       */ \
        SSE2_MM_UNPACKLO_EPI64(a0, a2)     /* a0  = the first halves         */ \
        SSE2_MM_UNPACKHI_EPI64(LANE_TMP, a2) /* tmp = the second halves      */ \
        SSE2_MM_ADD_EPI32(a0, LANE_TMP)    /* a0  = the 4 sums               */

// x = the sums of the groups of 4 lanes of y: one group, thus nothing
#define I_FOLD(x, y)

// d = *p0, *p1, *p2, *p3
#define F_LOAD4(d, p0, p1, p2, p3)                                              \
        SSE_MM_LOAD_SS(d, p0)              /* d   = *p0, 0, 0, 0             */ \
        SSE_MM_LOAD_SS(LANE_TMP, p1)       /* tmp = *p1, 0, 0, 0             */ \
        SSE_MM_UNPACKLO_PS(d, LANE_TMP)    /* d   = *p0, *p1, 0, 0           */ \
        SSE_MM_LOAD_SS(LANE_TMP, p2)       /* tmp = *p2, 0, 0, 0             */ \
        SSE_MM_LOAD_SS(LANE_ITMP, p3)      /* t1  = *p3, 0, 0, 0             */ \
        SSE_MM_UNPACKLO_PS(LANE_TMP, LANE_ITMP) /* tmp = *p2, *p3, 0, 0      */ \
        SSE_MM_MOVELH_PS(d, LANE_TMP)      /* d   = *p0, *p1, *p2, *p3       */

// The int32 macros of the Q8 encoder (qencode.h). I_MAX uses LANE_TMP and LANE_ITMP; its d
// must not be b. I_HMAX also uses LANE_ITMP2, I_HADD LANE_ITMP.
// d = max(a, b)
#define I_MAX(d, a, b)                                                          \
        MOVOU b, LANE_TMP                  /* tmp = b                        */ \
        SSE2_MM_CMPGT_EPI32(LANE_TMP, a)   /* tmp = b > a ? ~0 : 0           */ \
        MOVOU a, d                         /* d   = a                        */ \
        MOVOU b, LANE_ITMP                 /* t1  = b                        */ \
        SSE2_MM_XOR_SI128(LANE_ITMP, d)    /* t1  = a ^ b                    */ \
        SSE2_MM_AND_SI128(LANE_ITMP, LANE_TMP) /* t1 = a ^ b where b > a     */ \
        SSE2_MM_XOR_SI128(d, LANE_ITMP)    /* d   = b where b > a, else a    */

// d = a >> n, arithmetic
#define I_SAR(d, a, n)           \
        MOVOU a, d               \
        SSE2_MM_SRAI_EPI32(d, n)

// d = ~a & b; d must not be b
#define B_ANDNOT(d, a, b)          \
        MOVOU a, d                 \
        SSE2_MM_ANDNOT_SI128(d, b)
#define F_SPREAD(y, x)         MOVUPS x, y                                     // y = x (x has one value in its lanes)
#define F_STORE1(p, a)         SSE_MM_STORE_SS(p, a)                           // *p = lane 0 of a

// x = the max of the lanes of y in all lanes (x is y)
#define I_HMAX(x, y)                                                            \
        SSE2_MM_SHUFFLE_EPI32(LANE_ITMP2, x, 0x4e) /* t2 = the pairs swapped */ \
        I_MAX(x, x, LANE_ITMP2)            /* x   = max of the pairs         */ \
        SSE2_MM_SHUFFLE_EPI32(LANE_ITMP2, x, 0xb1) /* t2 = the lanes swapped */ \
        I_MAX(x, x, LANE_ITMP2)            /* x   = the max                  */

// x = the sum of the lanes of y in all lanes (x is y)
#define I_HADD(x, y)                                                            \
        SSE2_MM_SHUFFLE_EPI32(LANE_ITMP, x, 0x4e) /* t1 = the pairs swapped  */ \
        SSE2_MM_ADD_EPI32(x, LANE_ITMP)    /* x   = sum of the pairs         */ \
        SSE2_MM_SHUFFLE_EPI32(LANE_ITMP, x, 0xb1) /* t1 = the lanes swapped  */ \
        SSE2_MM_ADD_EPI32(x, LANE_ITMP)    /* x   = the sum                  */

// *p = the int32 lanes of a (-128..127) as bytes, 4 bytes; a changes (ax is a)
#define I_STOREB(p, a, ax)                                                      \
        SSE2_MM_PACKS_EPI32(a, a)          /* 16-bit values                  */ \
        SSE2_MM_PACKS_EPI16(a, a)          /* bytes                          */ \
        SSE_MM_STORE_SS(p, a)              /* *p  = the 4 bytes              */

// The byte loads of the decoders (decode.h): LANE_BYTES/4 bytes at p as int32 lanes. Each
// byte goes to the top of a lane (2 unpacks with itself), then a shift moves it down.

// d = int32(int8(*p)), 4 bytes
#define I_LOADB(d, p)                \
        SSE2_MM_LOADU_SI32(d, p)     \
        SSE2_MM_UNPACKLO_EPI8(d, d)  \
        SSE2_MM_UNPACKLO_EPI16(d, d) \
        SSE2_MM_SRAI_EPI32(d, 24)

// d = int32(*p), 4 bytes
#define I_LOADBU(d, p)               \
        SSE2_MM_LOADU_SI32(d, p)     \
        SSE2_MM_UNPACKLO_EPI8(d, d)  \
        SSE2_MM_UNPACKLO_EPI16(d, d) \
        SSE2_MM_SRLI_EPI32(d, 24)

// d = the int32 at p in all lanes
#define I_BCAST(d, p)                  \
        SSE2_MM_LOADU_SI32(d, p)       \
        SSE2_MM_SHUFFLE_EPI32(d, d, 0)

// The float macros of the layernorm kernels (layernorm.h). F_HSUM uses LANE_TMP.
// a = the sum of the lanes of a in all lanes
#define F_HSUM(a)                                                                 \
        MOVUPS a, LANE_TMP                 /* tmp = a                        */   \
        SSE_MM_SHUFFLE_PS(LANE_TMP, LANE_TMP, 0x4e) /* tmp = the pairs swapped */ \
        SSE_MM_ADD_PS(a, LANE_TMP)         /* a   = sum of the pairs         */   \
        MOVUPS a, LANE_TMP                 /* tmp = a                        */   \
        SSE_MM_SHUFFLE_PS(LANE_TMP, LANE_TMP, 0xb1) /* tmp = the lanes swapped */ \
        SSE_MM_ADD_PS(a, LANE_TMP)         /* a   = the sum                  */

// d = float32(r) in all lanes (r an int32 in a register)
#define F_SETI(d, r)               \
        SSE_MM_CVTSI32_SS(d, r)    \
        SSE_MM_SHUFFLE_PS(d, d, 0)

// d = float32(*p) in all lanes (p a float64 in memory)
#define F_SETD(d, p)               \
        SSE2_MM_CVTSD_SS(d, p)     \
        SSE_MM_SHUFFLE_PS(d, d, 0)

// The float64 macros of the ExpScores kernels (expscores.h): 2 float64 lanes in an X
// register; their int32 values are in its low half. SSE2 has no FMA: D_FMS and D_MADD
// round twice. D_FMS, D_EXP52 and D_SUM use LANE_TMP. DUNIFORM_DATA(t, i, bits) writes
// the float64 constant i of t<>.
#define DUNIFORM_DATA(t, i, bits)                 \
        DATA t<>+(i)*UNIFORM_BYTES+0(SB)/8,  bits \
        DATA t<>+(i)*UNIFORM_BYTES+8(SB)/8,  bits

// d = the float64 at p in all lanes
#define D_UNIFORM(d, p)           \
        SSE2_MM_LOAD_SD(d, p)     \
        SSE2_MM_UNPACKLO_PD(d, d)
#define D_LOADF(d, p)          SSE2_MM_CVTPS_PD(d, p)                          // d = float64 of the 2 float32 at p

// d = a + b
#define D_ADD(d, a, b)       \
        MOVUPD a, d          \
        SSE2_MM_ADD_PD(d, b)

// d = a - b
#define D_SUB(d, a, b)       \
        MOVUPD a, d          \
        SSE2_MM_SUB_PD(d, b)

// d = a * b
#define D_MUL(d, a, b)       \
        MOVUPD a, d          \
        SSE2_MM_MUL_PD(d, b)

// d = a / b
#define D_DIV(d, a, b)       \
        MOVUPD a, d          \
        SSE2_MM_DIV_PD(d, b)

// d -= a * b (two roundings)
#define D_FMS(d, a, b)                                                          \
        MOVUPD a, LANE_TMP                 /* tmp = a                        */ \
        SSE2_MM_MUL_PD(LANE_TMP, b)        /* tmp = a * b                    */ \
        SSE2_MM_SUB_PD(d, LANE_TMP)        /* d   = d - a * b                */

// d = a * b + c (two roundings); d must not be b or c
#define D_MADD(d, a, b, c)                                                      \
        MOVUPD a, d                        /* d   = a                        */ \
        SSE2_MM_MUL_PD(d, b)               /* d   = a * b                    */ \
        SSE2_MM_ADD_PD(d, c)               /* d   = a * b + c                */

// d = a == b ? ~0 : 0
#define D_EQ(d, a, b)          \
        MOVUPD a, d            \
        SSE2_MM_CMPEQ_PD(d, b)
#define D_TOI(i, a)            SSE2_MM_CVTPD_EPI32(i, a)                       // i = int32(a), rounded as MXCSR says
#define D_FROMI(d, i)          SSE2_MM_CVTEPI32_PD(d, i)                       // d = float64(i)

// d = the int32 masks of i, 64 bits each
#define D_MASKI(d, i)                \
        MOVOU i, d                   \
        SSE2_MM_UNPACKLO_EPI32(d, d)

// d = a > b ? ~0 : 0 (int32); d must not be b
#define I_GT(d, a, b)             \
        MOVOU a, d                \
        SSE2_MM_CMPGT_EPI32(d, b)
#define D_STORE1(p, a)         SSE2_MM_STORE_SD(p, a)                          // *p = lane 0 of a

// d = the int32 lanes of i (0 or more) as the exponent bits of float64 lanes: i << 52;
// d must not be i
#define D_EXP52(d, i)                                                           \
        SSE2_MM_XOR_SI128(LANE_TMP, LANE_TMP) /* tmp = 0                     */ \
        MOVOU i, d                         /* d   = i                        */ \
        SSE2_MM_UNPACKLO_EPI32(d, LANE_TMP) /* d  = i0, 0, i1, 0             */ \
        SSE2_MM_SLLI_EPI64(d, 52)          /* d   = the exponents            */

// s += lane 0 and 1 of a, in this order (ax is a)
#define D_SUM(s, a, ax)                                                         \
        SSE2_MM_ADD_SD(s, a)               /* s   = s + lane 0               */ \
        MOVUPD a, LANE_TMP                 /* tmp = a                        */ \
        SSE2_MM_UNPACKHI_PD(LANE_TMP, LANE_TMP) /* tmp = lane 1              */ \
        SSE2_MM_ADD_SD(s, LANE_TMP)        /* s   = s + lane 1               */

// The shuffles of the pack kernels (packcols.h); d must not be b.
// d = a0, b0, a1, b1
#define F_UNPACKLO(d, a, b)      \
        MOVUPS a, d              \
        SSE_MM_UNPACKLO_PS(d, b)

// d = a2, b2, a3, b3
#define F_UNPACKHI(d, a, b)      \
        MOVUPS a, d              \
        SSE_MM_UNPACKHI_PS(d, b)

// d = 2 lanes of a, then 2 lanes of b (imm)
#define F_SHUFFLE(d, a, b, imm)      \
        MOVUPS a, d                  \
        SSE_MM_SHUFFLE_PS(d, b, imm)

// The float16 macros of the KV cache kernels (half.h). SSE2 has no conversion of float16,
// thus H_LOAD and H_STORE are the lane algorithms of HalfFloat and FloatHalf (half.go),
// with the same bits. The constants are in lanesh<> (LANES_HALF_TABLE). H_LOAD uses
// LANE_TMP and LANE_ITMP; H_QUIET and BF_LOAD use LANE_TMP; H_STORE uses LANE_TMP and
// LANE_ITMP .. LANE_ITMP3 and changes v; F_HSUM4 uses LANE_TMP. m is a memory operand (8
// bytes of halves for H_LOAD, H_STORE and BF_LOAD).
#define LANE_KHSIGN            lanesh<>+0(SB)                                  // the float32 sign bit
#define LANE_KHABS             lanesh<>+16(SB)                                 // 0x7fff0000: |h| << 16
#define LANE_KHSCALE           lanesh<>+32(SB)                                 // 2^112 (HalfScale)
#define LANE_KHINF1            lanesh<>+48(SB)                                 // HalfInfBits - 1
#define LANE_KHINF             lanesh<>+64(SB)                                 // FloatInfBits
#define LANE_KHONE             lanesh<>+80(SB)                                 // 1
#define LANE_KHROUND           lanesh<>+96(SB)                                 // HalfRound
#define LANE_KHMAGIC           lanesh<>+112(SB)                                // 0.5 (HalfMagic)
#define LANE_KHNORMAL          lanesh<>+128(SB)                                // HalfNormalBits
#define LANE_KHQUIET           lanesh<>+144(SB)                                // HalfNaN - HalfInf
#define LANE_KHHINF            lanesh<>+160(SB)                                // HalfInf
#define LANE_KHOVER1           lanesh<>+176(SB)                                // HalfOverBits - 1
#define LANE_KHQNAN            lanesh<>+192(SB)                                // FloatQuietBit

// The constants of the float16 macros.
#define LANES_HALF_TABLE                                      \
        UNIFORM_DATA(lanesh, 0, $0x80000000)                  \
        UNIFORM_DATA(lanesh, 1, $0x7fff0000)                  \
        UNIFORM_DATA(lanesh, 2, $0x77800000)                  \
        UNIFORM_DATA(lanesh, 3, $0x0f7fffff)                  \
        UNIFORM_DATA(lanesh, 4, $0x7f800000)                  \
        UNIFORM_DATA(lanesh, 5, $0x00000001)                  \
        UNIFORM_DATA(lanesh, 6, $0xc8000fff)                  \
        UNIFORM_DATA(lanesh, 7, $0x3f000000)                  \
        UNIFORM_DATA(lanesh, 8, $0x38800000)                  \
        UNIFORM_DATA(lanesh, 9, $0x00000200)                  \
        UNIFORM_DATA(lanesh, 10, $0x00007c00)                 \
        UNIFORM_DATA(lanesh, 11, $0x477fffff)                 \
        UNIFORM_DATA(lanesh, 12, $0x00400000)                 \
        GLOBL lanesh<>(SB), RODATA|NOPTR, $(13*UNIFORM_BYTES)

// d = the float32 values of the 4 halves at m
#define H_LOAD(d, m)                                                            \
        SSE2_MM_LOADL_EPI64(d, m)          /* d   = the 4 halves             */ \
        SSE2_MM_XOR_SI128(LANE_TMP, LANE_TMP) /* tmp = 0                     */ \
        SSE2_MM_UNPACKLO_EPI16(LANE_TMP, d) /* tmp = h << 16                 */ \
        MOVOU LANE_TMP, LANE_ITMP          /* it  = h << 16                  */ \
        SSE2_MM_AND_SI128(LANE_ITMP, LANE_KHSIGN) /* it = the sign bits      */ \
        SSE2_MM_AND_SI128(LANE_TMP, LANE_KHABS) /* tmp = |h| << 16           */ \
        SSE2_MM_SRLI_EPI32(LANE_TMP, 3)    /* tmp = |h| << 13                */ \
        MOVOU LANE_TMP, d                  /* d   = |h| << 13                */ \
        SSE_MM_MUL_PS(d, LANE_KHSCALE)     /* d   = |h| as float32           */ \
        SSE2_MM_CMPGT_EPI32(LANE_TMP, LANE_KHINF1) /* tmp = Inf or NaN       */ \
        SSE2_MM_AND_SI128(LANE_TMP, LANE_KHINF) /* tmp = their exponent bits */ \
        SSE2_MM_OR_SI128(d, LANE_TMP)      /* d   = |h|, also Inf and NaN    */ \
        SSE2_MM_OR_SI128(d, LANE_ITMP)     /* d   = h                        */

// d |= the quiet bit in the NaN lanes, as F16C (uses LANE_TMP)
#define H_QUIET(d)                                                              \
        MOVOU d, LANE_TMP                  /* tmp = d                        */ \
        SSE2_MM_SLLI_EPI32(LANE_TMP, 1)    /* tmp = d without the sign       */ \
        SSE2_MM_SRLI_EPI32(LANE_TMP, 1)    /* tmp = |d|                      */ \
        SSE2_MM_CMPGT_EPI32(LANE_TMP, LANE_KHINF) /* tmp = the NaN lanes     */ \
        SSE2_MM_AND_SI128(LANE_TMP, LANE_KHQNAN) /* tmp = their quiet bit    */ \
        SSE2_MM_OR_SI128(d, LANE_TMP)      /* d   = d, NaN quiet             */

// d = the float32 values of the 4 bfloat16 values at m (8 bytes): the bits shifted left
// by 16 (uses LANE_TMP)
#define BF_LOAD(d, m)                                                           \
        SSE2_MM_LOADL_EPI64(LANE_TMP, m)   /* tmp = the 4 values             */ \
        SSE2_MM_XOR_SI128(d, d)            /* d   = 0                        */ \
        SSE2_MM_UNPACKLO_EPI16(d, LANE_TMP) /* d  = the values << 16         */

// m = the 4 halves nearest to the float32 lanes of v (ties to even)
#define H_STORE(m, v)                                                              \
        MOVOU v, LANE_ITMP                 /* it  = v                        */    \
        SSE2_MM_AND_SI128(LANE_ITMP, LANE_KHSIGN) /* it = the sign bits      */    \
        SSE2_MM_XOR_SI128(v, LANE_ITMP)    /* v   = |v|                      */    \
        MOVOU v, LANE_ITMP2                /* it2 = |v|                      */    \
        SSE2_MM_SRLI_EPI32(LANE_ITMP2, 13) /* it2 = |v| >> 13                */    \
        SSE2_MM_AND_SI128(LANE_ITMP2, LANE_KHONE) /* it2 = the last bit      */    \
        SSE2_MM_ADD_EPI32(LANE_ITMP2, LANE_KHROUND) /* it2 += HalfRound      */    \
        SSE2_MM_ADD_EPI32(LANE_ITMP2, v)   /* it2 += |v|                     */    \
        SSE2_MM_SRLI_EPI32(LANE_ITMP2, 13) /* it2 = the normal half          */    \
        MOVOU v, LANE_ITMP3                /* it3 = |v|                      */    \
        SSE_MM_ADD_PS(LANE_ITMP3, LANE_KHMAGIC) /* it3 = |v| + 0.5           */    \
        SSE2_MM_SUB_EPI32(LANE_ITMP3, LANE_KHMAGIC) /* it3 = the subnormal half */ \
        MOVOU LANE_KHNORMAL, LANE_TMP      /* tmp = HalfNormalBits           */    \
        SSE2_MM_CMPGT_EPI32(LANE_TMP, v)   /* tmp = |v| < HalfNormalBits     */    \
        SSE2_MM_AND_SI128(LANE_ITMP3, LANE_TMP) /* it3 = the subnormal lanes */    \
        SSE2_MM_ANDNOT_SI128(LANE_TMP, LANE_ITMP2) /* tmp = the normal lanes */    \
        SSE2_MM_OR_SI128(LANE_ITMP3, LANE_TMP) /* it3 = the finite halves    */    \
        MOVOU v, LANE_TMP                  /* tmp = |v|                      */    \
        SSE2_MM_CMPGT_EPI32(LANE_TMP, LANE_KHINF) /* tmp = NaN               */    \
        SSE2_MM_AND_SI128(LANE_TMP, LANE_KHQUIET) /* tmp = 0x200 for NaN     */    \
        SSE2_MM_OR_SI128(LANE_TMP, LANE_KHHINF) /* tmp = Inf or NaN          */    \
        SSE2_MM_CMPGT_EPI32(v, LANE_KHOVER1) /* v = |v| >= HalfOverBits      */    \
        SSE2_MM_AND_SI128(LANE_TMP, v)     /* tmp = the Inf and NaN lanes    */    \
        SSE2_MM_ANDNOT_SI128(v, LANE_ITMP3) /* v  = the finite lanes         */    \
        SSE2_MM_OR_SI128(v, LANE_TMP)      /* v   = |the half|               */    \
        SSE2_MM_SRLI_EPI32(LANE_ITMP, 16)  /* it  = the sign of the half     */    \
        SSE2_MM_OR_SI128(v, LANE_ITMP)     /* v   = the half                 */    \
        SSE2_MM_SLLI_EPI32(v, 16)          /* v   = the half << 16           */    \
        SSE2_MM_SRAI_EPI32(v, 16)          /* v   = the half as int16        */    \
        SSE2_MM_PACKS_EPI32(v, v)          /* v   = the 4 halves, 2 times    */    \
        SSE2_MM_STOREL_EPI64(m, v)         /* m   = the 4 halves             */

// The NaN flag of encodeh (see lanes_avx2_amd64.h): H_STORE gives sign | 0x7e00 for a NaN
// already (the lane algorithm of FloatHalf), thus the flag is false.
#define H_NAN_INIT(a)
#define H_NAN(a, v)
#define H_NAN_FLAG(a, m)   MOVB $0, m

// x = lane k the sum of the lanes of ak, k = 0..3 (x is a0; a1..a3 change; y0..y3 are
// the names of the Y parts for AVX-512, not used here)
#define F_HSUM4(x, a0, a1, a2, a3, y0, y1, y2, y3)                              \
        MOVUPS a0, LANE_TMP                /* tmp = a0                       */ \
        SSE_MM_UNPACKLO_PS(a0, a1)         /* a0  = a0.0 a1.0 a0.1 a1.1      */ \
        SSE_MM_UNPACKHI_PS(LANE_TMP, a1)   /* tmp = a0.2 a1.2 a0.3 a1.3      */ \
        SSE_MM_ADD_PS(a0, LANE_TMP)        /* a0  = a0, a1 by halves         */ \
        MOVUPS a2, LANE_TMP                /* tmp = a2                       */ \
        SSE_MM_UNPACKLO_PS(a2, a3)         /* a2  = a2.0 a3.0 a2.1 a3.1      */ \
        SSE_MM_UNPACKHI_PS(LANE_TMP, a3)   /* tmp = a2.2 a3.2 a2.3 a3.3      */ \
        SSE_MM_ADD_PS(a2, LANE_TMP)        /* a2  = a2, a3 by halves         */ \
        MOVUPS a0, LANE_TMP                /* tmp = a0                       */ \
        SSE2_MM_UNPACKLO_PD(a0, a2)        /* a0  = the first halves         */ \
        SSE2_MM_UNPACKHI_PD(LANE_TMP, a2)  /* tmp = the second halves        */ \
        SSE_MM_ADD_PS(a0, LANE_TMP)        /* a0  = the 4 sums               */
#define F_STORE4(m, x)         SSE_MM_STOREU_PS(m, x)                          // m = the 4 lanes of x

// The 4 x 4 blocks of Transpose (transpose.h). v = the 4 lanes at m (one 128-bit part: x and
// mh are not used).
#define F_LOAD4P(v, x, m, mh)  SSE_MM_LOADU_PS(v, m)

// r0..r3 = the columns of the rows r0..r3 (t0 and t1 change; t2 and t3 are not used)
#define F_T4X4(r0, r1, r2, r3, t0, t1, t2, t3)                                     \
        F_MOV(t0, r0)                      /* t0 = a0 a1 a2 a3                  */ \
        SSE_MM_UNPACKLO_PS(t0, r1)         /* t0 = a0 b0 a1 b1                  */ \
        SSE_MM_UNPACKHI_PS(r0, r1)         /* r0 = a2 b2 a3 b3                  */ \
        F_MOV(t1, r2)                      /* t1 = c0 c1 c2 c3                  */ \
        SSE_MM_UNPACKLO_PS(t1, r3)         /* t1 = c0 d0 c1 d1                  */ \
        SSE_MM_UNPACKHI_PS(r2, r3)         /* r2 = c2 d2 c3 d3                  */ \
        F_MOV(r1, t1)                      /* r1 = c0 d0 c1 d1                  */ \
        SSE_MM_MOVEHL_PS(r1, t0)           /* r1 = a1 b1 c1 d1                  */ \
        F_MOV(r3, r2)                      /* r3 = c2 d2 c3 d3                  */ \
        SSE_MM_MOVEHL_PS(r3, r0)           /* r3 = a3 b3 c3 d3                  */ \
        SSE_MM_MOVELH_PS(r0, r2)           /* r0 = a2 b2 c2 d2                  */ \
        F_MOV(r2, r0)                      /* r2 = a2 b2 c2 d2                  */ \
        SSE_MM_MOVELH_PS(t0, t1)           /* t0 = a0 b0 c0 d0                  */ \
        F_MOV(r0, t0)                      /* r0 = a0 b0 c0 d0                  */

// The macros of the narrow kernel (narrow.h). U16_STORE2 changes a and b; I_HOR uses
// LANE_ITMP.
// m = the low 16 bits of the int32 lanes of a, then of b, 16 bytes: the shifts make each
// lane the int16 value of its low 16 bits, then the signed saturation of PACKSSDW keeps
// all of them (exact for all values); mh is not used
#define U16_STORE2(m, mh, a, b)                                                 \
        SSE2_MM_SLLI_EPI32(a, 16)          /* the low half of a at the top   */ \
        SSE2_MM_SRAI_EPI32(a, 16)          /* a   = int16(a) in each lane    */ \
        SSE2_MM_SLLI_EPI32(b, 16)          /* the low half of b at the top   */ \
        SSE2_MM_SRAI_EPI32(b, 16)          /* b   = int16(b) in each lane    */ \
        SSE2_MM_PACKS_EPI32(a, b)          /* a   = the 8 16-bit values      */ \
        MOVOU a, m                         /* m   = a                        */

// x = the OR of the lanes of y in all lanes (x is y)
#define I_HOR(x, y)                                                             \
        SSE2_MM_SHUFFLE_EPI32(LANE_ITMP, x, 0x4e) /* t1 = the pairs swapped  */ \
        SSE2_MM_OR_SI128(x, LANE_ITMP)     /* x   = OR of the pairs          */ \
        SSE2_MM_SHUFFLE_EPI32(LANE_ITMP, x, 0xb1) /* t1 = the lanes swapped  */ \
        SSE2_MM_OR_SI128(x, LANE_ITMP)     /* x   = the OR                   */
#define I_LANE0(r, x)          SSE2_MM_CVTSI128_SI32(r, x)                     // r = lane 0 of x (32 bits)

// The steps of LANE_BYTES in 128, 64 and 32 bytes: m(0), m(1) ...
#define LANE_STEPS128(m) \
        m(0)             \
        m(1)             \
        m(2)             \
        m(3)             \
        m(4)             \
        m(5)             \
        m(6)             \
        m(7)

#define LANE_STEPS64(m) \
        m(0)            \
        m(1)            \
        m(2)            \
        m(3)

#define LANE_STEPS32(m) \
        m(0)            \
        m(1)

// The steps of 128 bytes with a register for each step: m(0, X0), m(1, X1) ... (the
// values of o in the registers of half.h).
#define LANE_STEPS128R(m) \
        m(0, X0)          \
        m(1, X1)          \
        m(2, X2)          \
        m(3, X3)          \
        m(4, X4)          \
        m(5, X5)          \
        m(6, X6)          \
        m(7, X7)

// The steps of 64 bytes with two registers of LANE_STEPS128R for each step: the register
// of step s and of step s + 4 (the two halves of a Q4 block, kvq8.h).
#define LANE_STEPS64RR(m) \
        m(0, X0, X4)      \
        m(1, X1, X5)      \
        m(2, X2, X6)      \
        m(3, X3, X7)

// The end of a kernel: nothing for X registers.
#define LANE_END
