// Lane macros for the AVX2 kernels: the same names and meaning as lanes_arm64.h (the ISPC
// model: varying values and uniform values; the destination first, then the operands
// in math order). The macros take Y registers (8 lanes) or X registers (4 lanes, VEX
// encoding). The last operand (b) can be a memory operand of 32 bytes (16 for X); a, d
// and m are registers. Needs AVX2 and FMA.
//
// Each macro is one row: the name and arguments, the macro of simd/arch (arch_amd64.h,
// named after its intrinsic), the meaning.

#include "arch_amd64.h"

// The constants of the macros, 8 lanes each: the absolute-value mask (+0) and the sign
// bit (+32).
DATA   lanesc<>+0(SB)/8,  $0x7fffffff7fffffff
DATA   lanesc<>+8(SB)/8,  $0x7fffffff7fffffff
DATA   lanesc<>+16(SB)/8, $0x7fffffff7fffffff
DATA   lanesc<>+24(SB)/8, $0x7fffffff7fffffff
DATA   lanesc<>+32(SB)/8, $0x8000000080000000
DATA   lanesc<>+40(SB)/8, $0x8000000080000000
DATA   lanesc<>+48(SB)/8, $0x8000000080000000
DATA   lanesc<>+56(SB)/8, $0x8000000080000000
GLOBL  lanesc<>(SB), RODATA|NOPTR, $64

// Moves. A copy has no intrinsic, so F_MOV and F_SIGNMASK are Go instructions; the
// pointer step of F_UNIFORM is ADDQ.
#define F_MOV(d, a)        VMOVUPS a, d                              // d = a (a can be memory)
#define F_STORE(m, v, vf)  F_MOV(m, v)                               // m = v (vf names v on arm64)
#define B_ANDM(d, a, m)    B_AND(d, a, m)                            // d = a & m, m in memory
#define F_ZERO(d)          AVX_MM256_SETZERO_PS(d)                   // d = 0

// d = *p in all lanes; p += 4
#define F_UNIFORM(d, p)                \
        AVX_MM256_BROADCAST_SS(d, (p)) \
        ADDQ $4, p

// Float arithmetic.
#define F_ADD(d, a, b)     AVX_MM256_ADD_PS(d, a, b)                 // d = a + b
#define F_SUB(d, a, b)     AVX_MM256_SUB_PS(d, a, b)                 // d = a - b
#define F_MUL(d, a, b)     AVX_MM256_MUL_PS(d, a, b)                 // d = a * b
#define F_DIV(d, a, b)     AVX_MM256_DIV_PS(d, a, b)                 // d = a / b
#define F_SQRT(d, a)       AVX_MM256_SQRT_PS(d, a)                   // d = sqrt(a)
#define F_FMA(d, a, b)     FMA_MM256_FMADD_PS(a, b, d)               // d += a * b
#define F_FMS(d, a, b)     FMA_MM256_FNMADD_PS(a, b, d)              // d -= a * b

// d = a * b + c (d is not a or b)
#define F_MADD(d, a, b, c) \
        F_MOV(d, c)        \
        F_FMA(d, a, b)
#define F_MAX(d, a, b)     AVX_MM256_MAX_PS(d, a, b)                 // d = max(a, b)
#define F_ABS(d, a)        AVX_MM256_AND_PS(d, a, lanesc<>+0(SB))    // d = |a|
#define F_NEG(d, a)        AVX_MM256_XOR_PS(d, a, lanesc<>+32(SB))   // d = -a
#define F_FLOOR(d, a)      AVX_MM256_FLOOR_PS(d, a)                  // d = floor(a)
#define F_ROUND(d, a)      AVX_MM256_ROUND_PS(d, a, 8)               // d = a rounded to the nearest integer
#define F_TOINT(d, a)      AVX_MM256_CVTTPS_EPI32(d, a)              // d = int32(a), toward zero

// Masks: VBLENDVPS reads only the sign bit of each lane of the mask, so F_SIGNMASK is a
// copy (the lanes where a < 0 or a = -0 are selected). _mm256_blendv_ps(a, b, mask)
// takes b where the mask is set.
#define F_SIGNMASK(d, a)   VMOVAPS a, d                              // d = a < 0 (sign bit)
#define F_SELECT(m, a, b)  AVX_MM256_BLENDV_PS(m, b, a, m)           // m = m ? a : b

// Int32 arithmetic.
#define I_ADD(d, a, b)     AVX2_MM256_ADD_EPI32(d, a, b)             // d = a + b
#define I_SHL(d, a, n)     AVX2_MM256_SLLI_EPI32(d, a, n)            // d = a << n

// Int32 comparisons for the text kernels.
#define I_MIN(d, a, b)     AVX2_MM256_MIN_EPI32(d, a, b)             // d = min(a, b)
#define I_EQ(d, a, b)      AVX2_MM256_CMPEQ_EPI32(d, a, b)           // d = a == b ? ~0 : 0

// Bytes: 32 unsigned values in a register. B_LE uses LANE_TMP.
#define LANE_TMP           Y14
#define B_OR(d, a, b)      AVX2_MM256_OR_SI256(d, a, b)              // d = a | b
#define B_SUB(d, a, b)     AVX2_MM256_SUB_EPI8(d, a, b)              // d = a - b
#define B_EQ(d, a, b)      AVX2_MM256_CMPEQ_EPI8(d, a, b)            // d = a == b ? ~0 : 0
#define B_MASK(r, a)       AVX2_MM256_MOVEMASK_EPI8(r, a)            // r = the top bit of each byte

// d = a <= b ? ~0 : 0
#define B_LE(d, a, b)                                                            \
        AVX2_MM256_MIN_EPU8(LANE_TMP, a, b)     /* tmp = min(a, b)            */ \
        AVX2_MM256_CMPEQ_EPI8(d, a, LANE_TMP)   /* d   = a == tmp             */

// The constant tables (gelu.h, expsum.h): 8 copies of each float32, so that a constant is
// a memory operand of all lanes. UNIFORM_DATA(t, i, bits) writes constant i of t<>.
#define UNIFORM_BYTES      32

#define UNIFORM_DATA(t, i, bits)                  \
        DATA t<>+(i)*UNIFORM_BYTES+0(SB)/4,  bits \
        DATA t<>+(i)*UNIFORM_BYTES+4(SB)/4,  bits \
        DATA t<>+(i)*UNIFORM_BYTES+8(SB)/4,  bits \
        DATA t<>+(i)*UNIFORM_BYTES+12(SB)/4, bits \
        DATA t<>+(i)*UNIFORM_BYTES+16(SB)/4, bits \
        DATA t<>+(i)*UNIFORM_BYTES+20(SB)/4, bits \
        DATA t<>+(i)*UNIFORM_BYTES+24(SB)/4, bits \
        DATA t<>+(i)*UNIFORM_BYTES+28(SB)/4, bits

// Int8 dot products (qdot.h). A register has LANE_PARTS parts of 16 bytes; a part has 4
// bytes for each of its 4 int32 lanes (one lane for each row). I8_DOT needs |x| <= 127
// (VPSIGNB). The lanes of a register are 2 groups of 4 lanes (the halves of 128 bits);
// I_FOLD adds them. The macros use LANE_ITMP and LANE_ITMP2; the constants are in
// lanesi<> (LANES_INT_TABLE).
#define LANE_BYTES         32
#define LANE_PARTS         2
#define LANE_ITMP          Y11
#define LANE_ITMPX         X11
#define LANE_ITMP2         Y12
#define LANE_ITMP2X        X12
#define LANE_KONES         lanesi<>+0(SB)                            // 1 in each 16-bit lane
#define LANE_K0F           lanesi<>+32(SB)                           // 0x0f in each byte
#define LANE_K88           lanesi<>+64(SB)                           // 0x88 in each byte
#define LANE_KBITS         lanesi<>+96(SB)                           // 1, 2, 4 .. 128, again
#define LANE_KSHUF         lanesi<>+128(SB)                          // the bytes 0, 1 | 2, 3, 8 times each
#define LANE_KPERM(s)      lanesi<>+160+32*(s)(SB)                   // the int32 2s (4 lanes), 2s+1 (4 lanes)

// The constants of the int8 macros: one DATA line for each 8 bytes.
#define LANES_INT_TABLE                              \
        DATA lanesi<>+0(SB)/8,   $0x0001000100010001 \
        DATA lanesi<>+8(SB)/8,   $0x0001000100010001 \
        DATA lanesi<>+16(SB)/8,  $0x0001000100010001 \
        DATA lanesi<>+24(SB)/8,  $0x0001000100010001 \
        DATA lanesi<>+32(SB)/8,  $0x0f0f0f0f0f0f0f0f \
        DATA lanesi<>+40(SB)/8,  $0x0f0f0f0f0f0f0f0f \
        DATA lanesi<>+48(SB)/8,  $0x0f0f0f0f0f0f0f0f \
        DATA lanesi<>+56(SB)/8,  $0x0f0f0f0f0f0f0f0f \
        DATA lanesi<>+64(SB)/8,  $0x8888888888888888 \
        DATA lanesi<>+72(SB)/8,  $0x8888888888888888 \
        DATA lanesi<>+80(SB)/8,  $0x8888888888888888 \
        DATA lanesi<>+88(SB)/8,  $0x8888888888888888 \
        DATA lanesi<>+96(SB)/8,  $0x8040201008040201 \
        DATA lanesi<>+104(SB)/8, $0x8040201008040201 \
        DATA lanesi<>+112(SB)/8, $0x8040201008040201 \
        DATA lanesi<>+120(SB)/8, $0x8040201008040201 \
        DATA lanesi<>+128(SB)/8, $0x0000000000000000 \
        DATA lanesi<>+136(SB)/8, $0x0101010101010101 \
        DATA lanesi<>+144(SB)/8, $0x0202020202020202 \
        DATA lanesi<>+152(SB)/8, $0x0303030303030303 \
        DATA lanesi<>+160(SB)/8, $0x0000000000000000 \
        DATA lanesi<>+168(SB)/8, $0x0000000000000000 \
        DATA lanesi<>+176(SB)/8, $0x0000000100000001 \
        DATA lanesi<>+184(SB)/8, $0x0000000100000001 \
        DATA lanesi<>+192(SB)/8, $0x0000000200000002 \
        DATA lanesi<>+200(SB)/8, $0x0000000200000002 \
        DATA lanesi<>+208(SB)/8, $0x0000000300000003 \
        DATA lanesi<>+216(SB)/8, $0x0000000300000003 \
        DATA lanesi<>+224(SB)/8, $0x0000000400000004 \
        DATA lanesi<>+232(SB)/8, $0x0000000400000004 \
        DATA lanesi<>+240(SB)/8, $0x0000000500000005 \
        DATA lanesi<>+248(SB)/8, $0x0000000500000005 \
        DATA lanesi<>+256(SB)/8, $0x0000000600000006 \
        DATA lanesi<>+264(SB)/8, $0x0000000600000006 \
        DATA lanesi<>+272(SB)/8, $0x0000000700000007 \
        DATA lanesi<>+280(SB)/8, $0x0000000700000007 \
        GLOBL lanesi<>(SB), RODATA|NOPTR, $288

#define B_AND(d, a, b)     AVX2_MM256_AND_SI256(d, a, b)             // d = a & b
#define B_XOR(d, a, b)     AVX2_MM256_XOR_SI256(d, a, b)             // d = a ^ b
#define H_SHR(d, a, n)     AVX2_MM256_SRLI_EPI16(d, a, n)            // d = a >> n (16-bit lanes)
#define I_SUB(d, a, b)     AVX2_MM256_SUB_EPI32(d, a, b)             // d = a - b
#define I_TOF(d, a)        AVX_MM256_CVTEPI32_PS(d, a)               // d = float32(a)

// d += the sums of 4 products w * x in each int32 lane (signed bytes, |x| <= 127)
#define I8_DOT(d, w, x)                                                          \
        AVX2_MM256_ABS_EPI8(LANE_ITMP, w)       /* t1 = |w|, unsigned         */ \
        AVX2_MM256_SIGN_EPI8(LANE_ITMP2, x, w)  /* t2 = x with the sign of w  */ \
        AVX2_MM256_MADDUBS_EPI16(LANE_ITMP, LANE_ITMP, LANE_ITMP2) /* pairs   */ \
        AVX2_MM256_MADD_EPI16(LANE_ITMP, LANE_ITMP, LANE_KONES) /* 4 bytes    */ \
        AVX2_MM256_ADD_EPI32(d, d, LANE_ITMP)   /* d   = d + t1               */

// d += the sums of 4 products u * x in each int32 lane (u unsigned, at most 15)
#define U8_DOT(d, u, x)                                                          \
        AVX2_MM256_MADDUBS_EPI16(LANE_ITMP, u, x) /* t1 = u * x, pairs        */ \
        AVX2_MM256_MADD_EPI16(LANE_ITMP, LANE_ITMP, LANE_KONES) /* 4 bytes    */ \
        AVX2_MM256_ADD_EPI32(d, d, LANE_ITMP)   /* d   = d + t1               */

// d = the 4 bytes of x for the parts of step s in each lane: part 2s (the low half)
// and 2s+1 (the high half) of the 32 bytes at (r)
#define X_PART(d, s, r)                                                          \
        VMOVDQU LANE_KPERM(s), d                /* d   = the index of step s  */ \
        AVX2_MM256_PERMUTEVAR8X32_EPI32(d, (r), d) /* d = x by the index      */

// d = the 32 values of step s (0) of the 16 bytes of Q4 at p: the low 4 bits of byte j
// (value j), then the high 4 bits (value 16+j), unsigned
#define B_NIBSTEP(d, p, s)                                                       \
        VMOVDQU p, LANE_ITMPX                   /* t1  = the 16 bytes         */ \
        AVX2_MM256_SRLI_EPI16(LANE_ITMP2X, LANE_ITMPX, 4) /* t2 = t1 >> 4     */ \
        AVX2_MM256_INSERTI128_SI256(d, LANE_ITMP, LANE_ITMP2X, 1) /* t1 | t2  */ \
        AVX2_MM256_AND_SI256(d, d, LANE_K0F)    /* d   = 4 bits in each byte  */

// d = the masks of the 32 values of step s (0) of the 4 bytes of Q1 at p: ~0 where bit
// j%8 of byte j/8 is 1, else 0
#define B_BITSTEP(d, p, s)                                                       \
        AVX2_MM256_BROADCASTD_EPI32(d, p)       /* d   = the 4 bytes, 8 times */ \
        AVX2_MM256_SHUFFLE_EPI8(d, d, LANE_KSHUF) /* byte j/8 in byte j       */ \
        AVX2_MM256_AND_SI256(d, d, LANE_KBITS)  /* d   = bit j%8 of the byte  */ \
        AVX2_MM256_CMPEQ_EPI8(d, d, LANE_KBITS) /* d   = the bit is 1         */

// a0 = in each group of 4 lanes, lane k the sum of the 4 lanes of ak (a1..a3 change)
#define I_HSUM4(a0, a1, a2, a3)                                                  \
        AVX2_MM256_HADD_EPI32(a0, a0, a1)       /* a0  = a0, a1 by pairs      */ \
        AVX2_MM256_HADD_EPI32(a2, a2, a3)       /* a2  = a2, a3 by pairs      */ \
        AVX2_MM256_HADD_EPI32(a0, a0, a2)       /* a0  = the 4 sums           */

// x = the sums of the 2 groups of 4 lanes of y (x is the low half of y)
#define I_FOLD(x, y)                                                             \
        AVX2_MM256_EXTRACTI128_SI256(LANE_ITMPX, y, 1) /* t1 = the high half  */ \
        SSE2_MM_ADD_EPI32_VEX(x, x, LANE_ITMPX) /* x  = x + t1               */

// d = *p0, *p1, *p2, *p3 (4 lanes, X registers)
#define F_LOAD4(d, p0, p1, p2, p3)                                               \
        SSE_MM_LOAD_SS_VEX(d, p0)               /* d   = *p0, 0, 0, 0         */ \
        SSE41_MM_INSERT_PS_VEX(d, d, p1, 0x10)  /* lane 1 = *p1               */ \
        SSE41_MM_INSERT_PS_VEX(d, d, p2, 0x20)  /* lane 2 = *p2               */ \
        SSE41_MM_INSERT_PS_VEX(d, d, p3, 0x30)  /* lane 3 = *p3               */

// The int32 macros of the Q8 encoder (qencode.h). I_HMAX and I_HADD use LANE_ITMP.
#define I_MAX(d, a, b)     AVX2_MM256_MAX_EPI32(d, a, b)             // d = max(a, b)
#define I_SAR(d, a, n)     AVX2_MM256_SRAI_EPI32(d, a, n)            // d = a >> n, arithmetic
#define B_ANDNOT(d, a, b)  AVX2_MM256_ANDNOT_SI256(d, a, b)          // d = ~a & b
#define F_SPREAD(y, x)     AVX2_MM256_BROADCASTSS_PS(y, x)           // y = lane 0 of x in all lanes
#define F_STORE1(p, a)     SSE_MM_STORE_SS_VEX(p, a)                 // *p = lane 0 of a

// x = the max of the lanes of y in the 4 lanes of x (x is the low half of y)
#define I_HMAX(x, y)                                                               \
        AVX2_MM256_EXTRACTI128_SI256(LANE_ITMPX, y, 1) /* t1 = the high half  */   \
        AVX2_MM256_MAX_EPI32(x, x, LANE_ITMPX)  /* x   = max of the halves    */   \
        AVX2_MM256_SHUFFLE_EPI32(LANE_ITMPX, x, 0x4e) /* t1 = the pairs swapped */ \
        AVX2_MM256_MAX_EPI32(x, x, LANE_ITMPX)  /* x   = max of the pairs     */   \
        AVX2_MM256_SHUFFLE_EPI32(LANE_ITMPX, x, 0xb1) /* t1 = the lanes swapped */ \
        AVX2_MM256_MAX_EPI32(x, x, LANE_ITMPX)  /* x   = the max              */

// x = the sum of the lanes of y in the 4 lanes of x (x is the low half of y)
#define I_HADD(x, y)                                                               \
        AVX2_MM256_EXTRACTI128_SI256(LANE_ITMPX, y, 1) /* t1 = the high half  */   \
        AVX2_MM256_ADD_EPI32(x, x, LANE_ITMPX)  /* x   = sum of the halves    */   \
        AVX2_MM256_SHUFFLE_EPI32(LANE_ITMPX, x, 0x4e) /* t1 = the pairs swapped */ \
        AVX2_MM256_ADD_EPI32(x, x, LANE_ITMPX)  /* x   = sum of the pairs     */   \
        AVX2_MM256_SHUFFLE_EPI32(LANE_ITMPX, x, 0xb1) /* t1 = the lanes swapped */ \
        AVX2_MM256_ADD_EPI32(x, x, LANE_ITMPX)  /* x   = the sum              */

// *p = the int32 lanes of a (-128..127) as bytes, 8 bytes; a changes (ax is its low half)
#define I_STOREB(p, a, ax)                                                        \
        AVX2_MM256_PACKS_EPI32(a, a, a)         /* 16-bit values, by halves   */  \
        AVX2_MM256_PACKS_EPI16(a, a, a)         /* bytes, by halves           */  \
        AVX2_MM256_EXTRACTI128_SI256(LANE_ITMPX, a, 1) /* t1 = the high half  */  \
        SSE2_MM_UNPACKLO_EPI32_VEX(ax, ax, LANE_ITMPX) /* the 8 bytes in order */ \
        SSE2_MM_STOREL_PD_VEX(p, ax)            /* *p  = the 8 bytes          */

// The byte loads of the decoders (decode.h): LANE_BYTES/4 bytes at p as int32 lanes.
#define I_LOADB(d, p)      AVX2_MM256_CVTEPI8_EPI32(d, p)            // d = int32(int8(*p)), 8 bytes
#define I_LOADBU(d, p)     AVX2_MM256_CVTEPU8_EPI32(d, p)            // d = int32(*p), 8 bytes
#define I_BCAST(d, p)      AVX2_MM256_BROADCASTD_EPI32(d, p)         // d = the int32 at p in all lanes

// The float macros of the layernorm kernels (layernorm.h). They use LANE_TMP (LANE_TMPX is
// its low half).
#define LANE_TMPX          X14

// a = the sum of the lanes of a in all lanes
#define F_HSUM(a)                                                                 \
        AVX_MM256_PERMUTE2F128_PS(LANE_TMP, a, a, 1) /* t = the halves swapped */ \
        AVX_MM256_ADD_PS(a, a, LANE_TMP)        /* a   = sum of the halves    */  \
        AVX_MM256_PERMUTE_PS(LANE_TMP, a, 0x4e) /* t   = the pairs swapped    */  \
        AVX_MM256_ADD_PS(a, a, LANE_TMP)        /* a   = sum of the pairs     */  \
        AVX_MM256_PERMUTE_PS(LANE_TMP, a, 0xb1) /* t   = the lanes swapped    */  \
        AVX_MM256_ADD_PS(a, a, LANE_TMP)        /* a   = the sum              */

// d = float32(r) in all lanes (r an int32 in a register)
#define F_SETI(d, r)                                                             \
        SSE_MM_CVTSI32_SS_VEX(LANE_TMPX, LANE_TMPX, r) /* t = float32(r)      */ \
        AVX2_MM256_BROADCASTSS_PS(d, LANE_TMPX) /* d   = t in all lanes       */

// d = float32(*p) in all lanes (p a float64 in memory)
#define F_SETD(d, p)                                                             \
        SSE2_MM_CVTSD_SS_VEX(LANE_TMPX, LANE_TMPX, p) /* t = float32(*p)      */ \
        AVX2_MM256_BROADCASTSS_PS(d, LANE_TMPX) /* d   = t in all lanes       */

// The float64 macros of the ExpScores kernels (expscores.h): 4 float64 lanes in a Y
// register; their int32 values are in the X register (I_GT, I_ADD, I_SUB, B_AND). D_SUM
// uses LANE_TMPX. DUNIFORM_DATA(t, i, bits) writes the float64 constant i of t<>.
#define DUNIFORM_DATA(t, i, bits)                 \
        DATA t<>+(i)*UNIFORM_BYTES+0(SB)/8,  bits \
        DATA t<>+(i)*UNIFORM_BYTES+8(SB)/8,  bits \
        DATA t<>+(i)*UNIFORM_BYTES+16(SB)/8, bits \
        DATA t<>+(i)*UNIFORM_BYTES+24(SB)/8, bits
#define D_UNIFORM(d, p)    AVX_MM256_BROADCAST_SD(d, p)              // d = the float64 at p in all lanes
#define D_LOADF(d, p)      AVX_MM256_CVTPS_PD(d, p)                  // d = float64 of the 4 float32 at p
#define D_ADD(d, a, b)     AVX_MM256_ADD_PD(d, a, b)                 // d = a + b
#define D_SUB(d, a, b)     AVX_MM256_SUB_PD(d, a, b)                 // d = a - b
#define D_MUL(d, a, b)     AVX_MM256_MUL_PD(d, a, b)                 // d = a * b
#define D_DIV(d, a, b)     AVX_MM256_DIV_PD(d, a, b)                 // d = a / b
#define D_FMS(d, a, b)     FMA_MM256_FNMADD_PD(a, b, d)              // d -= a * b, one rounding

// d = a * b + c, one rounding (d is not a or b)
#define D_MADD(d, a, b, c)          \
        VMOVUPD c, d                \
        FMA_MM256_FMADD_PD(a, b, d)
#define D_EQ(d, a, b)      AVX_MM256_CMP_PD(d, a, b, 0)              // d = a == b ? ~0 : 0
#define D_TOI(i, a)        AVX_MM256_CVTPD_EPI32(i, a)               // i = int32(a), rounded as MXCSR says
#define D_FROMI(d, i)      AVX_MM256_CVTEPI32_PD(d, i)               // d = float64(i)
#define D_MASKI(d, i)      AVX2_MM256_CVTEPI32_EPI64(d, i)           // d = the int32 masks of i, 64 bits each
#define I_GT(d, a, b)      SSE2_MM_CMPGT_EPI32_VEX(d, a, b)          // d = a > b ? ~0 : 0 (int32)
#define D_STORE1(p, a)     SSE2_MM_STORE_SD_VEX(p, a)                // *p = lane 0 of a

// d = the int32 lanes of i (0 or more) as the exponent bits of float64 lanes: i << 52
#define D_EXP52(d, i)                   \
        AVX2_MM256_CVTEPU32_EPI64(d, i) \
        AVX2_MM256_SLLI_EPI64(d, d, 52)

// s += lane 0, 1, 2 and 3 of a, in this order (s and ax are X registers, ax the low half of a)
#define D_SUM(s, a, ax)                                                           \
        SSE2_MM_ADD_SD_VEX(s, s, ax)            /* s   = s + lane 0           */  \
        SSE2_MM_UNPACKHI_PD_VEX(LANE_TMPX, ax, ax) /* t = lane 1              */  \
        SSE2_MM_ADD_SD_VEX(s, s, LANE_TMPX)     /* s   = s + lane 1           */  \
        AVX_MM256_EXTRACTF128_PD(LANE_TMPX, a, 1) /* t = lanes 2 and 3        */  \
        SSE2_MM_ADD_SD_VEX(s, s, LANE_TMPX)     /* s   = s + lane 2           */  \
        SSE2_MM_UNPACKHI_PD_VEX(LANE_TMPX, LANE_TMPX, LANE_TMPX) /* t = lane 3 */ \
        SSE2_MM_ADD_SD_VEX(s, s, LANE_TMPX)     /* s   = s + lane 3           */

// The shuffles of the pack kernels (packcols.h), in each 128-bit part of the registers.
#define F_UNPACKLO(d, a, b) AVX_MM256_UNPACKLO_PS(d, a, b)           // d = a0, b0, a1, b1
#define F_UNPACKHI(d, a, b) AVX_MM256_UNPACKHI_PS(d, a, b)           // d = a2, b2, a3, b3
#define F_SHUFFLE(d, a, b, imm) AVX_MM256_SHUFFLE_PS(d, a, b, imm)   // d = 2 lanes of a, 2 of b (imm)

// The float16 macros of the KV cache kernels (half.h): F16C, which the avx2 set needs
// (HasAVX2FMA). The conversions round to the nearest, ties to even, as FloatHalf. No
// constants. F_HSUM4 uses LANE_TMPX. m is a memory operand of 16 bytes of halves.
#define LANES_HALF_TABLE
#define H_LOAD(d, m)       F16C_MM256_CVTPH_PS(d, m)                 // d = the float32 values of the 8 halves at m
#define H_STORE(m, v)      F16C_MM256_CVTPS_PH(m, v, 0)              // m = the 8 halves nearest to v

// The NaN flag of encodeh: VCVTPS2PH keeps the payload of a NaN, and the Go wrapper changes
// such a half into sign | 0x7e00 (as FloatHalf and PyTorch) when the flag is set. a (a
// vector register) gets ~0 in the lanes where a value was NaN; H_NAN uses LANE_TMP; m of
// H_NAN_FLAG is the bool result.
#define H_NAN_INIT(a)      AVX_MM256_XOR_PS(a, a, a)                 // a = 0

#define H_NAN(a, v)                                                       \
        AVX_MM256_CMP_PS(LANE_TMP, v, v, 3) /* t = ~0 in the NaN lanes */ \
        AVX_MM256_OR_PS(a, a, LANE_TMP)     /* a = a | t               */

#define H_NAN_FLAG(a, m)                         \
        VPTEST  a, a      /* ZF = no NaN lane */ \
        SETNE   m
#define H_QUIET(d)                                                   // F16C sets the quiet bit of a NaN

// d = the float32 values of the 8 bfloat16 values at m (16 bytes): the bits shifted left by 16
#define BF_LOAD(d, m)                   \
        AVX2_MM256_CVTEPU16_EPI32(d, m) \
        AVX2_MM256_SLLI_EPI32(d, d, 16)

// x = lane k the sum of the lanes of ak, k = 0..3 (x is the low half of a0; a1..a3
// change; y0..y3 are the names of the Y parts for AVX-512, not used here)
#define F_HSUM4(x, a0, a1, a2, a3, y0, y1, y2, y3)                               \
        AVX_MM256_HADD_PS(a0, a0, a1)           /* a0  = a0, a1 by pairs      */ \
        AVX_MM256_HADD_PS(a2, a2, a3)           /* a2  = a2, a3 by pairs      */ \
        AVX_MM256_HADD_PS(a0, a0, a2)           /* a0  = the 4 sums, 2 halves */ \
        AVX_MM256_EXTRACTF128_PS(LANE_TMPX, a0, 1) /* t = the high half       */ \
        SSE_MM_ADD_PS_VEX(x, x, LANE_TMPX)      /* x   = the 4 sums           */
#define F_STORE4(m, x)     SSE_MM_STOREU_PS_VEX(m, x)                // m = the 4 lanes of x

// The blocks of Transpose (transpose.h), in Y registers (VEX): 4 x 4 values in each 128-bit
// part. v = the 4 lanes at m in the low part and the 4 lanes at mh in the high part (x is the
// X name of v).
#define F_LOAD4P(v, x, m, mh)                \
        SSE_MM_LOADU_PS_VEX(x, m)            \
        AVX_MM256_INSERTF128_PS(v, v, mh, 1)

// r0..r3 = the columns of the rows r0..r3 in each 128-bit part (t0..t3 change)
#define F_T4X4(r0, r1, r2, r3, t0, t1, t2, t3)                                   \
        AVX_MM256_UNPACKLO_PS(t0, r0, r1)       /* t0 = a0 b0 a1 b1           */ \
        AVX_MM256_UNPACKHI_PS(t1, r0, r1)       /* t1 = a2 b2 a3 b3           */ \
        AVX_MM256_UNPACKLO_PS(t2, r2, r3)       /* t2 = c0 d0 c1 d1           */ \
        AVX_MM256_UNPACKHI_PS(t3, r2, r3)       /* t3 = c2 d2 c3 d3           */ \
        AVX_MM256_SHUFFLE_PS(r0, t0, t2, 0x44)  /* r0 = a0 b0 c0 d0           */ \
        AVX_MM256_SHUFFLE_PS(r1, t0, t2, 0xee)  /* r1 = a1 b1 c1 d1           */ \
        AVX_MM256_SHUFFLE_PS(r2, t1, t3, 0x44)  /* r2 = a2 b2 c2 d2           */ \
        AVX_MM256_SHUFFLE_PS(r3, t1, t3, 0xee)  /* r3 = a3 b3 c3 d3           */

// The macros of the narrow kernel (narrow.h). U16_STORE2 changes a; I_HOR uses LANE_ITMPX.
// m = the low 16 bits of the int32 lanes of a, then of b, 32 bytes (exact for 0..65535;
// unsigned saturation for other values); mh is not used
#define U16_STORE2(m, mh, a, b)                                                  \
        AVX2_MM256_PACKUS_EPI32(a, a, b)        /* 16-bit values, by halves   */ \
        AVX2_MM256_PERMUTE4X64_EPI64(a, a, 0xd8) /* the halves in order       */ \
        F_MOV(m, a)                             /* m   = the 16 values        */

// x = the OR of the lanes of y in lane 0 of x (x is the low half of y)
#define I_HOR(x, y)                                                              \
        AVX2_MM256_EXTRACTI128_SI256(LANE_ITMPX, y, 1) /* t1 = the high half  */ \
        SSE2_MM_OR_SI128_VEX(x, x, LANE_ITMPX)  /* x   = OR of the halves     */ \
        SSE2_MM_SHUFFLE_EPI32_VEX(LANE_ITMPX, x, 0x4e) /* t1 = pairs swapped  */ \
        SSE2_MM_OR_SI128_VEX(x, x, LANE_ITMPX)  /* x   = OR of the pairs      */ \
        SSE2_MM_SHUFFLE_EPI32_VEX(LANE_ITMPX, x, 0xb1) /* t1 = lanes swapped  */ \
        SSE2_MM_OR_SI128_VEX(x, x, LANE_ITMPX)  /* x   = the OR               */
#define I_LANE0(r, x)      SSE2_MM_CVTSI128_SI32_VEX(r, x)           // r = lane 0 of x (32 bits)

// The steps of LANE_BYTES in 128, 64 and 32 bytes: m(0), m(1) ...
#define LANE_STEPS128(m) \
        m(0)             \
        m(1)             \
        m(2)             \
        m(3)

#define LANE_STEPS64(m) \
        m(0)            \
        m(1)

#define LANE_STEPS32(m)    m(0)

// The steps of 128 bytes with a register for each step: m(0, Y0), m(1, Y1) ... (the
// values of o in the registers of half.h).
#define LANE_STEPS128R(m) \
        m(0, Y0)          \
        m(1, Y1)          \
        m(2, Y2)          \
        m(3, Y3)

// The steps of 64 bytes with two registers of LANE_STEPS128R for each step: the register
// of step s and of step s + 2 (the two halves of a Q4 block, kvq8.h).
#define LANE_STEPS64RR(m) \
        m(0, Y0, Y2)      \
        m(1, Y1, Y3)

// The end of a kernel: VZEROUPPER after Y registers.
#define LANE_END           VZEROUPPER
