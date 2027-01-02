// Lane macros for the AVX-512 kernels: the same names and meaning as lanes_avx2_amd64.h
// (the ISPC model: varying values and uniform values; the destination first, then the
// operands in math order). Needs AVX512F, AVX512DQ, AVX512BW and AVX512VL, and
// AVX512VNNI for the byte products.
//
// Two widths:
//   - Z (the default): the macros take Z registers (16 lanes, 64 bytes) or X registers.
//     The last operand (b) can be a memory operand of 64 bytes (16 for X). A comparison
//     sets the mask register K1, then a vector of ~0 and 0 (as AVX2).
//   - Y (the kernel defines LANES_Y before it includes this file): for the kernels with
//     blocks of 32 bytes (qdot.h). The macros are those of lanes_avx2_amd64.h; the byte
//     products are VPDPBUSD (AVX512VNNI with AVX512VL, 8 lanes).
//
// Each macro is one row: the name and arguments, the macro of simd/arch (arch_amd64.h,
// named after its intrinsic), the meaning.

#ifdef LANES_Y

#include "lanes_avx2_amd64.h"

// The byte products of VPDPBUSD: unsigned bytes times signed bytes. I8_DOT gives w + 128
// (w XOR 0x80) times x, exact for all bytes; LANE_I8_BIAS tells the kernel to subtract
// 128 times the sum of x after the block (I8_UNBIAS).
#undef I8_DOT
#undef U8_DOT

#define LANE_I8_BIAS

// The constant of I8_DOT: 0x80 in each byte.
DATA   lanesv<>+0(SB)/8,  $0x8080808080808080
DATA   lanesv<>+8(SB)/8,  $0x8080808080808080
DATA   lanesv<>+16(SB)/8, $0x8080808080808080
DATA   lanesv<>+24(SB)/8, $0x8080808080808080
GLOBL  lanesv<>(SB), RODATA|NOPTR, $32

#define LANE_K80           lanesv<>+0(SB)                            // 0x80 in each byte

// d += the sums of 4 products (w + 128) * x in each int32 lane (signed bytes, all values)
#define I8_DOT(d, w, x)                                                           \
        AVX2_MM256_XOR_SI256(LANE_ITMP, w, LANE_K80) /* t1 = w + 128, unsigned */ \
        AVX512VNNI_MM256_DPBUSD_EPI32(d, LANE_ITMP, x) /* d += t1 * x, 4 bytes */

// d += the sums of 4 products u * x in each int32 lane (u unsigned)
#define U8_DOT(d, u, x)    AVX512VNNI_MM256_DPBUSD_EPI32(d, u, x)    // d += u * x, 4 bytes

// d = d - (c << n): c is the sum of x in all lanes (X registers); I8_UNBIAS uses LANE_ITMP
#define I8_UNBIAS(d, c, n)                                                       \
        I_SHL(LANE_ITMPX, c, n)                 /* t1  = c << n               */ \
        I_SUB(d, d, LANE_ITMPX)                 /* d   = d - t1               */

#else

#include "arch_amd64.h"

// The constants of the macros, 16 lanes each: the absolute-value mask (+0) and the sign
// bit (+64).
DATA   lanesc<>+0(SB)/8,   $0x7fffffff7fffffff
DATA   lanesc<>+8(SB)/8,   $0x7fffffff7fffffff
DATA   lanesc<>+16(SB)/8,  $0x7fffffff7fffffff
DATA   lanesc<>+24(SB)/8,  $0x7fffffff7fffffff
DATA   lanesc<>+32(SB)/8,  $0x7fffffff7fffffff
DATA   lanesc<>+40(SB)/8,  $0x7fffffff7fffffff
DATA   lanesc<>+48(SB)/8,  $0x7fffffff7fffffff
DATA   lanesc<>+56(SB)/8,  $0x7fffffff7fffffff
DATA   lanesc<>+64(SB)/8,  $0x8000000080000000
DATA   lanesc<>+72(SB)/8,  $0x8000000080000000
DATA   lanesc<>+80(SB)/8,  $0x8000000080000000
DATA   lanesc<>+88(SB)/8,  $0x8000000080000000
DATA   lanesc<>+96(SB)/8,  $0x8000000080000000
DATA   lanesc<>+104(SB)/8, $0x8000000080000000
DATA   lanesc<>+112(SB)/8, $0x8000000080000000
DATA   lanesc<>+120(SB)/8, $0x8000000080000000
GLOBL  lanesc<>(SB), RODATA|NOPTR, $128

// The scratch registers of the macros (Z16..Z31 are not in the kernels of AVX2) and the
// mask register of the comparisons.
#define LANE_TMP           Z30
#define LANE_ITMP          Z31
#define LANE_K             K1

// Moves. A copy has no intrinsic, so F_MOV and F_SIGNMASK are Go instructions; the
// pointer step of F_UNIFORM is ADDQ.
#define F_MOV(d, a)        VMOVUPS a, d                              // d = a (a can be memory)
#define F_STORE(m, v, vf)  F_MOV(m, v)                               // m = v (vf names v on arm64)
#define B_ANDM(d, a, m)    B_AND(d, a, m)                            // d = a & m, m in memory
#define F_ZERO(d)          AVX512F_MM512_SETZERO_PS(d)               // d = 0

// d = *p in all lanes; p += 4
#define F_UNIFORM(d, p)                      \
        AVX512F_MM512_BROADCASTSS_PS(d, (p)) \
        ADDQ $4, p

// Float arithmetic.
#define F_ADD(d, a, b)     AVX512F_MM512_ADD_PS(d, a, b)             // d = a + b
#define F_SUB(d, a, b)     AVX512F_MM512_SUB_PS(d, a, b)             // d = a - b
#define F_MUL(d, a, b)     AVX512F_MM512_MUL_PS(d, a, b)             // d = a * b
#define F_DIV(d, a, b)     AVX512F_MM512_DIV_PS(d, a, b)             // d = a / b
#define F_SQRT(d, a)       AVX512F_MM512_SQRT_PS(d, a)               // d = sqrt(a)
#define F_FMA(d, a, b)     AVX512F_MM512_FMADD_PS(a, b, d)           // d += a * b
#define F_FMS(d, a, b)     AVX512F_MM512_FNMADD_PS(a, b, d)          // d -= a * b

// d = a * b + c (d is not a or b)
#define F_MADD(d, a, b, c) \
        F_MOV(d, c)        \
        F_FMA(d, a, b)
#define F_MAX(d, a, b)     AVX512F_MM512_MAX_PS(d, a, b)             // d = max(a, b)
#define F_ABS(d, a)        AVX512F_MM512_AND_EPI32(d, a, lanesc<>+0(SB)) // d = |a|
#define F_NEG(d, a)        AVX512F_MM512_XOR_EPI32(d, a, lanesc<>+64(SB)) // d = -a
#define F_FLOOR(d, a)      AVX512F_MM512_ROUNDSCALE_PS(d, a, 9)      // d = floor(a)
#define F_ROUND(d, a)      AVX512F_MM512_ROUNDSCALE_PS(d, a, 8)      // d = round(a), ties to even
#define F_TOINT(d, a)      AVX512F_MM512_CVTTPS_EPI32(d, a)          // d = int32(a), toward zero

// Masks: as with AVX2, F_SIGNMASK is a copy, and F_SELECT reads the sign bit of each
// lane of m (VPMOVD2M into LANE_K, then VBLENDMPS). _mm512_mask_blend_ps(k, a, b) takes
// b where k is set.
#define F_SIGNMASK(d, a)   VMOVAPS a, d                              // d = a < 0 (sign bit)

// m = m ? a : b
#define F_SELECT(m, a, b)                                                        \
        AVX512DQ_MM512_MOVEPI32_MASK(LANE_K, m) /* k   = the sign bits of m   */ \
        AVX512F_MM512_MASK_BLEND_PS(m, LANE_K, b, a) /* m = k ? a : b         */

// Int32 arithmetic.
#define I_ADD(d, a, b)     AVX512F_MM512_ADD_EPI32(d, a, b)          // d = a + b
#define I_SHL(d, a, n)     AVX512F_MM512_SLLI_EPI32(d, a, n)         // d = a << n

// Int32 comparisons for the text kernels.
#define I_MIN(d, a, b)     AVX512F_MM512_MIN_EPI32(d, b, a)          // d = min(a, b)

// d = a == b ? ~0 : 0
#define I_EQ(d, a, b)                                                            \
        AVX512F_MM512_CMPEQ_EPI32_MASK(LANE_K, a, b) /* k = a == b            */ \
        AVX512DQ_MM512_MOVM_EPI32(d, LANE_K)    /* d   = k as ~0 and 0        */

// Bytes: 64 unsigned values in a register.
#define B_OR(d, a, b)      AVX512F_MM512_OR_SI512(d, a, b)           // d = a | b
#define B_SUB(d, a, b)     AVX512BW_MM512_SUB_EPI8(d, a, b)          // d = a - b

// d = a == b ? ~0 : 0
#define B_EQ(d, a, b)                                                            \
        AVX512BW_MM512_CMPEQ_EPI8_MASK(LANE_K, a, b) /* k = a == b            */ \
        AVX512BW_MM512_MOVM_EPI8(d, LANE_K)     /* d   = k as ~0 and 0        */

// r = the top bit of each byte (64 bits)
#define B_MASK(r, a)                                                             \
        AVX512BW_MM512_MOVEPI8_MASK(LANE_K, a)  /* k   = the top bits         */ \
        AVX512BW_CVTMASK64_U64(r, LANE_K)       /* r   = k                    */

// d = a <= b ? ~0 : 0
#define B_LE(d, a, b)                                                            \
        AVX512BW_MM512_CMPLE_EPU8_MASK(LANE_K, a, b) /* k = a <= b            */ \
        AVX512BW_MM512_MOVM_EPI8(d, LANE_K)     /* d   = k as ~0 and 0        */

// The constant tables (gelu.h, expsum.h): 16 copies of each float32, so that a constant
// is a memory operand of all lanes. UNIFORM_DATA(t, i, bits) writes constant i of t<>.
#define UNIFORM_BYTES      64

#define UNIFORM_DATA(t, i, bits)                  \
        DATA t<>+(i)*UNIFORM_BYTES+0(SB)/4,  bits \
        DATA t<>+(i)*UNIFORM_BYTES+4(SB)/4,  bits \
        DATA t<>+(i)*UNIFORM_BYTES+8(SB)/4,  bits \
        DATA t<>+(i)*UNIFORM_BYTES+12(SB)/4, bits \
        DATA t<>+(i)*UNIFORM_BYTES+16(SB)/4, bits \
        DATA t<>+(i)*UNIFORM_BYTES+20(SB)/4, bits \
        DATA t<>+(i)*UNIFORM_BYTES+24(SB)/4, bits \
        DATA t<>+(i)*UNIFORM_BYTES+28(SB)/4, bits \
        DATA t<>+(i)*UNIFORM_BYTES+32(SB)/4, bits \
        DATA t<>+(i)*UNIFORM_BYTES+36(SB)/4, bits \
        DATA t<>+(i)*UNIFORM_BYTES+40(SB)/4, bits \
        DATA t<>+(i)*UNIFORM_BYTES+44(SB)/4, bits \
        DATA t<>+(i)*UNIFORM_BYTES+48(SB)/4, bits \
        DATA t<>+(i)*UNIFORM_BYTES+52(SB)/4, bits \
        DATA t<>+(i)*UNIFORM_BYTES+56(SB)/4, bits \
        DATA t<>+(i)*UNIFORM_BYTES+60(SB)/4, bits

// The int32 macros of the Q8 encoder (qencode.h): a step is LANE_BYTES bytes.
#define LANE_BYTES         64
#define I_SUB(d, a, b)     AVX512F_MM512_SUB_EPI32(d, a, b)          // d = a - b
#define I_TOF(d, a)        AVX512F_MM512_CVTEPI32_PS(d, a)           // d = float32(a)
#define B_AND(d, a, b)     AVX512F_MM512_AND_SI512(d, a, b)          // d = a & b
#define B_XOR(d, a, b)     AVX512F_MM512_XOR_SI512(d, a, b)          // d = a ^ b
// I_MIN and I_MAX give b, a to the intrinsics: their macros write VPMINSD a, b, d (the
// other macros b, a, d), and b can be a memory operand only in the first place.
#define I_MAX(d, a, b)     AVX512F_MM512_MAX_EPI32(d, b, a)          // d = max(a, b)
#define I_SAR(d, a, n)     AVX512F_MM512_SRAI_EPI32(d, a, n)         // d = a >> n, arithmetic
#define B_ANDNOT(d, a, b)  AVX512F_MM512_ANDNOT_SI512(d, a, b)       // d = ~a & b
#define F_SPREAD(y, x)     AVX512F_MM512_BROADCASTSS_PS(y, x)        // y = lane 0 of x in all lanes
#define F_STORE1(p, a)     SSE_MM_STORE_SS_VEX(p, a)                 // *p = lane 0 of a

// x = the max of the lanes of y in all lanes of y (x is the low part of y); I_HMAX uses
// LANE_ITMP
#define I_HMAX(x, y)                                                                \
        AVX512F_MM512_SHUFFLE_I64X2(LANE_ITMP, y, y, 0x4e) /* t = halves swapped */ \
        AVX512F_MM512_MAX_EPI32(y, y, LANE_ITMP) /* y  = max of the halves    */    \
        AVX512F_MM512_SHUFFLE_I64X2(LANE_ITMP, y, y, 0xb1) /* t = 128s swapped */   \
        AVX512F_MM512_MAX_EPI32(y, y, LANE_ITMP) /* y  = max of the quarters  */    \
        AVX512F_MM512_SHUFFLE_EPI32(LANE_ITMP, y, 0x4e) /* t = pairs swapped */     \
        AVX512F_MM512_MAX_EPI32(y, y, LANE_ITMP) /* y  = max of the pairs     */    \
        AVX512F_MM512_SHUFFLE_EPI32(LANE_ITMP, y, 0xb1) /* t = lanes swapped */     \
        AVX512F_MM512_MAX_EPI32(y, y, LANE_ITMP) /* y  = the max              */

// x = the sum of the lanes of y in all lanes of y (x is the low part of y); I_HADD uses
// LANE_ITMP
#define I_HADD(x, y)                                                                \
        AVX512F_MM512_SHUFFLE_I64X2(LANE_ITMP, y, y, 0x4e) /* t = halves swapped */ \
        AVX512F_MM512_ADD_EPI32(y, y, LANE_ITMP) /* y  = sum of the halves    */    \
        AVX512F_MM512_SHUFFLE_I64X2(LANE_ITMP, y, y, 0xb1) /* t = 128s swapped */   \
        AVX512F_MM512_ADD_EPI32(y, y, LANE_ITMP) /* y  = sum of the quarters  */    \
        AVX512F_MM512_SHUFFLE_EPI32(LANE_ITMP, y, 0x4e) /* t = pairs swapped */     \
        AVX512F_MM512_ADD_EPI32(y, y, LANE_ITMP) /* y  = sum of the pairs     */    \
        AVX512F_MM512_SHUFFLE_EPI32(LANE_ITMP, y, 0xb1) /* t = lanes swapped */     \
        AVX512F_MM512_ADD_EPI32(y, y, LANE_ITMP) /* y  = the sum              */

// *p = the int32 lanes of a (-128..127) as bytes, 16 bytes (ax is not used)
#define I_STOREB(p, a, ax) AVX512F_MM512_CVTEPI32_EPI8(p, a)         // *p = the low bytes of a

// The byte loads of the decoders (decode.h): LANE_BYTES/4 bytes at p as int32 lanes.
#define I_LOADB(d, p)      AVX512F_MM512_CVTEPI8_EPI32(d, p)         // d = int32(int8(*p)), 16 bytes
#define I_LOADBU(d, p)     AVX512F_MM512_CVTEPU8_EPI32(d, p)         // d = int32(*p), 16 bytes
#define I_BCAST(d, p)      AVX512F_MM512_BROADCASTD_EPI32(d, p)      // d = the int32 at p in all lanes

// The float macros of the layernorm kernels (layernorm.h). They use LANE_TMP (LANE_TMPX is
// its low part).
#define LANE_TMPX          X30

// a = the sum of the lanes of a in all lanes
#define F_HSUM(a)                                                                     \
        AVX512F_MM512_SHUFFLE_F32X4(LANE_TMP, a, a, 0x4e) /* t = halves swapped    */ \
        AVX512F_MM512_ADD_PS(a, a, LANE_TMP)    /* a   = sum of the halves         */ \
        AVX512F_MM512_SHUFFLE_F32X4(LANE_TMP, a, a, 0xb1) /* t = 128s swapped      */ \
        AVX512F_MM512_ADD_PS(a, a, LANE_TMP)    /* a   = sum of the quarters       */ \
        AVX512F_MM512_PERMUTE_PS(LANE_TMP, a, 0x4e) /* t = the pairs swapped       */ \
        AVX512F_MM512_ADD_PS(a, a, LANE_TMP)    /* a   = sum of the pairs          */ \
        AVX512F_MM512_PERMUTE_PS(LANE_TMP, a, 0xb1) /* t = the lanes swapped       */ \
        AVX512F_MM512_ADD_PS(a, a, LANE_TMP)    /* a   = the sum                   */

// d = float32(r) in all lanes (r an int32 in a register)
#define F_SETI(d, r)                                                                  \
        SSE_MM_CVTSI32_SS_VEX(LANE_TMPX, LANE_TMPX, r) /* t = float32(r)           */ \
        AVX512F_MM512_BROADCASTSS_PS(d, LANE_TMPX) /* d = t in all lanes           */

// d = float32(*p) in all lanes (p a float64 in memory)
#define F_SETD(d, p)                                                                  \
        SSE2_MM_CVTSD_SS_VEX(LANE_TMPX, LANE_TMPX, p) /* t = float32(*p)           */ \
        AVX512F_MM512_BROADCASTSS_PS(d, LANE_TMPX) /* d = t in all lanes           */

// The float64 macros of the ExpScores kernels (expscores.h): 8 float64 lanes in a Z
// register; their int32 values are in the Y register (I_GT is the AVX2 instruction:
// Y0..Y15). D_SUM uses LANE_TMPX. DUNIFORM_DATA(t, i, bits) writes the float64 constant i
// of t<>.
#define DUNIFORM_DATA(t, i, bits)                 \
        DATA t<>+(i)*UNIFORM_BYTES+0(SB)/8,  bits \
        DATA t<>+(i)*UNIFORM_BYTES+8(SB)/8,  bits \
        DATA t<>+(i)*UNIFORM_BYTES+16(SB)/8, bits \
        DATA t<>+(i)*UNIFORM_BYTES+24(SB)/8, bits \
        DATA t<>+(i)*UNIFORM_BYTES+32(SB)/8, bits \
        DATA t<>+(i)*UNIFORM_BYTES+40(SB)/8, bits \
        DATA t<>+(i)*UNIFORM_BYTES+48(SB)/8, bits \
        DATA t<>+(i)*UNIFORM_BYTES+56(SB)/8, bits
#define D_UNIFORM(d, p)    AVX512F_MM512_BROADCASTSD_PD(d, p)        // d = the float64 at p in all lanes
#define D_LOADF(d, p)      AVX512F_MM512_CVTPS_PD(d, p)              // d = float64 of the 8 float32 at p
#define D_ADD(d, a, b)     AVX512F_MM512_ADD_PD(d, a, b)             // d = a + b
#define D_SUB(d, a, b)     AVX512F_MM512_SUB_PD(d, a, b)             // d = a - b
#define D_MUL(d, a, b)     AVX512F_MM512_MUL_PD(d, a, b)             // d = a * b
#define D_DIV(d, a, b)     AVX512F_MM512_DIV_PD(d, a, b)             // d = a / b
#define D_FMS(d, a, b)     AVX512F_MM512_FNMADD_PD(a, b, d)          // d -= a * b, one rounding

// d = a * b + c, one rounding (d is not a or b)
#define D_MADD(d, a, b, c)              \
        VMOVUPD c, d                    \
        AVX512F_MM512_FMADD_PD(a, b, d)

// d = a == b ? ~0 : 0
#define D_EQ(d, a, b)                                                            \
        AVX512F_MM512_CMP_PD_MASK(LANE_K, a, b, 0) /* k = a == b              */ \
        AVX512DQ_MM512_MOVM_EPI64(d, LANE_K)    /* d   = k as lanes of ~0, 0  */
#define D_TOI(i, a)        AVX512F_MM512_CVTPD_EPI32(i, a)           // i = int32(a), rounded as MXCSR says
#define D_FROMI(d, i)      AVX512F_MM512_CVTEPI32_PD(d, i)           // d = float64(i)
#define D_MASKI(d, i)      AVX512F_MM512_CVTEPI32_EPI64(d, i)        // d = the int32 masks of i, 64 bits each
#define I_GT(d, a, b)      AVX2_MM256_CMPGT_EPI32(d, a, b)           // d = a > b ? ~0 : 0 (int32)
#define D_STORE1(p, a)     SSE2_MM_STORE_SD_VEX(p, a)                // *p = lane 0 of a

// d = the int32 lanes of i (0 or more) as the exponent bits of float64 lanes: i << 52
#define D_EXP52(d, i)                      \
        AVX512F_MM512_CVTEPU32_EPI64(d, i) \
        AVX512F_MM512_SLLI_EPI64(d, d, 52)

// s += the 2 lanes of the X register x in order; x changes (D_SUM)
#define D_SUM2(s, x)                                                                  \
        SSE2_MM_ADD_SD_VEX(s, s, x)             /* s   = s + lane 0                */ \
        SSE2_MM_UNPACKHI_PD_VEX(x, x, x)        /* x   = lane 1                    */ \
        SSE2_MM_ADD_SD_VEX(s, s, x)             /* s   = s + lane 1                */

// s += lane 0 .. 7 of a, in this order (s is an X register; ax is not used)
#define D_SUM(s, a, ax)                                                               \
        AVX512DQ_MM512_EXTRACTF64X2_PD(LANE_TMPX, a, 0) /* t = lanes 0 and 1       */ \
        D_SUM2(s, LANE_TMPX)                                                          \
        AVX512DQ_MM512_EXTRACTF64X2_PD(LANE_TMPX, a, 1) /* t = lanes 2 and 3       */ \
        D_SUM2(s, LANE_TMPX)                                                          \
        AVX512DQ_MM512_EXTRACTF64X2_PD(LANE_TMPX, a, 2) /* t = lanes 4 and 5       */ \
        D_SUM2(s, LANE_TMPX)                                                          \
        AVX512DQ_MM512_EXTRACTF64X2_PD(LANE_TMPX, a, 3) /* t = lanes 6 and 7       */ \
        D_SUM2(s, LANE_TMPX)

// The shuffles of the pack kernels (packcols.h), in each 128-bit part of the registers.
#define F_UNPACKLO(d, a, b) AVX512F_MM512_UNPACKLO_PS(d, a, b)       // d = a0, b0, a1, b1
#define F_UNPACKHI(d, a, b) AVX512F_MM512_UNPACKHI_PS(d, a, b)       // d = a2, b2, a3, b3
#define F_SHUFFLE(d, a, b, imm) AVX512F_MM512_SHUFFLE_PS(d, a, b, imm) // d = 2 lanes of a, 2 of b (imm)

// The float16 macros of the KV cache kernels (half.h). The conversions round to the
// nearest, ties to even, as FloatHalf; the 512-bit VCVTPS2PH writes a register (Y30), then
// a store. No constants. H_STORE and F_HSUM4 use LANE_TMPY and LANE_TMPX. m is a memory
// operand of 32 bytes of halves.
#define LANES_HALF_TABLE
#define LANE_TMPY          Y30
#define H_LOAD(d, m)       AVX512F_MM512_CVTPH_PS(d, m)              // d = the float32 values of the 16 halves at m
#define H_QUIET(d)                                                   // AVX512F sets the quiet bit of a NaN

// d = the float32 values of the 16 bfloat16 values at m (32 bytes): the bits shifted left by 16
#define BF_LOAD(d, m)                      \
        AVX512F_MM512_CVTEPU16_EPI32(d, m) \
        AVX512F_MM512_SLLI_EPI32(d, d, 16)

// m = the 16 halves nearest to v
#define H_STORE(m, v)                             \
        AVX512F_MM512_CVTPS_PH(LANE_TMPY, v, SAE) \
        AVX_MM256_STOREU_PS(m, LANE_TMPY)

// The NaN flag of encodeh (see lanes_avx2_amd64.h): the mask register K2 gets the lanes
// where a value was NaN (a is not used); H_NAN uses LANE_K; m of H_NAN_FLAG is the bool
// result.
#define H_NAN_INIT(a)      KXORW K2, K2, K2                          // K2 = 0

#define H_NAN(a, v)                                                        \
        AVX512F_MM512_CMP_PS_MASK(LANE_K, v, v, 3) /* k = the NaN lanes */ \
        AVX512F_MM512_KOR(K2, K2, LANE_K)          /* K2 = K2 | k       */

#define H_NAN_FLAG(a, m)                           \
        KORTESTW K2, K2     /* ZF = no NaN lane */ \
        SETNE    m

// x = lane k the sum of the lanes of ak, k = 0..3 (x is the low quarter of a0, yk the
// low half of ak; a0..a3 change): the halves of each ak, then the HADD of AVX2
#define F_HSUM4(x, a0, a1, a2, a3, y0, y1, y2, y3)                                    \
        AVX512F_MM512_EXTRACTF64X4_PD(LANE_TMPY, a0, 1) /* t = the high half of a0 */ \
        AVX_MM256_ADD_PS(y0, y0, LANE_TMPY)     /* y0  = a0 by halves              */ \
        AVX512F_MM512_EXTRACTF64X4_PD(LANE_TMPY, a1, 1) /* t = the high half of a1 */ \
        AVX_MM256_ADD_PS(y1, y1, LANE_TMPY)     /* y1  = a1 by halves              */ \
        AVX512F_MM512_EXTRACTF64X4_PD(LANE_TMPY, a2, 1) /* t = the high half of a2 */ \
        AVX_MM256_ADD_PS(y2, y2, LANE_TMPY)     /* y2  = a2 by halves              */ \
        AVX512F_MM512_EXTRACTF64X4_PD(LANE_TMPY, a3, 1) /* t = the high half of a3 */ \
        AVX_MM256_ADD_PS(y3, y3, LANE_TMPY)     /* y3  = a3 by halves              */ \
        AVX_MM256_HADD_PS(y0, y0, y1)           /* y0  = y0, y1 by pairs           */ \
        AVX_MM256_HADD_PS(y2, y2, y3)           /* y2  = y2, y3 by pairs           */ \
        AVX_MM256_HADD_PS(y0, y0, y2)           /* y0  = the 4 sums, 2 halves      */ \
        AVX512F_MM512_EXTRACTF32X4_PS(LANE_TMPX, a0, 1) /* t = lanes 4..7 of y0    */ \
        SSE_MM_ADD_PS_VEX(x, x, LANE_TMPX)      /* x   = the 4 sums                */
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

// The macros of the narrow kernel (narrow.h). I_HOR uses LANE_ITMP and changes y.
// m = the low 16 bits of the int32 lanes of a (32 bytes), mh = those of b (m + 32)
#define U16_STORE2(m, mh, a, b)                                                  \
        AVX512F_MM512_CVTEPI32_EPI16(m, a)      /* m   = the low halves of a  */ \
        AVX512F_MM512_CVTEPI32_EPI16(mh, b)     /* mh  = the low halves of b  */

// x = the OR of the lanes of y in lane 0 of x (x is the low part of y)
#define I_HOR(x, y)                                                                 \
        AVX512F_MM512_SHUFFLE_I64X2(LANE_ITMP, y, y, 0x4e) /* t = halves swapped */ \
        AVX512F_MM512_OR_SI512(y, y, LANE_ITMP) /* y  = OR of the halves      */    \
        AVX512F_MM512_SHUFFLE_I64X2(LANE_ITMP, y, y, 0xb1) /* t = 128s swapped */   \
        AVX512F_MM512_OR_SI512(y, y, LANE_ITMP) /* y  = OR of the quarters    */    \
        AVX512F_MM512_SHUFFLE_EPI32(LANE_ITMP, y, 0x4e) /* t = pairs swapped */     \
        AVX512F_MM512_OR_SI512(y, y, LANE_ITMP) /* y  = OR of the pairs       */    \
        AVX512F_MM512_SHUFFLE_EPI32(LANE_ITMP, y, 0xb1) /* t = lanes swapped */     \
        AVX512F_MM512_OR_SI512(y, y, LANE_ITMP) /* y  = the OR                */
#define I_LANE0(r, x)      SSE2_MM_CVTSI128_SI32_VEX(r, x)           // r = lane 0 of x (32 bits)

// The steps of LANE_BYTES in 128 and 64 bytes: m(0), m(1) ...
#define LANE_STEPS128(m) \
        m(0)             \
        m(1)

#define LANE_STEPS64(m)    m(0)

// The steps of 128 bytes with a register for each step: m(0, Z0), m(1, Z1) ... (the
// values of o in the registers of half.h).
#define LANE_STEPS128R(m) \
        m(0, Z0)          \
        m(1, Z1)

// The steps of 64 bytes with two registers of LANE_STEPS128R for each step: the register
// of step s and of step s + 1 (the two halves of a Q4 block, kvq8.h).
#define LANE_STEPS64RR(m)  m(0, Z0, Z1)

// The end of a kernel: VZEROUPPER after Z registers.
#define LANE_END           VZEROUPPER

#endif
