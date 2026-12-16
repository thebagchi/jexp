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
#define F_ZERO(d)          AVX_MM256_SETZERO_PS(d)                   // d = 0
#define F_UNIFORM(d, p)    AVX_MM256_BROADCAST_SS(d, (p)); ADDQ $4, p // d = *p in all lanes; p += 4

// Float arithmetic.
#define F_ADD(d, a, b)     AVX_MM256_ADD_PS(d, a, b)                 // d = a + b
#define F_SUB(d, a, b)     AVX_MM256_SUB_PS(d, a, b)                 // d = a - b
#define F_MUL(d, a, b)     AVX_MM256_MUL_PS(d, a, b)                 // d = a * b
#define F_DIV(d, a, b)     AVX_MM256_DIV_PS(d, a, b)                 // d = a / b
#define F_SQRT(d, a)       AVX_MM256_SQRT_PS(d, a)                   // d = sqrt(a)
#define F_FMA(d, a, b)     FMA_MM256_FMADD_PS(a, b, d)               // d += a * b
#define F_FMS(d, a, b)     FMA_MM256_FNMADD_PS(a, b, d)              // d -= a * b
#define F_MADD(d, a, b, c) F_MOV(d, c); F_FMA(d, a, b)               // d = a * b + c (d is not a or b)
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
#define B_LE(d, a, b)                                                                 \
	AVX2_MM256_MIN_EPU8(LANE_TMP, a, b)     /* tmp = min(a, b)            */         \
	AVX2_MM256_CMPEQ_EPI8(d, a, LANE_TMP)   /* d   = a == tmp             */

// The constant tables (gelu.h): 8 copies of each float32, so that a constant is a memory
// operand of all lanes. UNIFORM_DATA(i, bits) writes constant i of geluc<>.
#define UNIFORM_BYTES      32
#define UNIFORM_DATA(i, bits)                                                         \
	DATA geluc<>+(i)*UNIFORM_BYTES+0(SB)/4,  bits                                    \
	DATA geluc<>+(i)*UNIFORM_BYTES+4(SB)/4,  bits                                    \
	DATA geluc<>+(i)*UNIFORM_BYTES+8(SB)/4,  bits                                    \
	DATA geluc<>+(i)*UNIFORM_BYTES+12(SB)/4, bits                                    \
	DATA geluc<>+(i)*UNIFORM_BYTES+16(SB)/4, bits                                    \
	DATA geluc<>+(i)*UNIFORM_BYTES+20(SB)/4, bits                                    \
	DATA geluc<>+(i)*UNIFORM_BYTES+24(SB)/4, bits                                    \
	DATA geluc<>+(i)*UNIFORM_BYTES+28(SB)/4, bits
