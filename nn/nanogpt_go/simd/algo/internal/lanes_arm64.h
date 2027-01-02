// Lane macros for the NEON kernels, after the ISPC model: a kernel is written as math on
// varying values (one float32 in each of the 4 lanes of a V register) and uniform values
// (one constant copied to all lanes). The destination is the first argument and the
// operands follow in math order, so F_SUB(d, a, b) is d = a - b.
//
// Each macro is a macro of simd/arch (arch_arm64.h), named after its intrinsic: F_SUB is
// vsubq_f32. Only the loads with a post-increment are Go instructions, since the
// intrinsics have no post-increment, and F_ZERO.
//
// F_ZERO is VMOVI, not EOR d, d, d (veorq_u8): on the Cortex-A78, EOR waits for the old
// value of d, so a zero in a loop waits for the iteration before. VMOVI reads no register
// (BenchmarkDot4Q on the Jetson Orin Nano: Q1_0int -5 %, Q4_0 -7 %).
//
// The arguments are register names (V0..V31) without an arrangement.

#include "arch_arm64.h"

// Moves and loads. MOV of a vector is ORR with the same register twice.
#define F_MOV(d, a)            NEON_VORRQ_U8(d, a, a)       // d = a
#define F_ZERO(d)              VMOVI $0, d.B16              // d = 0
#define F_DUP(d, a, i)         NEON_VDUPQ_LANEQ_F32(d, a, i) // d = lane i of a, in all lanes
#define F_UNIFORM(d, p)        VLD1R.P 4(p), [d.S4]         // d = *p in all lanes; p += 4

// Float arithmetic.
#define F_ADD(d, a, b)         NEON_VADDQ_F32(d, a, b)      // d = a + b
#define F_SUB(d, a, b)         NEON_VSUBQ_F32(d, a, b)      // d = a - b
#define F_MUL(d, a, b)         NEON_VMULQ_F32(d, a, b)      // d = a * b
#define F_DIV(d, a, b)         NEON_VDIVQ_F32(d, a, b)      // d = a / b
#define F_SQRT(d, a)           NEON_VSQRTQ_F32(d, a)        // d = sqrt(a)
#define F_FMA(d, a, b)         NEON_VFMAQ_F32(d, a, b)      // d += a * b
#define F_FMS(d, a, b)         NEON_VFMSQ_F32(d, a, b)      // d -= a * b

// d = a * b + c (d is not a or b)
#define F_MADD(d, a, b, c) \
        F_MOV(d, c)        \
        F_FMA(d, a, b)
#define F_MAX(d, a, b)         NEON_VMAXQ_F32(d, a, b)      // d = max(a, b)
#define F_ABS(d, a)            NEON_VABSQ_F32(d, a)         // d = |a|
#define F_NEG(d, a)            NEON_VNEGQ_F32(d, a)         // d = -a
#define F_FLOOR(d, a)          NEON_VRNDMQ_F32(d, a)        // d = floor(a)
#define F_ROUND(d, a)          NEON_VRNDNQ_F32(d, a)        // d = a rounded to the nearest integer
#define F_TOINT(d, a)          NEON_VCVTQ_S32_F32(d, a)     // d = int32(a), toward zero

// Masks: F_SIGNMASK sets all bits of the lanes where the sign bit of a is set (a < 0 or
// a = -0); F_SELECT takes the bits of a where m is set, else the bits of b.
#define F_SIGNMASK(d, a)       NEON_VSHRQ_N_S32(d, a, 31)   // d = a < 0 ? ~0 : 0
#define F_SELECT(m, a, b)      NEON_VBSLQ_F32(m, a, b)      // m = m ? a : b

// Int32 arithmetic.
#define I_ADD(d, a, b)         NEON_VADDQ_S32(d, a, b)      // d = a + b
#define I_SUB(d, a, b)         NEON_VSUBQ_S32(d, a, b)      // d = a - b
#define I_SHL(d, a, n)         NEON_VSHLQ_N_S32(d, a, n)    // d = a << n
#define I_SAR(d, a, n)         NEON_VSHRQ_N_S32(d, a, n)    // d = a >> n (arithmetic)
#define I_TOF(d, a)            NEON_VCVTQ_F32_S32(d, a)     // d = float32(a)

// Int32 comparisons for the text kernels.
#define I_MIN(d, a, b)         NEON_VMINQ_S32(d, a, b)      // d = min(a, b)
#define I_EQ(d, a, b)          NEON_VCEQQ_S32(d, a, b)      // d = a == b ? ~0 : 0

// The int32 macros of the Q4 encoder (kvq8.h). I_HMAX writes the max of the lanes of y to
// lane 0 of x (x and y the same V register), F_SPREAD copies lane 0 of x to all lanes.
#define I_MAX(d, a, b)         NEON_VMAXQ_S32(d, a, b)      // d = max(a, b)
#define B_ANDNOT(d, a, b)      NEON_VBICQ_U8(d, b, a)       // d = ~a & b
#define I_HMAX(x, y)           NEON_VMAXVQ_S32(x, y)        // lane 0 of x = the max of y
#define F_SPREAD(y, x)         NEON_VDUPQ_LANEQ_S32(y, x, 0) // y = lane 0 of x in all lanes

// Bytes: 16 unsigned values in a register. The bit operations are the same for all lanes.
#define B_AND(d, a, b)         NEON_VANDQ_U8(d, a, b)       // d = a & b
#define B_OR(d, a, b)          NEON_VORRQ_U8(d, a, b)       // d = a | b
#define B_XOR(d, a, b)         NEON_VEORQ_U8(d, a, b)       // d = a ^ b
#define B_SUB(d, a, b)         NEON_VSUBQ_U8(d, a, b)       // d = a - b
#define B_EQ(d, a, b)          NEON_VCEQQ_U8(d, a, b)       // d = a == b ? ~0 : 0
#define B_LE(d, a, b)          NEON_VCLEQ_U8(d, a, b)       // d = a <= b ? ~0 : 0

// The constant tables (gelu.h): one float32 for each constant, copied to the lanes by
// F_UNIFORM. UNIFORM_DATA(t, i, bits) writes constant i of t<>.
#define UNIFORM_BYTES          4
#define UNIFORM_DATA(t, i, bits) DATA t<>+(i)*UNIFORM_BYTES(SB)/4, bits

// The lanes of a step for the shared steps of the amd64 sets (decode.h): a register has
// LANE_BYTES bytes, LANE_STEPS128(m) and LANE_STEPS64(m) are the steps m(0), m(1), ... of
// 128 and 64 bytes of float32 values, and LANE_END ends a kernel (nothing on arm64).
#define LANE_BYTES             16
#define LANE_END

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

// The steps of 128 bytes with a register for each step: m(0, V0), m(1, V1) ... (the
// values of o in kvq_arm64.s), and the steps of 64 bytes with the register of step s and
// of step s + 4 (the two halves of a Q4 block, kvq8.h).
#define LANE_STEPS128R(m) \
        m(0, V0)          \
        m(1, V1)          \
        m(2, V2)          \
        m(3, V3)          \
        m(4, V4)          \
        m(5, V5)          \
        m(6, V6)          \
        m(7, V7)

#define LANE_STEPS64RR(m) \
        m(0, V0, V4)      \
        m(1, V1, V5)      \
        m(2, V2, V6)      \
        m(3, V3, V7)

// The loads and the stores at an offset. The Go assembler takes an offset only with the
// F name of a register (FMOVS 8(R1), F31), so I_LOADB, I_LOADBU and B_ANDM load into
// LANE_TMP (V31, F31), and F_STORE takes the F name vf of v. m and p are memory operands
// such as 8(R1); I_BCAST takes only (R).
#define LANE_TMP               V31
#define LANE_TMPF              F31

// d = int32 lanes of the 4 int8 bytes at p
#define I_LOADB(d, p)              \
        FMOVS   p, LANE_TMPF       \
        NEON_VMOVL_S8(d, LANE_TMP) \
        NEON_VMOVL_S16(d, d)

// d = int32 lanes of the 4 uint8 bytes at p
#define I_LOADBU(d, p)             \
        FMOVS   p, LANE_TMPF       \
        NEON_VMOVL_U8(d, LANE_TMP) \
        NEON_VMOVL_U16(d, d)

// d = a & the 16 bytes at m
#define B_ANDM(d, a, m)               \
        FMOVQ   m, LANE_TMPF          \
        NEON_VANDQ_U8(d, a, LANE_TMP)

#define I_BCAST(d, p)          VLD1R p, [d.S4]              // d = the int32 at p in all lanes
#define F_STORE(m, v, vf)      FMOVQ vf, m                  // m = v

// The 4 x 4 blocks of Transpose (transpose_arm64.s): r0..r3 = the columns of the rows
// r0..r3 (t0..t3 change)
#define F_T4X4(r0, r1, r2, r3, t0, t1, t2, t3)                             \
        NEON_VTRN1Q_F32(t0, r0, r1)        /* t0 = a0 b0 a2 b2          */ \
        NEON_VTRN2Q_F32(t1, r0, r1)        /* t1 = a1 b1 a3 b3          */ \
        NEON_VTRN1Q_F32(t2, r2, r3)        /* t2 = c0 d0 c2 d2          */ \
        NEON_VTRN2Q_F32(t3, r2, r3)        /* t3 = c1 d1 c3 d3          */ \
        NEON_VTRN1Q_F64(r0, t0, t2)        /* r0 = a0 b0 c0 d0          */ \
        NEON_VTRN1Q_F64(r1, t1, t3)        /* r1 = a1 b1 c1 d1          */ \
        NEON_VTRN2Q_F64(r2, t0, t2)        /* r2 = a2 b2 c2 d2          */ \
        NEON_VTRN2Q_F64(r3, t1, t3)        /* r3 = a3 b3 c3 d3          */
