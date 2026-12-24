//go:build arm64 && !purego

// The NEON kernel of expscores_arm64.go: p = e^(l/temp - top) for 2 float64 lanes a step,
// with the operations of math.Exp of Go on arm64 (math/exp_arm64.s, archExp) in the same
// order and with the same fused operations, thus the same bits. The argument x = l/temp -
// top is at most 0, so k is always Log2e*x - 0.5 (x = 0 is near zero, where the result is
// 1 + x). The near-zero values, the underflow, NaN and l = -Inf are lane selects in place of
// the branches of archExp. The sum adds lane 0, then lane 1, as a loop in Go.

#include "textflag.h"
#include "lanes_arm64.h"

// The bits of the constants: V16..V27 at the start, the others in the loop (R11..R15).
DATA expd<>+0(SB)/8, $0x3ff71547652b82fe   // LOG2E 1.44269504088896338700
DATA expd<>+8(SB)/8, $0xbfe0000000000000   // -0.5
DATA expd<>+16(SB)/8, $0x3fe62e42fee00000  // LN2HI 6.93147180369123816490e-01
DATA expd<>+24(SB)/8, $0x3dea39ef35793c76  // LN2LO 1.90821492927058770002e-10
DATA expd<>+32(SB)/8, $0x3e66376972bea4d0  // P5
DATA expd<>+40(SB)/8, $0xbebbbd41c5d26bf1  // P4
DATA expd<>+48(SB)/8, $0x3f11566aaf25de2c  // P3
DATA expd<>+56(SB)/8, $0xbf66c16c16bebd93  // P2
DATA expd<>+64(SB)/8, $0x3fc5555555555555  // P1
DATA expd<>+72(SB)/8, $0x4000000000000000  // 2.0
DATA expd<>+80(SB)/8, $0x3ff0000000000000  // 1.0
DATA expd<>+88(SB)/8, $0x000fffffffffffff  // FRACMASK
DATA expd<>+96(SB)/8, $0xfff0000000000000  // -Inf
DATA expd<>+104(SB)/8, $0x0000000000000034 // 52 (int64)
DATA expd<>+112(SB)/8, $0x3cb0000000000000 // C1 2^-52
DATA expd<>+120(SB)/8, $0x3e30000000000000 // NEARZERO 2^-28
DATA expd<>+128(SB)/8, $0xc0874910d52d3051 // UNDERFLOW -7.45133219101941108420e+02
GLOBL expd<>(SB), RODATA|NOPTR, $136

#define LOG2E V16
#define MHALF V17
#define LN2HI V18
#define LN2LO V19
#define P5 V20
#define P4 V21
#define P3 V22
#define P2 V23
#define P1 V24
#define TWO V25
#define ONE V26
#define FRAC V27
#define SUM V28
#define TEMP V30
#define TOP V31

// func ExpScoresNEONAsm(p []float64, l []float32, temp, top float64) float64
TEXT ·ExpScoresNEONAsm(SB), NOSPLIT, $0-72
        MOVD    p_base+0(FP), R0
        MOVD    p_len+8(FP), R2
        MOVD    l_base+24(FP), R1
        FMOVD   temp+48(FP), F30
        NEON_VDUPQ_LANEQ_F64(TEMP, TEMP, 0)
        FMOVD   top+56(FP), F31
        NEON_VDUPQ_LANEQ_F64(TOP, TOP, 0)
        MOVD    $expd<>(SB), R9
        VLD1R.P 8(R9), [LOG2E.D2]
        VLD1R.P 8(R9), [MHALF.D2]
        VLD1R.P 8(R9), [LN2HI.D2]
        VLD1R.P 8(R9), [LN2LO.D2]
        VLD1R.P 8(R9), [P5.D2]
        VLD1R.P 8(R9), [P4.D2]
        VLD1R.P 8(R9), [P3.D2]
        VLD1R.P 8(R9), [P2.D2]
        VLD1R.P 8(R9), [P1.D2]
        VLD1R.P 8(R9), [TWO.D2]
        VLD1R.P 8(R9), [ONE.D2]
        VLD1R.P 8(R9), [FRAC.D2]
        MOVD    R9, R11            // -Inf
        ADD     $8, R9, R12        // 52
        ADD     $16, R9, R13       // C1
        ADD     $24, R9, R14       // NEARZERO
        ADD     $32, R9, R15       // UNDERFLOW
        F_ZERO(SUM)

loop:
        // x = l/temp - top
        VLD1.P  8(R1), [V0.S2]
        NEON_VCVT_F64_F32(V0, V0)
        NEON_VDIVQ_F64(V0, V0, TEMP)
        NEON_VSUBQ_F64(V1, V0, TOP)

        // k = int(Log2e*x - 0.5); hi = x - k*Ln2Hi, lo = k*Ln2Lo, r = hi - lo, t = r*r
        F_MOV(V2, MHALF)
        NEON_VFMAQ_F64(V2, LOG2E, V1)
        NEON_VCVTQ_S64_F64(V3, V2)
        NEON_VCVTQ_F64_S64(V2, V3)
        F_MOV(V4, V1)
        NEON_VFMSQ_F64(V4, V2, LN2HI)
        NEON_VMULQ_F64(V5, V2, LN2LO)
        NEON_VSUBQ_F64(V6, V4, V5)
        NEON_VMULQ_F64(V7, V6, V6)

        // c = r - t*(P1+t*(P2+t*(P3+t*(P4+t*P5))))
        F_MOV(V8, P4)
        NEON_VFMAQ_F64(V8, P5, V7)
        F_MOV(V9, P3)
        NEON_VFMAQ_F64(V9, V8, V7)
        F_MOV(V8, P2)
        NEON_VFMAQ_F64(V8, V9, V7)
        F_MOV(V9, P1)
        NEON_VFMAQ_F64(V9, V8, V7)
        F_MOV(V8, V6)
        NEON_VFMSQ_F64(V8, V9, V7)

        // y = 1 - ((lo - (r*c)/(2-c)) - hi)
        NEON_VSUBQ_F64(V9, TWO, V8)
        NEON_VMULQ_F64(V10, V6, V8)
        NEON_VDIVQ_F64(V10, V10, V9)
        NEON_VSUBQ_F64(V10, V5, V10)
        NEON_VSUBQ_F64(V10, V10, V4)
        NEON_VSUBQ_F64(V10, ONE, V10)

        // Ldexp(y, k): the exponent e of y plus k; for e <= 0, e + 52 and a factor 2^-52
        NEON_VANDQ_U64(V11, V10, FRAC)
        NEON_VSHRQ_N_U64(V12, V10, 52)
        NEON_VADDQ_S64(V12, V12, V3)
        NEON_VCLEZQ_S64(V13, V12)
        F_MOV(V15, V13)
        VLD1R   (R12), [V14.D2]
        NEON_VADDQ_S64(V14, V12, V14)
        NEON_VBSLQ_F64(V13, V14, V12)
        VLD1R   (R13), [V14.D2]
        NEON_VBSLQ_F64(V15, V14, ONE)
        NEON_VSHLQ_N_U64(V13, V13, 52)
        NEON_VORRQ_U64(V13, V13, V11)
        NEON_VMULQ_F64(V13, V13, V15)

        // |x| < 2^-28 gives 1 + x, x < Underflow gives 0, NaN gives x, l = -Inf gives 0
        NEON_VABSQ_F64(V11, V1)
        VLD1R   (R14), [V14.D2]
        NEON_VCLTQ_F64(V12, V11, V14)
        NEON_VADDQ_F64(V11, V1, ONE)
        NEON_VBSLQ_F64(V12, V11, V13)
        VLD1R   (R15), [V14.D2]
        NEON_VCLTQ_F64(V11, V1, V14)
        NEON_VBICQ_U64(V12, V12, V11)
        NEON_VCEQQ_F64(V11, V1, V1)
        NEON_VBSLQ_F64(V11, V12, V1)
        VLD1R   (R11), [V14.D2]
        NEON_VCEQQ_F64(V14, V0, V14)
        NEON_VBICQ_U64(V11, V11, V14)
        VST1.P  [V11.D2], 16(R0)

        // the sum in the order of the values
        FADDD   F11, F28, F28
        NEON_VDUPQ_LANEQ_F64(V14, V11, 1)
        FADDD   F14, F28, F28
        SUBS    $2, R2, R2
        BNE     loop

        FMOVD   F28, ret+64(FP)
        RET
