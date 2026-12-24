//go:build arm64 && !purego

// The NEON kernel of softmax_arm64.go: x = e^(scale*(x - m)) for x <= m, and the sum, 4
// lanes a step; the exp itself (EXPSUM_STEP, the method of Expf) is in expsum.h.

#include "textflag.h"
#include "lanes_arm64.h"
#include "expsum.h"

// The constants of expsum.h, loaded in the order of the registers V21..V31 and V19
// (BIAS).
EXPSUM_TABLE

#define M V20
#define EXPMIN V21
#define LOG2E V22
#define LN2HI V23
#define LN2LO V24
#define P0 V25
#define P1 V26
#define P2 V27
#define P3 V28
#define P4 V29
#define P5 V30
#define ONE V31
#define BIAS V19
#define SCALE V18
#define W V0
#define N V1
#define PA V2
#define PB V3
#define RR V4
#define E V5
#define SUM V6

// func ExpSumNEONAsm(x []float32, m, scale float32) float32
TEXT ·ExpSumNEONAsm(SB), NOSPLIT, $0-36
        MOVD    x_base+0(FP), R0
        MOVD    x_len+8(FP), R2
        FMOVS   m+24(FP), F20
        F_DUP(M, M, 0)
        FMOVS   scale+28(FP), F18
        F_DUP(SCALE, SCALE, 0)
        MOVD    $expc<>(SB), R9
        F_UNIFORM(EXPMIN, R9)
        F_UNIFORM(LOG2E, R9)
        F_UNIFORM(LN2HI, R9)
        F_UNIFORM(LN2LO, R9)
        F_UNIFORM(P0, R9)
        F_UNIFORM(P1, R9)
        F_UNIFORM(P2, R9)
        F_UNIFORM(P3, R9)
        F_UNIFORM(P4, R9)
        F_UNIFORM(P5, R9)
        F_UNIFORM(ONE, R9)
        F_UNIFORM(BIAS, R9)
        F_ZERO(SUM)
        LSR     $2, R2, R2
        CBZ     R2, expdone

exploop:
        VLD1    (R0), [W.S4]
        EXPSUM_STEP
        VST1.P  [E.S4], 16(R0)
        F_ADD(SUM, SUM, E)
        SUBS    $1, R2, R2
        BNE     exploop

expdone:
        NEON_VPADDQ_F32(SUM, SUM, SUM)
        NEON_VPADDQ_F32(SUM, SUM, SUM)
        FMOVS   F6, ret+32(FP)
        RET

// The NEON kernel SoftmaxGradNEONAsm: the dot of p and dp in 4 accumulators (V0..V3, 16
// floats a step, then 4 a step into V0), plus the dot of the tail (F16), then dp = p *
// (dp - dot) * scale, 4 floats a step.
//
// func SoftmaxGradNEONAsm(dp, p []float32, dot, scale float32) float32
TEXT ·SoftmaxGradNEONAsm(SB), NOSPLIT, $0-60
        MOVD    dp_base+0(FP), R0
        MOVD    dp_len+8(FP), R2
        MOVD    p_base+24(FP), R1
        MOVD    R0, R4
        MOVD    R1, R5
        LSR     $2, R2, R2
        MOVD    R2, R6
        F_ZERO(V0)
        F_ZERO(V1)
        F_ZERO(V2)
        F_ZERO(V3)

gdot16:
        CMP     $4, R2
        BLT     gdot4
        VLD1.P  64(R0), [V4.S4, V5.S4, V6.S4, V7.S4]
        VLD1.P  64(R1), [V8.S4, V9.S4, V10.S4, V11.S4]
        F_FMA(V0, V4, V8)
        F_FMA(V1, V5, V9)
        F_FMA(V2, V6, V10)
        F_FMA(V3, V7, V11)
        SUB     $4, R2, R2
        B       gdot16

gdot4:
        CBZ     R2, gsum
        VLD1.P  16(R0), [V4.S4]
        VLD1.P  16(R1), [V8.S4]
        F_FMA(V0, V4, V8)
        SUB     $1, R2, R2
        B       gdot4

gsum:
        F_ADD(V0, V0, V1)
        F_ADD(V2, V2, V3)
        F_ADD(V0, V0, V2)
        NEON_VPADDQ_F32(V0, V0, V0)
        NEON_VPADDQ_F32(V0, V0, V0)
        FMOVS   dot+48(FP), F16
        FADDS   F16, F0, F0
        FMOVS   F0, ret+56(FP)
        F_DUP(V16, V0, 0)
        FMOVS   scale+52(FP), F17
        F_DUP(V17, V17, 0)

gupdate:
        VLD1    (R4), [V4.S4]
        VLD1.P  16(R5), [V8.S4]
        F_SUB(V4, V4, V16)
        F_MUL(V4, V4, V8)
        F_MUL(V4, V4, V17)
        VST1.P  [V4.S4], 16(R4)
        SUBS    $1, R6, R6
        BNE     gupdate

        RET
