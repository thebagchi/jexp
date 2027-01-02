//go:build arm64 && !purego

// The NEON layernorm kernels of layernorm_arm64.go, 8 floats (two registers) a step. The
// offsets of the fields of NormArgs (layernorm.go) come from go_asm.h.

#include "textflag.h"
#include "go_asm.h"
#include "lanes_arm64.h"

// HSUM(v) adds the 4 lanes of v into lane 0 (F<v>).
#define HSUM(v)                  \
        NEON_VPADDQ_F32(v, v, v) \
        NEON_VPADDQ_F32(v, v, v)

// NormForwardNEONAsm: mean = sum(x)/n; var = sum((x - mean)^2)/n; rstd = 1/sqrt(var +
// eps); out = (x - mean)*rstd*w (+ b). The mean is in V16, rstd in V17.
TEXT ·NormForwardNEONAsm(SB), NOSPLIT, $0-8
        MOVD    a+0(FP), R9
        MOVD    NormArgs_x(R9), R0
        MOVD    NormArgs_x+8(R9), R1
        MOVD    NormArgs_w(R9), R2
        MOVD    NormArgs_b(R9), R3
        MOVD    NormArgs_b+8(R9), R4
        MOVD    NormArgs_out(R9), R5
        LSR     $3, R1, R8
        F_ZERO(V0)
        F_ZERO(V1)
        MOVD    R0, R6
        MOVD    R8, R7

fsum:
        VLD1.P  32(R6), [V2.S4, V3.S4]
        F_ADD(V0, V0, V2)
        F_ADD(V1, V1, V3)
        SUBS    $1, R7, R7
        BNE     fsum

        F_ADD(V0, V0, V1)
        HSUM(V0)
        SCVTFS  R1, F1
        FDIVS   F1, F0, F0
        F_DUP(V16, V0, 0)
        F_ZERO(V4)
        F_ZERO(V5)
        MOVD    R0, R6
        MOVD    R8, R7

fvar:
        VLD1.P  32(R6), [V2.S4, V3.S4]
        F_SUB(V2, V2, V16)
        F_SUB(V3, V3, V16)
        F_FMA(V4, V2, V2)
        F_FMA(V5, V3, V3)
        SUBS    $1, R7, R7
        BNE     fvar

        F_ADD(V4, V4, V5)
        HSUM(V4)
        FDIVS   F1, F4, F4
        FMOVD   NormArgs_eps(R9), F6
        FCVTDS  F6, F6
        FADDS   F6, F4, F4
        FSQRTS  F4, F4
        FMOVS   $1.0, F7
        FDIVS   F4, F7, F7
        FMOVS   F0, NormArgs_mean(R9)
        FMOVS   F7, NormArgs_rstd(R9)
        F_DUP(V17, V7, 0)
        CBZ     R4, fnobias

fbias:
        VLD1.P  32(R0), [V2.S4, V3.S4]
        VLD1.P  32(R2), [V4.S4, V5.S4]
        VLD1.P  32(R3), [V6.S4, V7.S4]
        F_SUB(V2, V2, V16)
        F_SUB(V3, V3, V16)
        F_MUL(V2, V2, V17)
        F_MUL(V3, V3, V17)
        F_FMA(V6, V2, V4)
        F_FMA(V7, V3, V5)
        VST1.P  [V6.S4, V7.S4], 32(R5)
        SUBS    $1, R8, R8
        BNE     fbias
        RET

fnobias:
        VLD1.P  32(R0), [V2.S4, V3.S4]
        VLD1.P  32(R2), [V4.S4, V5.S4]
        F_SUB(V2, V2, V16)
        F_SUB(V3, V3, V16)
        F_MUL(V2, V2, V17)
        F_MUL(V3, V3, V17)
        F_MUL(V2, V2, V4)
        F_MUL(V3, V3, V5)
        VST1.P  [V2.S4, V3.S4], 32(R5)
        SUBS    $1, R8, R8
        BNE     fnobias
        RET

// NormBackwardNEONAsm: dnorm = w*d; dmean = sum(dnorm)/n; dnm = sum(dnorm*(x -
// mean))*rstd/n; norm = (x - mean)*rstd; dinp += (dnorm - dmean - norm*dnm)*rstd;
// dw += d*norm; db += d. The mean is in V16, rstd in V17, dmean in V22, dnm in V23.
TEXT ·NormBackwardNEONAsm(SB), NOSPLIT, $0-8
        MOVD    a+0(FP), R9
        MOVD    NormArgs_x(R9), R0
        MOVD    NormArgs_x+8(R9), R1
        MOVD    NormArgs_w(R9), R2
        MOVD    NormArgs_dout(R9), R3
        MOVD    NormArgs_dinp(R9), R5
        MOVD    NormArgs_dw(R9), R6
        MOVD    NormArgs_db(R9), R7
        LSR     $3, R1, R8
        FMOVS   NormArgs_mean(R9), F16
        F_DUP(V16, V16, 0)
        FMOVS   NormArgs_rstd(R9), F17
        F_DUP(V17, V17, 0)
        F_ZERO(V0)
        F_ZERO(V1)
        F_ZERO(V2)
        F_ZERO(V3)
        MOVD    R0, R10
        MOVD    R2, R11
        MOVD    R3, R12
        MOVD    R8, R13

bsum:
        VLD1.P  32(R10), [V4.S4, V5.S4]
        VLD1.P  32(R12), [V6.S4, V7.S4]
        VLD1.P  32(R11), [V18.S4, V19.S4]
        F_MUL(V20, V18, V6)
        F_MUL(V21, V19, V7)
        F_ADD(V0, V0, V20)
        F_ADD(V1, V1, V21)
        F_SUB(V4, V4, V16)
        F_SUB(V5, V5, V16)
        F_FMA(V2, V20, V4)
        F_FMA(V3, V21, V5)
        SUBS    $1, R13, R13
        BNE     bsum

        F_ADD(V0, V0, V1)
        HSUM(V0)
        F_ADD(V2, V2, V3)
        HSUM(V2)
        SCVTFS  R1, F1
        FDIVS   F1, F0, F0
        FMULS   F17, F2, F2
        FDIVS   F1, F2, F2
        F_DUP(V22, V0, 0)
        F_DUP(V23, V2, 0)

bgrad:
        VLD1.P  32(R0), [V4.S4, V5.S4]
        VLD1.P  32(R3), [V6.S4, V7.S4]
        VLD1.P  32(R2), [V18.S4, V19.S4]
        VLD1    (R5), [V24.S4, V25.S4]
        VLD1    (R6), [V26.S4, V27.S4]
        VLD1    (R7), [V28.S4, V29.S4]
        F_SUB(V4, V4, V16)
        F_SUB(V5, V5, V16)
        F_MUL(V4, V4, V17)
        F_MUL(V5, V5, V17)
        F_MUL(V20, V18, V6)
        F_MUL(V21, V19, V7)
        F_SUB(V20, V20, V22)
        F_SUB(V21, V21, V22)
        F_FMS(V20, V4, V23)
        F_FMS(V21, V5, V23)
        F_FMA(V24, V20, V17)
        F_FMA(V25, V21, V17)
        F_FMA(V26, V6, V4)
        F_FMA(V27, V7, V5)
        F_ADD(V28, V28, V6)
        F_ADD(V29, V29, V7)
        VST1.P  [V24.S4, V25.S4], 32(R5)
        VST1.P  [V26.S4, V27.S4], 32(R6)
        VST1.P  [V28.S4, V29.S4], 32(R7)
        SUBS    $1, R8, R8
        BNE     bgrad
        RET
