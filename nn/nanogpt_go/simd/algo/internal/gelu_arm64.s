//go:build arm64 && !purego

// The NEON GELU kernels of gelu_arm64.go, 4 lanes a step; the GELU itself is in gelu.h.
// The Go wrappers give n as a multiple of 4 and do the tail in Go.

#include "textflag.h"
#include "lanes_arm64.h"

// The uniform constants of gelu.h: registers V13..V31, in the order of geluc<>.
#define ONE V13
#define ERFP V14
#define A1 V15
#define A2 V16
#define A3 V17
#define A4 V18
#define A5 V19
#define EXPMIN V20
#define LOG2E V21
#define LN2 V22
#define P0 V23
#define P1 V24
#define P2 V25
#define P3 V26
#define P4 V27
#define P5 V28
#define BIAS V29
#define INVSQRT2PI V30
#define MHALF V31

// The varying values of gelu.h (V0..V12).
#define X V0
#define Z V1
#define TN V1
#define CDF V1
#define DEN V2
#define P23 V2
#define PDF V2
#define OUT V2
#define T V3
#define H V3
#define T2 V4
#define G V4
#define POLY V5
#define W V6
#define N V7
#define RR V8
#define DOUT V8
#define EA V9
#define DINP V9
#define EB V10
#define EC V11
#define E V12

#include "gelu.h"

GELU_TABLE

// LOAD_UNIFORMS loads the geluc table into ONE..MHALF. It changes R9.
#define LOAD_UNIFORMS             \
        MOVD $geluc<>(SB), R9     \
        F_UNIFORM(ONE, R9)        \
        F_UNIFORM(ERFP, R9)       \
        F_UNIFORM(A1, R9)         \
        F_UNIFORM(A2, R9)         \
        F_UNIFORM(A3, R9)         \
        F_UNIFORM(A4, R9)         \
        F_UNIFORM(A5, R9)         \
        F_UNIFORM(EXPMIN, R9)     \
        F_UNIFORM(LOG2E, R9)      \
        F_UNIFORM(LN2, R9)        \
        F_UNIFORM(P0, R9)         \
        F_UNIFORM(P1, R9)         \
        F_UNIFORM(P2, R9)         \
        F_UNIFORM(P3, R9)         \
        F_UNIFORM(P4, R9)         \
        F_UNIFORM(P5, R9)         \
        F_UNIFORM(BIAS, R9)       \
        F_UNIFORM(INVSQRT2PI, R9) \
        F_UNIFORM(MHALF, R9)

// GeluForwardNEONAsm: out = x * Phi(x) for len(inp) floats, a multiple of 4.
TEXT ·GeluForwardNEONAsm(SB), NOSPLIT, $0-48
        MOVD    out_base+0(FP), R0
        MOVD    inp_base+24(FP), R1
        MOVD    inp_len+32(FP), R2
        LSR     $2, R2, R2
        CBZ     R2, fdone
        LOAD_UNIFORMS

floop:
        VLD1.P  16(R1), [X.S4]
        GELU_CDF
        F_MUL(OUT, X, CDF)
        VST1.P  [OUT.S4], 16(R0)
        SUBS    $1, R2, R2
        BNE     floop

fdone:
        RET

// GeluBackwardNEONAsm: dinp = (Phi(x) + x * phi(x)) * dout for len(inp) floats, a
// multiple of 4. phi(x) = E * N / sqrt(2*pi).
TEXT ·GeluBackwardNEONAsm(SB), NOSPLIT, $0-72
        MOVD    dinp_base+0(FP), R0
        MOVD    inp_base+24(FP), R1
        MOVD    inp_len+32(FP), R3
        MOVD    dout_base+48(FP), R2
        LSR     $2, R3, R3
        CBZ     R3, bdone
        LOAD_UNIFORMS

bloop:
        VLD1.P  16(R1), [X.S4]
        GELU_CDF
        F_MUL(PDF, E, N)
        F_MUL(PDF, PDF, INVSQRT2PI)
        F_FMA(CDF, X, PDF)
        VLD1.P  16(R2), [DOUT.S4]
        F_MUL(DINP, CDF, DOUT)
        VST1.P  [DINP.S4], 16(R0)
        SUBS    $1, R3, R3
        BNE     bloop

bdone:
        RET
