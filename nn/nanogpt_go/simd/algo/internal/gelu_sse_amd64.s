//go:build amd64 && !purego

// The SSE2 GELU kernels of gelu_amd64.go, 4 lanes a step; the GELU itself is in gelu.h.
// The Go wrappers give n as a multiple of 4 and do the rest in Go.

#include "textflag.h"
#include "lanes_sse_amd64.h"

// The uniform constants of gelu.h: ONE in X13, the others are memory operands of
// geluc<>. LANE_TMP is X14.
#define ONE X13
#define ERFP UNIFORM(U_ERFP)
#define A1 UNIFORM(U_A1)
#define A2 UNIFORM(U_A2)
#define A3 UNIFORM(U_A3)
#define A4 UNIFORM(U_A4)
#define A5 UNIFORM(U_A5)
#define EXPMIN UNIFORM(U_EXPMIN)
#define LOG2E UNIFORM(U_LOG2E)
#define LN2 UNIFORM(U_LN2)
#define P0 UNIFORM(U_P0)
#define P1 UNIFORM(U_P1)
#define P2 UNIFORM(U_P2)
#define P3 UNIFORM(U_P3)
#define P4 UNIFORM(U_P4)
#define P5 UNIFORM(U_P5)
#define BIAS UNIFORM(U_BIAS)
#define INVSQRT2PI UNIFORM(U_INVSQRT2PI)
#define MHALF UNIFORM(U_MHALF)

// The varying values of gelu.h (X0..X12).
#define X X0
#define Z X1
#define TN X1
#define CDF X1
#define DEN X2
#define P23 X2
#define PDF X2
#define OUT X2
#define T X3
#define H X3
#define T2 X4
#define G X4
#define POLY X5
#define W X6
#define N X7
#define RR X8
#define DOUT X8
#define EA X9
#define DINP X9
#define EB X10
#define EC X11
#define E X12

#include "gelu.h"

GELU_TABLE

// LOAD_UNIFORMS loads the uniform constants that are in registers.
#define LOAD_UNIFORMS MOVUPS UNIFORM(U_ONE), ONE

// GeluForwardSSEAsm: out = x * Phi(x) for len(inp) floats, a multiple of 4.
TEXT ·GeluForwardSSEAsm(SB), NOSPLIT, $0-48
        MOVQ    out_base+0(FP), DI
        MOVQ    inp_base+24(FP), SI
        MOVQ    inp_len+32(FP), CX
        SHRQ    $2, CX
        JZ      fdone
        LOAD_UNIFORMS

floop:
        MOVUPS  (SI), X
        GELU_CDF
        F_MUL(OUT, X, CDF)
        MOVUPS  OUT, (DI)
        ADDQ    $16, SI
        ADDQ    $16, DI
        DECQ    CX
        JNZ     floop

fdone:
        RET

// GeluBackwardSSEAsm: dinp = (Phi(x) + x * phi(x)) * dout for len(inp) floats, a
// multiple of 4. phi(x) = E * N / sqrt(2*pi).
TEXT ·GeluBackwardSSEAsm(SB), NOSPLIT, $0-72
        MOVQ    dinp_base+0(FP), DI
        MOVQ    inp_base+24(FP), SI
        MOVQ    inp_len+32(FP), CX
        MOVQ    dout_base+48(FP), DX
        SHRQ    $2, CX
        JZ      bdone
        LOAD_UNIFORMS

bloop:
        MOVUPS  (SI), X
        GELU_CDF
        F_MUL(PDF, E, N)
        F_MUL(PDF, PDF, INVSQRT2PI)
        F_FMA(CDF, X, PDF)
        MOVUPS  (DX), DOUT
        F_MUL(DINP, CDF, DOUT)
        MOVUPS  DINP, (DI)
        ADDQ    $16, SI
        ADDQ    $16, DX
        ADDQ    $16, DI
        DECQ    CX
        JNZ     bloop

bdone:
        RET
