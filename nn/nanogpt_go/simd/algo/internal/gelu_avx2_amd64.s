//go:build amd64 && !purego

// The AVX2 GELU kernels of gelu_amd64.go, 8 lanes a step; the GELU itself is in gelu.h.
// The Go wrappers give n as a multiple of 8 and do the rest with SSE and Go.

#include "textflag.h"
#include "lanes_avx2_amd64.h"

// The uniform constants of gelu.h: ONE in Y13, the others are memory operands of
// geluc<>.
#define ONE Y13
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

// The varying values of gelu.h (Y0..Y12).
#define X Y0
#define Z Y1
#define TN Y1
#define CDF Y1
#define DEN Y2
#define P23 Y2
#define PDF Y2
#define OUT Y2
#define T Y3
#define H Y3
#define T2 Y4
#define G Y4
#define POLY Y5
#define W Y6
#define N Y7
#define RR Y8
#define DOUT Y8
#define EA Y9
#define DINP Y9
#define EB Y10
#define EC Y11
#define E Y12

#include "gelu.h"

GELU_TABLE

// LOAD_UNIFORMS loads the uniform constants that are in registers.
#define LOAD_UNIFORMS VMOVUPS UNIFORM(U_ONE), ONE

// GeluForwardAVX2Asm: out = x * Phi(x) for len(inp) floats, a multiple of 8.
TEXT ·GeluForwardAVX2Asm(SB), NOSPLIT, $0-48
        MOVQ    out_base+0(FP), DI
        MOVQ    inp_base+24(FP), SI
        MOVQ    inp_len+32(FP), CX
        SHRQ    $3, CX
        JZ      fdone
        LOAD_UNIFORMS

floop:
        VMOVUPS (SI), X
        GELU_CDF
        F_MUL(OUT, X, CDF)
        VMOVUPS OUT, (DI)
        ADDQ    $32, SI
        ADDQ    $32, DI
        DECQ    CX
        JNZ     floop

fdone:
        VZEROUPPER
        RET

// GeluBackwardAVX2Asm: dinp = (Phi(x) + x * phi(x)) * dout for len(inp) floats, a
// multiple of 8. phi(x) = E * N / sqrt(2*pi).
TEXT ·GeluBackwardAVX2Asm(SB), NOSPLIT, $0-72
        MOVQ    dinp_base+0(FP), DI
        MOVQ    inp_base+24(FP), SI
        MOVQ    inp_len+32(FP), CX
        MOVQ    dout_base+48(FP), DX
        SHRQ    $3, CX
        JZ      bdone
        LOAD_UNIFORMS

bloop:
        VMOVUPS (SI), X
        GELU_CDF
        F_MUL(PDF, E, N)
        F_MUL(PDF, PDF, INVSQRT2PI)
        F_FMA(CDF, X, PDF)
        VMOVUPS (DX), DOUT
        F_MUL(DINP, CDF, DOUT)
        VMOVUPS DINP, (DI)
        ADDQ    $32, SI
        ADDQ    $32, DX
        ADDQ    $32, DI
        DECQ    CX
        JNZ     bloop

bdone:
        VZEROUPPER
        RET
