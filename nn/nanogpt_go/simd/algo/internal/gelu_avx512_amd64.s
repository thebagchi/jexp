//go:build amd64 && !purego

// The AVX-512 GELU kernels of gelu_amd64.go, 16 lanes a step; the GELU itself is in
// gelu.h. The Go wrappers give n as a multiple of 16 and do the rest with AVX2, SSE and
// Go.

#include "textflag.h"
#include "lanes_avx512_amd64.h"

// The uniform constants of gelu.h: ONE in Z13, the others are memory operands of
// geluc<>.
#define ONE Z13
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

// The varying values of gelu.h (Z0..Z12).
#define X Z0
#define Z Z1
#define TN Z1
#define CDF Z1
#define DEN Z2
#define P23 Z2
#define PDF Z2
#define OUT Z2
#define T Z3
#define H Z3
#define T2 Z4
#define G Z4
#define POLY Z5
#define W Z6
#define N Z7
#define RR Z8
#define DOUT Z8
#define EA Z9
#define DINP Z9
#define EB Z10
#define EC Z11
#define E Z12

#include "gelu.h"

GELU_TABLE

// LOAD_UNIFORMS loads the uniform constants that are in registers.
#define LOAD_UNIFORMS VMOVUPS UNIFORM(U_ONE), ONE

// GeluForwardAVX512Asm: out = x * Phi(x) for len(inp) floats, a multiple of 16.
TEXT ·GeluForwardAVX512Asm(SB), NOSPLIT, $0-48
        MOVQ    out_base+0(FP), DI
        MOVQ    inp_base+24(FP), SI
        MOVQ    inp_len+32(FP), CX
        SHRQ    $4, CX
        JZ      fdone
        LOAD_UNIFORMS

floop:
        VMOVUPS (SI), X
        GELU_CDF
        F_MUL(OUT, X, CDF)
        VMOVUPS OUT, (DI)
        ADDQ    $64, SI
        ADDQ    $64, DI
        DECQ    CX
        JNZ     floop

fdone:
        VZEROUPPER
        RET

// GeluBackwardAVX512Asm: dinp = (Phi(x) + x * phi(x)) * dout for len(inp) floats, a
// multiple of 16. phi(x) = E * N / sqrt(2*pi).
TEXT ·GeluBackwardAVX512Asm(SB), NOSPLIT, $0-72
        MOVQ    dinp_base+0(FP), DI
        MOVQ    inp_base+24(FP), SI
        MOVQ    inp_len+32(FP), CX
        MOVQ    dout_base+48(FP), DX
        SHRQ    $4, CX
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
        ADDQ    $64, SI
        ADDQ    $64, DX
        ADDQ    $64, DI
        DECQ    CX
        JNZ     bloop

bdone:
        VZEROUPPER
        RET
