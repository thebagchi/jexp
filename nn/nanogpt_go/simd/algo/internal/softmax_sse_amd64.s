//go:build amd64 && !purego

// The SSE kernel of softmax_amd64.go: x = e^(scale*(x - m)) for x <= m, and the sum, 4
// lanes a step; the exp itself (EXPSUM_STEP) is in expsum.h, as for NEON.

#include "textflag.h"
#include "lanes_sse_amd64.h"
#include "expsum.h"

// The memory operand of constant i of expc<>.
#define EXPU(i) expc<>+(i)*UNIFORM_BYTES(SB)

EXPSUM_TABLE

#define EXPMIN EXPU(U_EXPMIN)
#define LOG2E EXPU(U_LOG2E)
#define LN2HI EXPU(U_LN2HI)
#define LN2LO EXPU(U_LN2LO)
#define P0 EXPU(U_P0)
#define P1 EXPU(U_P1)
#define P2 EXPU(U_P2)
#define P3 EXPU(U_P3)
#define P4 EXPU(U_P4)
#define P5 EXPU(U_P5)
#define ONE EXPU(U_ONE)
#define BIAS EXPU(U_BIAS)

// The factors and the varying values (X0..X9).
#define M X8
#define SCALE X9
#define W X0
#define N X1
#define PA X2
#define PB X3
#define RR X4
#define E X5
#define SUM X6

// func ExpSumSSEAsm(x []float32, m, scale float32) float32
TEXT ·ExpSumSSEAsm(SB), NOSPLIT, $0-36
        MOVQ    x_base+0(FP), DI
        MOVQ    x_len+8(FP), CX
        MOVSS   m+24(FP), M
        SHUFPS  $0, M, M
        MOVSS   scale+28(FP), SCALE
        SHUFPS  $0, SCALE, SCALE
        F_ZERO(SUM)
        SHRQ    $2, CX
        JZ      expdone

exploop:
        MOVUPS  (DI), W
        EXPSUM_STEP
        MOVUPS  E, (DI)
        F_ADD(SUM, SUM, E)
        ADDQ    $16, DI
        DECQ    CX
        JNZ     exploop

expdone:
        // the 4 lanes of SUM: lanes 2, 3 onto 0, 1, then lane 1 onto lane 0
        MOVAPS  SUM, X7
        SHUFPS  $0x4e, X7, X7
        ADDPS   X7, SUM
        MOVAPS  SUM, X7
        SHUFPS  $0xb1, X7, X7
        ADDPS   X7, SUM
        MOVSS   SUM, ret+32(FP)
        RET
