//go:build amd64 && !purego

// The AVX2 kernel of softmax_amd64.go: x = e^(scale*(x - m)) for x <= m, and the sum, 8
// lanes a step; the exp itself (EXPSUM_STEP) is in expsum.h, as for NEON.

#include "textflag.h"
#include "lanes_avx2_amd64.h"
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

// The factors and the varying values (Y0..Y9).
#define M Y8
#define SCALE Y9
#define W Y0
#define N Y1
#define PA Y2
#define PB Y3
#define RR Y4
#define E Y5
#define SUM Y6

// func ExpSumAVX2Asm(x []float32, m, scale float32) float32
TEXT ·ExpSumAVX2Asm(SB), NOSPLIT, $0-36
        MOVQ    x_base+0(FP), DI
        MOVQ    x_len+8(FP), CX
        VBROADCASTSS m+24(FP), M
        VBROADCASTSS scale+28(FP), SCALE
        F_ZERO(SUM)
        SHRQ    $3, CX
        JZ      expdone

exploop:
        VMOVUPS (DI), W
        EXPSUM_STEP
        VMOVUPS E, (DI)
        F_ADD(SUM, SUM, E)
        ADDQ    $32, DI
        DECQ    CX
        JNZ     exploop

expdone:
        // the 8 lanes of SUM: the high half onto the low half, then 2 pairwise sums
        VEXTRACTF128 $1, SUM, X7
        VADDPS  X7, X6, X6
        VHADDPS X6, X6, X6
        VHADDPS X6, X6, X6
        VMOVSS  X6, ret+32(FP)
        VZEROUPPER
        RET
