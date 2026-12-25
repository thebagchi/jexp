//go:build amd64 && !purego

// The AVX-512 kernel of softmax_amd64.go: x = e^(scale*(x - m)) for x <= m, and the sum,
// 16 lanes a step; the exp itself (EXPSUM_STEP) is in expsum.h, as for AVX2.

#include "textflag.h"
#include "lanes_avx512_amd64.h"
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

// The factors and the varying values (Z0..Z9).
#define M Z8
#define SCALE Z9
#define W Z0
#define N Z1
#define PA Z2
#define PB Z3
#define RR Z4
#define E Z5
#define SUM Z6

// func ExpSumAVX512Asm(x []float32, m, scale float32) float32
TEXT ·ExpSumAVX512Asm(SB), NOSPLIT, $0-36
        MOVQ    x_base+0(FP), DI
        MOVQ    x_len+8(FP), CX
        VBROADCASTSS m+24(FP), M
        VBROADCASTSS scale+28(FP), SCALE
        F_ZERO(SUM)
        SHRQ    $4, CX
        JZ      expdone

exploop:
        VMOVUPS (DI), W
        EXPSUM_STEP
        VMOVUPS E, (DI)
        F_ADD(SUM, SUM, E)
        ADDQ    $64, DI
        DECQ    CX
        JNZ     exploop

expdone:
        // the 16 lanes of SUM: the high half onto the low half, then as AVX2
        VEXTRACTF64X4 $1, SUM, Y7
        VADDPS  Y7, Y6, Y6
        VEXTRACTF128 $1, Y6, X7
        VADDPS  X7, X6, X6
        VHADDPS X6, X6, X6
        VHADDPS X6, X6, X6
        VMOVSS  X6, ret+32(FP)
        VZEROUPPER
        RET
