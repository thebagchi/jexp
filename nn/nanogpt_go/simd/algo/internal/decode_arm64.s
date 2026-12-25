//go:build arm64 && !purego

// The NEON (4 lanes) Q1 decode kernel of quant_arm64.go (QMatrix.DecodeRow), with the
// steps of decode.h: y = d * the values of len(scales) blocks of q, not 0 blocks. On the
// Jetson Orin Nano it is faster than the method of the Q8 and Q4 kernels (quant_arm64.s):
// 1.32 -> 0.96 ms for a 3072x768 matrix; for Q8 and Q4 the steps of decode.h are slower.
//
// The registers: R0 y, R1 q, R2 scales, R3 the blocks left, R4 the constants, R5 the bits
// of decb<>, R6 the parts of a Q1 block left. The constant of decode.h is a register.

#include "textflag.h"
#include "lanes_arm64.h"

// The pointers and the vector registers of decode.h for D1_STEP, with the F name of DT.
#define DY R0
#define DQ R1
#define DD V2
#define DW V3
#define DT V4
#define DTF F4
#define DZ V5
#define DSIGN V6

// The bits of the lanes of step s of a Q1 part.
#define DBIT(s) 0+(s)*LANE_BYTES(R5)

#include "decode.h"

// DARGS reads the arguments.
#define DARGS                         \
        MOVD    y+0(FP), R0           \
        MOVD    q+24(FP), R1          \
        MOVD    scales+48(FP), R2     \
        MOVD    scales_len+56(FP), R3

// func DecodeQ1NEONAsm(y []float32, q []byte, scales []float32)
TEXT ·DecodeQ1NEONAsm(SB), NOSPLIT, $0-72
        DARGS
        MOVD    $decc<>(SB), R4
        F_UNIFORM(DSIGN, R4)
        MOVD    $decb<>(SB), R5
        F_ZERO(DZ)

d1loop:
        F_UNIFORM(DD, R2)
        MOVD    $4, R6

d1part:
        I_BCAST(DW, (R1))
        LANE_STEPS128(D1_STEP)
        ADD     $4, R1
        ADD     $128, R0
        SUBS    $1, R6, R6
        BNE     d1part

        SUBS    $1, R3, R3
        BNE     d1loop
        RET
