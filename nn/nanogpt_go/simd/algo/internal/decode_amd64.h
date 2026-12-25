// The decode kernels of the amd64 sets (Kernels.DecodeRow), with the steps of decode.h:
// decode_avx512_amd64.s, decode_avx2_amd64.s and decode_sse_amd64.s give the lane macros
// (lanes_*_amd64.h), the names of the kernels (NAME_D8, NAME_D4, NAME_D1) and the vector
// registers, then include this file.
//
// The registers: DI y, SI q, R8 scales, CX the blocks, AX the parts of a Q1 block. The
// constants of decode.h are memory operands.

// The pointers of decode.h, and the names of the registers for F_STORE (the same names
// on amd64).
#define DY DI
#define DQ SI
#define DVF DV
#define DHF DH
#define DTF DT

// The memory operand of constant i of decc<> (decode.h).
#define DECU(i) decc<>+(i)*UNIFORM_BYTES(SB)

// The constants of decode.h.
#define DSIGN DECU(U_DSIGN)
#define DC15 DECU(U_D15)
#define DC8 DECU(U_D8)

// The bits of the lanes of step s of a Q1 part.
#define DBIT(s) decb<>+(s)*LANE_BYTES(SB)

#include "decode.h"

// DARGS reads the arguments; the kernel ends at ddone if there is no block.
#define DARGS                          \
        MOVQ    y_base+0(FP), DI       \
        MOVQ    q_base+24(FP), SI      \
        MOVQ    scales_base+48(FP), R8 \
        MOVQ    scales_len+56(FP), CX  \
        TESTQ   CX, CX                 \
        JZ      ddone

// The Q8 kernel: a block is 32 bytes.
//
// func NAME_D8(y []float32, q []byte, scales []float32)
TEXT NAME_D8(SB), NOSPLIT, $0-72
        DARGS

d8loop:
        F_UNIFORM(DD, R8)
        LANE_STEPS128(D8_STEP)
        ADDQ    $32, SI
        ADDQ    $128, DI
        DECQ    CX
        JNZ     d8loop

ddone:
        LANE_END
        RET

// The Q4 kernel: a block is 16 bytes.
//
// func NAME_D4(y []float32, q []byte, scales []float32)
TEXT NAME_D4(SB), NOSPLIT, $0-72
        DARGS

d4loop:
        F_UNIFORM(DD, R8)
        LANE_STEPS64(D4_STEP)
        ADDQ    $16, SI
        ADDQ    $128, DI
        DECQ    CX
        JNZ     d4loop

ddone:
        LANE_END
        RET

// The Q1 kernel: a block is 16 bytes (128 values), 4 parts of 32 values.
//
// func NAME_D1(y []float32, q []byte, scales []float32)
TEXT NAME_D1(SB), NOSPLIT, $0-72
        DARGS
        F_ZERO(DZ)

d1loop:
        F_UNIFORM(DD, R8)
        MOVQ    $4, AX

d1part:
        I_BCAST(DW, (SI))
        LANE_STEPS128(D1_STEP)
        ADDQ    $4, SI
        ADDQ    $128, DI
        DECQ    AX
        JNZ     d1part

        DECQ    CX
        JNZ     d1loop

ddone:
        LANE_END
        RET
