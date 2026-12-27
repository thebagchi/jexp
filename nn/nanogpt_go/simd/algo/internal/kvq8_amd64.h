// The Q8 values kernel of the amd64 sets (Kernels.AxpyRowsQ8), with the steps of kvq8.h:
// kvq8_avx512_amd64.s, kvq8_avx2_amd64.s and kvq8_sse_amd64.s give the lane macros
// (lanes_*_amd64.h), the name of the kernel (NAME_QAXPY) and the vector registers QP, QT
// and QS, then include this file. A chunk is one block of o (QBlock8 values, 128 bytes,
// LANE_STEPS128R) for all rows.
//
// The registers: DI o, SI the values of a row, DX the row bytes (n), R10 the bytes from
// the scale of a row to the scale of the next row minus 4, CX the chunks, R12 the values of
// row 0 of the chunk, R8 its scale, R13 p, AX len(p); BX, R9 and R11 the pointers to p[j]
// and the scale, and the rows left.

// The pointers of kvq8.h.
#define QX SI
#define QW DI

#include "kvq8.h"

// The axpy kernel: o += p[j] * row j for each j; len(o) a multiple of QBlock8, the rows
// len(o) bytes apart.
//
// func NAME_QAXPY(o []float32, q []byte, scales []float32, p []float32)
TEXT NAME_QAXPY(SB), NOSPLIT, $0-96
        MOVQ    o_base+0(FP), QW
        MOVQ    o_len+8(FP), CX
        MOVQ    q_base+24(FP), R12
        MOVQ    scales_base+48(FP), R8
        MOVQ    p_base+72(FP), R13
        MOVQ    p_len+80(FP), AX
        MOVQ    CX, DX
        MOVQ    CX, R10
        SHRQ    $3, R10
        SUBQ    $4, R10
        TESTQ   AX, AX
        JZ      qadone
        SHRQ    $5, CX
        JZ      qadone

qachunk:
        LANE_STEPS128R(QO_LOAD)
        MOVQ    R12, QX
        MOVQ    R8, R9
        MOVQ    R13, BX
        MOVQ    AX, R11

qarow:
        F_UNIFORM(QP, BX)
        F_UNIFORM(QS, R9)
        F_MUL(QP, QP, QS)
        LANE_STEPS128R(QO_ROW)
        ADDQ    DX, QX
        ADDQ    R10, R9
        DECQ    R11
        JNZ     qarow
        LANE_STEPS128R(QO_STORE)
        ADDQ    $128, QW
        ADDQ    $32, R12
        ADDQ    $4, R8
        DECQ    CX
        JNZ     qachunk

qadone:
        LANE_END
        RET
