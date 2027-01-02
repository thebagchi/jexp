// The values kernels of the amd64 sets (Kernels.AxpyRowsQ), with the steps of kvq8.h:
// kvq8_avx512_amd64.s, kvq8_avx2_amd64.s and kvq8_sse_amd64.s give the lane macros
// (lanes_*_amd64.h), the names of the kernels (NAME_QAXPY, NAME_QAXPY4, NAME_QAXPY1) and
// the vector registers QP, QT, QS, QH, QB, QZ, QF and QP2, then include this file. The bias
// variants (NAME_QAXPY4B, NAME_QAXPY1B) add the factors of the rows into QF and correct o
// at the end of a chunk; the sets use them (faster: avx2 1.28x Q4, 1.09x Q1; sse 1.31x Q4,
// 1.21x Q1). A chunk is one block of o (32 values, 128 bytes, LANE_STEPS128R) for all
// rows.
//
// The registers: DI o, SI the values of a row, DX the row bytes, R10 the bytes from the
// scale of a row to the scale of the next row minus 4, CX the chunks, R12 the values of
// row 0 of the chunk, R8 its scale, R13 p, AX len(p); BX, R9 and R11 the pointers to p[j]
// and the scale, and the rows left. The constants of kvq8.h are memory operands.

// The pointers of kvq8.h.
#define QX SI
#define QW DI

// The memory operand of constant i of kvqc<> (kvq8.h).
#define KVQU(i) kvqc<>+(i)*UNIFORM_BYTES(SB)

// The constants of kvq8.h.
#define QSIGN KVQU(U_QSIGN)
#define QC15 KVQU(U_Q15)
#define QC8 KVQU(U_Q8)
#define QM8 KVQU(U_QM8)
#define QEINF KVQU(U_QEINF)
#define QEC85 KVQU(U_QEC85)
#define QEC8 KVQU(U_QEC8)
#define QEONE KVQU(U_QEONE)
#define QE164 KVQU(U_QE164)

// The pointers, the load and the store of the Q4 encoder (kvq8.h).
#define QEX R8
#define QEQ DI
#define QE_LOAD(d, df, off) F_MOV(d, 0+(off)(QEX))
#define QE_STOREB(s) I_STOREB(0+(s)*(LANE_BYTES/4)(QEQ), QEL, QELX)

// The bits of the lanes of step s of a Q1 block.
#define QBIT(s) kvqb<>+(s)*LANE_BYTES(SB)

#include "kvq8.h"

// QO_LOAD and QO_STORE are step s of a chunk of o in the register r: r = o, o = r.
#define QO_LOAD(s, r)   F_MOV(r, 0+(s)*LANE_BYTES(QW))
#define QO_STORE(s, r)  F_STORE(0+(s)*LANE_BYTES(QW), r, r)

// QAARGS reads the arguments; DX gets n (the row bytes of Q8: the Q4 and Q1 kernels
// shift it), R10 the scale bytes of a row minus 4, n >> sshift minus 4, CX the chunks; the
// kernel ends at qadone if there is no chunk or no row.
#define QAARGS(sshift)                 \
        MOVQ    o_base+0(FP), QW       \
        MOVQ    o_len+8(FP), CX        \
        MOVQ    q_base+24(FP), R12     \
        MOVQ    scales_base+48(FP), R8 \
        MOVQ    p_base+72(FP), R13     \
        MOVQ    p_len+80(FP), AX       \
        MOVQ    CX, DX                 \
        MOVQ    CX, R10                \
        SHRQ    $(sshift), R10         \
        SUBQ    $4, R10                \
        TESTQ   AX, AX                 \
        JZ      qadone                 \
        SHRQ    $5, CX                 \
        JZ      qadone

// QACHUNK loads the chunk of o and sets the pointers of row 0.
#define QACHUNK                 \
        LANE_STEPS128R(QO_LOAD) \
        MOVQ    R12, QX         \
        MOVQ    R8, R9          \
        MOVQ    R13, BX         \
        MOVQ    AX, R11

// QAFACTOR sets QP to p[j] times the scale of the block of row j.
#define QAFACTOR          \
        F_UNIFORM(QP, BX) \
        F_UNIFORM(QS, R9) \
        F_MUL(QP, QP, QS)

// QANEXT moves to the next row: the values DX bytes on, the scale R10 + 4 bytes on.
#define QANEXT          \
        ADDQ    DX, QX  \
        ADDQ    R10, R9 \
        DECQ    R11

// The Q8 axpy kernel: o += p[j] * row j for each j; len(o) a multiple of 32, the rows
// len(o) bytes apart, a scale for each 32 values.
//
// func NAME_QAXPY(o []float32, q []byte, scales []float32, p []float32)
TEXT NAME_QAXPY(SB), NOSPLIT, $0-96
        QAARGS(3)

qachunk:
        QACHUNK

qarow:
        QAFACTOR
        LANE_STEPS128R(QO_ROW)
        QANEXT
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

// The Q4 axpy kernel: as the Q8 kernel, the rows len(o)/2 bytes apart, a block 16 bytes.
//
// func NAME_QAXPY4(o []float32, q []byte, scales []float32, p []float32)
TEXT NAME_QAXPY4(SB), NOSPLIT, $0-96
        QAARGS(3)
        SHRQ    $1, DX

qachunk:
        QACHUNK

qarow:
        QAFACTOR
        LANE_STEPS64RR(QO4_ROW)
        QANEXT
        JNZ     qarow
        LANE_STEPS128R(QO_STORE)
        ADDQ    $128, QW
        ADDQ    $16, R12
        ADDQ    $4, R8
        DECQ    CX
        JNZ     qachunk

qadone:
        LANE_END
        RET

// The Q1 axpy kernel: the rows len(o)/8 bytes apart, a scale for each 64 values, thus
// for each two chunks (len(o) a multiple of 64, CX even): the 4 bytes of the bits of a
// chunk in all lanes of QB, then QO1_ROW.
//
// func NAME_QAXPY1(o []float32, q []byte, scales []float32, p []float32)
TEXT NAME_QAXPY1(SB), NOSPLIT, $0-96
        QAARGS(4)
        SHRQ    $3, DX
        F_ZERO(QZ)

qachunk:
        QACHUNK

qarow:
        QAFACTOR
        I_BCAST(QB, (QX))
        LANE_STEPS128R(QO1_ROW)
        QANEXT
        JNZ     qarow
        LANE_STEPS128R(QO_STORE)
        ADDQ    $128, QW
        ADDQ    $4, R12
        DECQ    CX
        JZ      qadone
        TESTQ   $1, CX
        JNZ     qachunk
        ADDQ    $4, R8
        JMP     qachunk

qadone:
        LANE_END
        RET

// The Q4 axpy kernel of the bias variant (QO4B_ROW): as NAME_QAXPY4, then o += -8 * QF.
//
// func NAME_QAXPY4B(o []float32, q []byte, scales []float32, p []float32)
TEXT NAME_QAXPY4B(SB), NOSPLIT, $0-96
        QAARGS(3)
        SHRQ    $1, DX

qachunk:
        QACHUNK
        F_ZERO(QF)

qarow:
        QAFACTOR
        F_ADD(QF, QF, QP)
        LANE_STEPS64RR(QO4B_ROW)
        QANEXT
        JNZ     qarow
        LANE_STEPS128R(QO4B_FIX)
        LANE_STEPS128R(QO_STORE)
        ADDQ    $128, QW
        ADDQ    $16, R12
        ADDQ    $4, R8
        DECQ    CX
        JNZ     qachunk

qadone:
        LANE_END
        RET

// The Q1 axpy kernel of the bias variant (QO1B_ROW): as NAME_QAXPY1 with QP2 = QP + QP,
// then o -= QF.
//
// func NAME_QAXPY1B(o []float32, q []byte, scales []float32, p []float32)
TEXT NAME_QAXPY1B(SB), NOSPLIT, $0-96
        QAARGS(4)
        SHRQ    $3, DX

qachunk:
        QACHUNK
        F_ZERO(QF)

qarow:
        QAFACTOR
        F_ADD(QF, QF, QP)
        F_ADD(QP2, QP, QP)
        I_BCAST(QB, (QX))
        LANE_STEPS128R(QO1B_ROW)
        QANEXT
        JNZ     qarow
        LANE_STEPS128R(QO1B_FIX)
        LANE_STEPS128R(QO_STORE)
        ADDQ    $128, QW
        ADDQ    $4, R12
        DECQ    CX
        JZ      qadone
        TESTQ   $1, CX
        JNZ     qachunk
        ADDQ    $4, R8
        JMP     qachunk

qadone:
        LANE_END
        RET

// func NAME_QENC4(q []byte, scales []float32, x []float32) int
// The Q4 encoder (QE4_MAX, kvq8.h) of the len(scales) blocks of x: q the 16 bytes of each
// block. It gives the number of blocks before the first block with the flag of QE4_HEAD
// (len(scales) if none); the scale of that block is then the flag (EncodeQ4 writes it).
// SI the scales, CX the blocks, AX the blocks done, BX the flag.
TEXT NAME_QENC4(SB), NOSPLIT, $0-80
        MOVQ    q_base+0(FP), QEQ
        MOVQ    scales_base+24(FP), SI
        MOVQ    scales_len+32(FP), CX
        MOVQ    x_base+48(FP), QEX
        XORQ    AX, AX
        F_ZERO(QEZ)
        TESTQ   CX, CX
        JZ      qedone

qeblock:
        F_ZERO(QEMP)
        F_ZERO(QEMN)
        LANE_STEPS128(QE4_MAX)
        QE4_HEAD
        F_STORE1((SI), QEAX)
        MOVL    (SI), BX
        TESTL   BX, BX
        JNZ     qedone
        F_STORE1((SI), QEDX)
        QE4_ID
        LANE_STEPS64(QE4_Q)
        ADDQ    $16, QEQ
        ADDQ    $4, SI
        ADDQ    $128, QEX
        INCQ    AX
        CMPQ    AX, CX
        JLT     qeblock

qedone:
        MOVQ    AX, ret+72(FP)
        LANE_END
        RET

// func NAME_QENC1(q []byte, scales []float32, x []float32)
// The Q1 encoder (QE1_STEP, kvq8.h) of the len(scales) blocks of x: q the 8 bytes of
// each block. The target gives QE1_ZERO (the partial sums 0), QE1_STEPS(m) (m(s, acc) for
// the steps of 256 bytes), QE1_BITS(s) (the bits of step s into BX, R9 a temporary) and
// QE1_FOLD (the sum in lane 0 of QED). SI the scales, CX the blocks.
TEXT NAME_QENC1(SB), NOSPLIT, $0-72
        MOVQ    q_base+0(FP), QEQ
        MOVQ    scales_base+24(FP), SI
        MOVQ    scales_len+32(FP), CX
        MOVQ    x_base+48(FP), QEX
        F_ZERO(QEZ)
        TESTQ   CX, CX
        JZ      q1done

q1block:
        QE1_ZERO
        XORQ    BX, BX
        QE1_STEPS(QE1_STEP)
        QE1_FOLD
        F_MUL(QED, QED, QE164)
        F_STORE1((SI), QEDX)
        MOVQ    BX, (QEQ)
        ADDQ    $8, QEQ
        ADDQ    $4, SI
        ADDQ    $256, QEX
        DECQ    CX
        JNZ     q1block

q1done:
        LANE_END
        RET
