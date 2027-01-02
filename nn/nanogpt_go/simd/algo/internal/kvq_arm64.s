//go:build arm64 && !purego

// The neon (4 lanes) values kernels of kvq8_arm64.go with the steps of kvq8.h (the steps
// variants of Q4 and Q1): o += p[j] * row j for each j. A chunk of o is one block of 32
// values in V0..V7 (LANE_STEPS128R) for all rows. The kernels of 64 values a step are in
// kvq8_arm64.s; they are faster (the variants there).
//
// The registers: R0 o, R13 o + 64, R1 the values of row 0 of the chunk, R2 the values of a
// row, R3 the row bytes, R4 the scale of row 0 of the chunk, R5 the scale of a row, R6 the
// scale bytes of a row, R7 p, R8 the pointer to p[j], R9 len(p), R10 the rows left, R11
// the chunks, R12 the bits of kvqb<>, R14 the constants of kvqc<>. The constants of kvq8.h
// are registers.

#include "textflag.h"
#include "lanes_arm64.h"

// The pointer and the vector registers of kvq8.h.
#define QX R2
#define QP V8
#define QS V9
#define QT V10
#define QH V11
#define QB V12
#define QZ V13
#define QSIGN V14
#define QC15 V15
#define QC8 V16

// The bits of the lanes of step s of a Q1 block.
#define QBIT(s) 0+(s)*LANE_BYTES(R12)

// The Q4 encoder (kvq8.h): R0 q, R1 the scales, R2 the blocks, R3 x, R4 the blocks done,
// R5 the flag; the vector registers, the constants, and the F names of the loads and the
// stores.
#define QEQ R0
#define QEX R3
#define QEMP V0
#define QEMN V1
#define QET V2
#define QEM V3
#define QEA V4
#define QEB V5
#define QED V6
#define QEID V7
#define QEL V17
#define QEH V18
#define QEZ V19
#define QEINF V20
#define QEC85 V21
#define QEC8 V22
#define QEONE V23
#define QEMPX V0
#define QEMNX V1
#define QETF F2
#define QEDF F6
#define QELF F17
#define QEHF F18
#define QE_LOAD(d, df, off) FMOVQ 0+(off)(QEX), df

#define QE_STOREB(s)               \
        NEON_VMOVN_S32(QEL, QEL)   \
        NEON_VMOVN_S16(QEL, QEL)   \
        FMOVS   QELF, 0+(s)*4(QEQ)

#include "kvq8.h"

// QAARGS reads the arguments and the constants: R3 gets n >> shift (the row bytes), R6
// n >> sshift (the scale bytes of a row), R11 the chunks; the kernel ends at qadone if
// there is no chunk or no row.
#define QAARGS(shift, sshift)          \
        MOVD    o_base+0(FP), R0       \
        MOVD    o_len+8(FP), R11       \
        MOVD    q_base+24(FP), R1      \
        MOVD    scales_base+48(FP), R4 \
        MOVD    p_base+72(FP), R7      \
        MOVD    p_len+80(FP), R9       \
        LSR     $(shift), R11, R3      \
        LSR     $(sshift), R11, R6     \
        LSR     $5, R11, R11           \
        CBZ     R11, qadone            \
        CBZ     R9, qadone             \
        MOVD    $kvqc<>(SB), R14       \
        F_UNIFORM(QSIGN, R14)          \
        F_UNIFORM(QC15, R14)           \
        F_UNIFORM(QC8, R14)            \
        MOVD    $kvqb<>(SB), R12       \
        F_ZERO(QZ)

// QACHUNK loads the chunk of o and sets the pointers of row 0.
#define QACHUNK                                     \
        ADD     $64, R0, R13                        \
        VLD1    (R0), [V0.S4, V1.S4, V2.S4, V3.S4]  \
        VLD1    (R13), [V4.S4, V5.S4, V6.S4, V7.S4] \
        MOVD    R1, QX                              \
        MOVD    R4, R5                              \
        MOVD    R7, R8                              \
        MOVD    R9, R10

// QAFACTOR sets QP to p[j] times the scale of the block of row j.
#define QAFACTOR          \
        F_UNIFORM(QP, R8) \
        I_BCAST(QS, (R5)) \
        F_MUL(QP, QP, QS)

// QANEXT moves to the next row.
#define QANEXT               \
        ADD     R3, QX, QX   \
        ADD     R6, R5, R5   \
        SUBS    $1, R10, R10

// QASTORE writes the chunk of o.
#define QASTORE                                     \
        VST1    [V0.S4, V1.S4, V2.S4, V3.S4], (R0)  \
        VST1    [V4.S4, V5.S4, V6.S4, V7.S4], (R13) \
        ADD     $128, R0, R0

// func AxpyRowsQ4StepsNEONAsm(o []float32, q []byte, scales []float32, p []float32)
// The rows len(o)/2 bytes apart, a block 16 bytes, a scale for each 32 values.
TEXT ·AxpyRowsQ4StepsNEONAsm(SB), NOSPLIT, $0-96
        QAARGS(1, 3)

qachunk:
        QACHUNK

qarow:
        QAFACTOR
        LANE_STEPS64RR(QO4_ROW)
        QANEXT
        BNE     qarow
        QASTORE
        ADD     $16, R1, R1
        ADD     $4, R4, R4
        SUBS    $1, R11, R11
        BNE     qachunk

qadone:
        RET

// func AxpyRowsQ1StepsNEONAsm(o []float32, q []byte, scales []float32, p []float32)
// The rows len(o)/8 bytes apart, a chunk 4 bytes of bits, a scale for each 64 values, thus
// for each two chunks (len(o) a multiple of 64, R11 even).
TEXT ·AxpyRowsQ1StepsNEONAsm(SB), NOSPLIT, $0-96
        QAARGS(3, 4)

qachunk:
        QACHUNK

qarow:
        QAFACTOR
        I_BCAST(QB, (QX))
        LANE_STEPS128R(QO1_ROW)
        QANEXT
        BNE     qarow
        QASTORE
        ADD     $4, R1, R1
        SUBS    $1, R11, R11
        BEQ     qadone
        TBNZ    $0, R11, qachunk
        ADD     $4, R4, R4
        B       qachunk

qadone:
        RET

// func EncodeRowQ4NEONAsm(q []byte, scales []float32, x []float32) int
// The Q4 encoder (QE4_MAX, kvq8.h) of the len(scales) blocks of x, as NAME_QENC4 of
// kvq8_amd64.h: it gives the number of blocks before the first block with the flag of
// QE4_HEAD (len(scales) if none).
TEXT ·EncodeRowQ4NEONAsm(SB), NOSPLIT, $0-80
        MOVD    q_base+0(FP), QEQ
        MOVD    scales_base+24(FP), R1
        MOVD    scales_len+32(FP), R2
        MOVD    x_base+48(FP), QEX
        MOVD    ZR, R4
        CBZ     R2, qedone
        MOVD    $kvqc<>(SB), R14
        F_UNIFORM(QSIGN, R14)
        F_UNIFORM(QC15, R14)
        F_UNIFORM(QEINF, R14)
        F_UNIFORM(QEINF, R14)
        F_UNIFORM(QEINF, R14)
        F_UNIFORM(QEC85, R14)
        F_UNIFORM(QEC8, R14)
        F_UNIFORM(QEONE, R14)
        F_ZERO(QEZ)

qeblock:
        F_ZERO(QEMP)
        F_ZERO(QEMN)
        LANE_STEPS128(QE4_MAX)
        QE4_HEAD
        VMOV    QEA.S[0], R5
        CBNZW   R5, qedone
        FMOVS.P QEDF, 4(R1)
        QE4_ID
        LANE_STEPS64(QE4_Q)
        ADD     $16, QEQ, QEQ
        ADD     $128, QEX, QEX
        ADD     $1, R4, R4
        CMP     R4, R2
        BNE     qeblock

qedone:
        MOVD    R4, ret+72(FP)
        RET

// The Q1 encoder (kvq8.h): the 4 registers of the partial sums V8..V11, 16 steps; the bits
// from FCMGE (x >= 0), AND with the bit of each lane (kvqb<>, QBIT), OR into V12; after
// step 7 V13 keeps the bits 0..31. ADDV gives the words (the bits of the lanes differ).
#define QE164 V24

#define QE1_STEPS(m)                                                                      \
        m(0, V8) m(1, V9) m(2, V10) m(3, V11) m(4, V8) m(5, V9) m(6, V10) m(7, V11)       \
        QE1_HALF                                                                          \
        m(8, V8) m(9, V9) m(10, V10) m(11, V11) m(12, V8) m(13, V9) m(14, V10) m(15, V11)

#define QE1_BITS(s)                   \
        NEON_VCGEQ_F32(QEB, QET, QEZ) \
        B_ANDM(QEB, QEB, QBIT((s)%8)) \
        B_OR(V12, V12, QEB)

#define QE1_HALF        \
        F_MOV(V13, V12) \
        F_ZERO(V12)

// func EncodeRowQ1NEONAsm(q []byte, scales []float32, x []float32)
// The Q1 encoder (QE1_STEP, kvq8.h) of the len(scales) blocks of x: q the 8 bytes of each
// block. R0 q, R1 the scales, R2 the blocks, R3 x, R6 R7 the words of the bits.
TEXT ·EncodeRowQ1NEONAsm(SB), NOSPLIT, $0-72
        MOVD    q_base+0(FP), QEQ
        MOVD    scales_base+24(FP), R1
        MOVD    scales_len+32(FP), R2
        MOVD    x_base+48(FP), QEX
        CBZ     R2, q1done
        MOVD    $kvqc<>+(U_QE164*UNIFORM_BYTES)(SB), R14
        F_UNIFORM(QE164, R14)
        MOVD    $kvqb<>(SB), R12
        F_ZERO(QEZ)

q1block:
        F_ZERO(V8)
        F_ZERO(V9)
        F_ZERO(V10)
        F_ZERO(V11)
        F_ZERO(V12)
        QE1_STEPS(QE1_STEP)
        F_ADD(V8, V8, V10)
        F_ADD(V9, V9, V11)
        F_ADD(V8, V8, V9)
        NEON_VEXTQ_F32(QEA, V8, V8, 2)
        F_ADD(V8, V8, QEA)
        NEON_VPADDS_F32(8, 8)
        F_MUL(V8, V8, QE164)
        FMOVS.P F8, 4(R1)
        NEON_VADDVQ_U32(V13, V13)
        NEON_VADDVQ_U32(V12, V12)
        VMOV    V13.S[0], R6
        VMOV    V12.S[0], R7
        ORR     R7<<32, R6, R6
        MOVD.P  R6, 8(QEQ)
        ADD     $256, QEX, QEX
        SUBS    $1, R2, R2
        BNE     q1block

q1done:
        RET
