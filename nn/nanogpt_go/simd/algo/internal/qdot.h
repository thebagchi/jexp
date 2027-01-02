// The integer dot4 kernels of the amd64 sets (QMatrix.Dot4IntArgs): 4 rows of Q8, Q4 or
// Q1 times x with 8 bits (QVector: xq, the scales xs, the sums of the blocks xsums), for
// the rows as in the matrix, for the packed rows (QMatrix.PackInt) and for the Q1 rows of
// the KV cache (NAME_R1, a scale for each 64 values). One source for all targets (the ISPC
// model, as expsum.h): qdot_avx512_amd64.s (Y registers, VNNI), qdot_avx2_amd64.s and
// qdot_sse_amd64.s give the lane macros (lanes_*_amd64.h), the names of the kernels
// (NAME_*) and the vector registers, then include this file.
//
// A block of x is 32 values. The products of a block are int32 lanes (exact), and one
// lane of the X register QI0X is one row; then the float part, also one lane for each
// row: sum += (scale * dx) * float32(s), F_FMA (one rounding for avx512 and avx2, two for
// sse).
// Thus the packed kernel and the kernel of the rows as in the matrix give the same sums.
//
// The packed rows (PackInt): part k of a block (16 bytes) has 4 bytes of each row, and
// X_PART gives the 4 bytes of x for it in each lane. For Q4, XOR 0x88 gives the 4 bits
// unsigned (u = v + 8), and the sum of x (xsums) times 8 gives the products with v.
//
// The registers: DI the arguments, SI q, BX rowBytes, R12 3*BX, R8 scales, R13 the bytes
// of the scales of a row, R10 3*R13, R9 xq, R11 xs, R14 xsums, DX sums, CX the blocks,
// AX the parts of a Q1 block. The vector registers (the target defines them): QACC the 4
// sums, QI0..QI3 the int32 sums of the rows (QI0X the X register of QI0), QW the bytes of
// q, QH the high 4 bits of Q4, QX x, QS the scales, QD dx, QC the sum of x, QT the
// scales times dx.

LANES_INT_TABLE

// QARGS reads the arguments (QDotArgs) and sets QACC to zero; CX gets len(xq) >> shift
// (the blocks of the scales of a row), and the kernel ends at qdone if CX is 0.
#define QARGS(shift)                      \
        MOVQ    a+0(FP), DI               \
        MOVQ    QDotArgs_q(DI), SI        \
        MOVQ    QDotArgs_rowBytes(DI), BX \
        MOVQ    QDotArgs_scales(DI), R8   \
        MOVQ    QDotArgs_sums(DI), DX     \
        MOVQ    QDotArgs_xq(DI), R9       \
        MOVQ    QDotArgs_xq+8(DI), CX     \
        MOVQ    QDotArgs_xs(DI), R11      \
        MOVQ    QDotArgs_xsums(DI), R14   \
        SHRQ    $(shift), CX              \
        LEAQ    (BX)(BX*2), R12           \
        LEAQ    (CX*4), R13               \
        LEAQ    (R13)(R13*2), R10         \
        F_ZERO(QACC)                      \
        TESTQ   CX, CX                    \
        JZ      qdone

// QZERO4 sets the int32 sums of the 4 rows to zero.
#define QZERO4      \
        F_ZERO(QI0) \
        F_ZERO(QI1) \
        F_ZERO(QI2) \
        F_ZERO(QI3)

// QROWS4 adds the lanes of the 4 int32 sums: lane k of QI0X is row k.
#define QROWS4                      \
        I_HSUM4(QI0, QI1, QI2, QI3) \
        I_FOLD(QI0X, QI0)

// QSCALES4 sets QS to the scales of the 4 rows (unpacked rows).
#define QSCALES4                                                 \
        F_LOAD4(QS, (R8), (R8)(R13*1), (R8)(R13*2), (R8)(R10*1))

// QMINUS8C subtracts 8 times the sum of the block of x (Q4: the 4 bits unsigned).
#define QMINUS8C              \
        F_UNIFORM(QC, R14)    \
        I_SHL(QC, QC, 3)      \
        I_SUB(QI0X, QI0X, QC)

// QFLOAT adds the int32 sums QI0X times the scales QS times dx to QACC.
#define QFLOAT                \
        I_TOF(QI0X, QI0X)     \
        F_UNIFORM(QD, R11)    \
        F_MUL(QS, QS, QD)     \
        F_FMA(QACC, QI0X, QS)

// QFIX8 and QFIX1 subtract the bias of the byte products of I8_DOT (LANE_I8_BIAS: the
// products of w + 128, lanes_avx512_amd64.h): 128 times the sum of the block of x (QFIX8,
// after the int32 sums) or 256 times C (QFIX1, after 2M + C of a Q1 part). They are empty
// for the targets with exact products.
#ifdef LANE_I8_BIAS

#define QFIX8                  \
        F_UNIFORM(QC, R14)     \
        I8_UNBIAS(QI0X, QC, 7)

#define QFIX1 I8_UNBIAS(QI0X, QC, 8)
#else
#define QFIX8
#define QFIX1
#endif

// QEND writes the 4 sums.
#define QEND              \
        F_MOV((DX), QACC) \
        LANE_END

// Q8P_STEP is step s of a packed Q8 block: the parts of 4 bytes times x.
#define Q8P_STEP(s)                     \
        F_MOV(QW, 0+(s)*LANE_BYTES(SI)) \
        X_PART(QX, s, R9)               \
        I8_DOT(QI0, QW, QX)

// Q4P_STEP is step s of a packed Q4 block: the low 4 bits times the parts of x[0:16],
// the high 4 bits times the parts of x[16:32].
#define Q4P_STEP(s)                      \
        F_MOV(QW, 0+(s)*LANE_BYTES(SI))  \
        B_XOR(QW, QW, LANE_K88)          \
        H_SHR(QH, QW, 4)                 \
        B_AND(QW, QW, LANE_K0F)          \
        B_AND(QH, QH, LANE_K0F)          \
        X_PART(QX, s, R9)                \
        U8_DOT(QI0, QW, QX)              \
        X_PART(QX, (s)+4/LANE_PARTS, R9) \
        U8_DOT(QI0, QH, QX)

// Q8U_STEP is step s of a Q8 block of the 4 rows.
#define Q8U_STEP(s)                            \
        F_MOV(QX, 0+(s)*LANE_BYTES(R9))        \
        F_MOV(QW, 0+(s)*LANE_BYTES(SI))        \
        I8_DOT(QI0, QW, QX)                    \
        F_MOV(QW, 0+(s)*LANE_BYTES(SI)(BX*1))  \
        I8_DOT(QI1, QW, QX)                    \
        F_MOV(QW, 0+(s)*LANE_BYTES(SI)(BX*2))  \
        I8_DOT(QI2, QW, QX)                    \
        F_MOV(QW, 0+(s)*LANE_BYTES(SI)(R12*1)) \
        I8_DOT(QI3, QW, QX)

// Q4U_STEP is step s of a Q4 block of the 4 rows.
#define Q4U_STEP(s)                     \
        F_MOV(QX, 0+(s)*LANE_BYTES(R9)) \
        B_NIBSTEP(QW, (SI), s)          \
        U8_DOT(QI0, QW, QX)             \
        B_NIBSTEP(QW, (SI)(BX*1), s)    \
        U8_DOT(QI1, QW, QX)             \
        B_NIBSTEP(QW, (SI)(BX*2), s)    \
        U8_DOT(QI2, QW, QX)             \
        B_NIBSTEP(QW, (SI)(R12*1), s)   \
        U8_DOT(QI3, QW, QX)

// Q1U_STEP is step s of a part of a Q1 block of the 4 rows (32 values): the masks of the
// bits that are 1 times x, thus -P with P the sum of x where the bit is 1.
#define Q1U_STEP(s)                     \
        F_MOV(QX, 0+(s)*LANE_BYTES(R9)) \
        B_BITSTEP(QW, (SI), s)          \
        I8_DOT(QI0, QW, QX)             \
        B_BITSTEP(QW, (SI)(BX*1), s)    \
        I8_DOT(QI1, QW, QX)             \
        B_BITSTEP(QW, (SI)(BX*2), s)    \
        I8_DOT(QI2, QW, QX)             \
        B_BITSTEP(QW, (SI)(R12*1), s)   \
        I8_DOT(QI3, QW, QX)

// The packed Q8 kernel: a block is 128 bytes, the 4 scales one load.
//
// func NAME_P8(a *QDotArgs)
TEXT NAME_P8(SB), NOSPLIT, $0-8
        QARGS(5)

p8loop:
        F_ZERO(QI0)
        LANE_STEPS128(Q8P_STEP)
        I_FOLD(QI0X, QI0)
        QFIX8
        F_MOV(QS, (R8))
        QFLOAT
        ADDQ    $128, SI
        ADDQ    $16, R8
        ADDQ    $32, R9
        DECQ    CX
        JNZ     p8loop

qdone:
        QEND
        RET

// The packed Q4 kernel: a block is 64 bytes, the 4 scales (divided by QPackScale) one
// load, thus the int32 sums times 16.
//
// func NAME_P4(a *QDotArgs)
TEXT NAME_P4(SB), NOSPLIT, $0-8
        QARGS(5)

p4loop:
        F_ZERO(QI0)
        LANE_STEPS64(Q4P_STEP)
        I_FOLD(QI0X, QI0)
        QMINUS8C
        I_SHL(QI0X, QI0X, 4)
        F_MOV(QS, (R8))
        QFLOAT
        ADDQ    $64, SI
        ADDQ    $16, R8
        ADDQ    $32, R9
        DECQ    CX
        JNZ     p4loop

qdone:
        QEND
        RET

// The Q8 kernel of the rows as in the matrix: a block is 32 bytes of each row.
//
// func NAME_I8(a *QDotArgs)
TEXT NAME_I8(SB), NOSPLIT, $0-8
        QARGS(5)

i8loop:
        QZERO4
        LANE_STEPS32(Q8U_STEP)
        QROWS4
        QFIX8
        QSCALES4
        QFLOAT
        ADDQ    $32, SI
        ADDQ    $4, R8
        ADDQ    $32, R9
        DECQ    CX
        JNZ     i8loop

qdone:
        QEND
        RET

// The Q4 kernel of the rows as in the matrix: a block is 16 bytes of each row.
//
// func NAME_I4(a *QDotArgs)
TEXT NAME_I4(SB), NOSPLIT, $0-8
        QARGS(5)

i4loop:
        QZERO4
        LANE_STEPS32(Q4U_STEP)
        QROWS4
        QMINUS8C
        QSCALES4
        QFLOAT
        ADDQ    $16, SI
        ADDQ    $4, R8
        ADDQ    $32, R9
        DECQ    CX
        JNZ     i4loop

qdone:
        QEND
        RET

// The Q1 kernel: a block is 128 values (16 bytes of each row, one scale), 4 parts of 32
// values (one dx each). The products of a part are P - (C - P) = -(2M + C), with
// M = -P (Q1U_STEP) and C the sum of x (xsums), thus F_FMS.
//
// func NAME_I1(a *QDotArgs)
TEXT NAME_I1(SB), NOSPLIT, $0-8
        QARGS(7)

i1block:
        QSCALES4
        MOVQ    $4, AX

i1part:
        QZERO4
        LANE_STEPS32(Q1U_STEP)
        QROWS4
        I_ADD(QI0X, QI0X, QI0X)
        F_UNIFORM(QC, R14)
        I_ADD(QI0X, QI0X, QC)
        QFIX1
        I_TOF(QI0X, QI0X)
        F_UNIFORM(QD, R11)
        F_MUL(QT, QS, QD)
        F_FMS(QACC, QI0X, QT)
        ADDQ    $4, SI
        ADDQ    $32, R9
        DECQ    AX
        JNZ     i1part

        ADDQ    $4, R8
        DECQ    CX
        JNZ     i1block

qdone:
        QEND
        RET

// The Q1 kernel of the rows of the KV cache (QRows, Kernels.DotRowsQ): as NAME_I1, but a
// block is 64 values (8 bytes of each row, one scale), 2 parts of 32 values.
//
// func NAME_R1(a *QDotArgs)
TEXT NAME_R1(SB), NOSPLIT, $0-8
        QARGS(6)

r1block:
        QSCALES4
        MOVQ    $2, AX

r1part:
        QZERO4
        LANE_STEPS32(Q1U_STEP)
        QROWS4
        I_ADD(QI0X, QI0X, QI0X)
        F_UNIFORM(QC, R14)
        I_ADD(QI0X, QI0X, QC)
        QFIX1
        I_TOF(QI0X, QI0X)
        F_UNIFORM(QD, R11)
        F_MUL(QT, QS, QD)
        F_FMS(QACC, QI0X, QT)
        ADDQ    $4, SI
        ADDQ    $32, R9
        DECQ    AX
        JNZ     r1part

        ADDQ    $4, R8
        DECQ    CX
        JNZ     r1block

qdone:
        QEND
        RET
