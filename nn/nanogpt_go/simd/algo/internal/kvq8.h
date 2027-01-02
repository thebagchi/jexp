// The steps of the values kernels of the KV cache (Kernels.AxpyRowsQ, kvq8.go, kvq.go):
// o += p[j] * row j for Q8, Q4 and Q1 rows. One source for all targets (the ISPC model, as
// half.h): kvq8_amd64.h (the avx512, avx2 and sse kernels) and kvq_arm64.s (the steps
// variants of neon Q4 and Q1) give the lane macros (lanes_*.h), the registers and the
// constants, write the loops, and include this file. The neon set uses the kernels of
// kvq8_arm64.s, which do 64 values of a row in one step (a row of a GPT-2 head in one
// piece) and are faster.
//
// A chunk of o is one block of 32 values (128 bytes) in the registers of LANE_STEPS128R,
// for all rows; QP is p[j] times the scale of the block of row j in all lanes. A step
// does LANE_BYTES/4 values of a row:
//
//   - Q8: I_LOADB changes the int8 values into int32 lanes, I_TOF into float32, and
//     o += QP * value (F_FMA), as AxpyRowsQ8Go.
//   - Q4: I_LOADBU reads the bytes of the block; the low 4 bits are the values of step s,
//     the high 4 bits the values of step s of the second half (16 values on), minus 8;
//     o += QP * value (F_FMA), as AxpyRowsQ4Go. A step of LANE_STEPS64RR has the two
//     registers of o.
//   - Q1: the 32 bits of the block in all lanes (QW), the bit of each lane (QBIT), and
//     o += QP with the sign bit flipped where the bit is 0: -QP or +QP, the same bits as
//     AxpyRowsQ1Go (an addition, no multiplication).
//
// F_FMA rounds one time on avx512, avx2 and neon, two times on sse and in Go (a
// multiplication and an addition), thus Q8 and Q4 can differ in the last bit; Q1 gives
// the same bits in each set.
//
// The names that the target gives: the pointers QX (the values of a row) and QW (o); the
// vector registers QP, QT and QH (the values of a step), QB (the bits of a Q1 block in all
// lanes) and QZ (zero); the constants QC15 (15), QC8 (8) and QSIGN (the sign bit) as
// int32 lanes (memory operands or registers), and QBIT(s), the memory operand of the bits
// of the lanes of step s (1 << i in lane i, kvqb<>).

// The constants of kvqc<>, in this order: the sign bit, 15 and 8 (int32), -8.0 (float32),
// the constants of the Q4 encoder: the bits of +Inf, 8.5, -0.125 and 1.0, and 1/64 (the Q1
// encoder). The target gives QSIGN, QC15, QC8, QM8, QEINF, QEC85, QEC8, QEONE and QE164
// from them (a memory operand, or a register that it loads).
#define U_QSIGN 0
#define U_Q15 1
#define U_Q8 2
#define U_QM8 3
#define U_QEINF 4
#define U_QEC85 5
#define U_QEC8 6
#define U_QEONE 7
#define U_QE164 8

UNIFORM_DATA(kvqc, U_QSIGN, $0x80000000)
UNIFORM_DATA(kvqc, U_Q15, $0x0000000f)
UNIFORM_DATA(kvqc, U_Q8, $0x00000008)
UNIFORM_DATA(kvqc, U_QM8, $0xc1000000)
UNIFORM_DATA(kvqc, U_QEINF, $0x7f800000)
UNIFORM_DATA(kvqc, U_QEC85, $0x41080000)
UNIFORM_DATA(kvqc, U_QEC8, $0xbe000000)
UNIFORM_DATA(kvqc, U_QEONE, $0x3f800000)
UNIFORM_DATA(kvqc, U_QE164, $0x3c800000)
GLOBL kvqc<>(SB), RODATA|NOPTR, $(9*UNIFORM_BYTES)

// The bit of lane i of a Q1 block (32 values): 1 << i.
DATA kvqb<>+0(SB)/8, $0x0000000200000001
DATA kvqb<>+8(SB)/8, $0x0000000800000004
DATA kvqb<>+16(SB)/8, $0x0000002000000010
DATA kvqb<>+24(SB)/8, $0x0000008000000040
DATA kvqb<>+32(SB)/8, $0x0000020000000100
DATA kvqb<>+40(SB)/8, $0x0000080000000400
DATA kvqb<>+48(SB)/8, $0x0000200000001000
DATA kvqb<>+56(SB)/8, $0x0000800000004000
DATA kvqb<>+64(SB)/8, $0x0002000000010000
DATA kvqb<>+72(SB)/8, $0x0008000000040000
DATA kvqb<>+80(SB)/8, $0x0020000000100000
DATA kvqb<>+88(SB)/8, $0x0080000000400000
DATA kvqb<>+96(SB)/8, $0x0200000001000000
DATA kvqb<>+104(SB)/8, $0x0800000004000000
DATA kvqb<>+112(SB)/8, $0x2000000010000000
DATA kvqb<>+120(SB)/8, $0x8000000040000000
GLOBL kvqb<>(SB), RODATA|NOPTR, $128

// QO_ROW is step s of a Q8 block for the register r of o.
#define QO_ROW(s, r)                          \
        I_LOADB(QT, 0+(s)*(LANE_BYTES/4)(QX)) \
        I_TOF(QT, QT)                         \
        F_FMA(r, QT, QP)

// QO4_ROW is step s of a Q4 block for the registers rl (the low 4 bits) and rh (the high
// 4 bits, 16 values on) of o.
#define QO4_ROW(s, rl, rh)                     \
        I_LOADBU(QT, 0+(s)*(LANE_BYTES/4)(QX)) \
        I_SAR(QH, QT, 4)                       \
        B_AND(QT, QT, QC15)                    \
        I_SUB(QT, QT, QC8)                     \
        I_SUB(QH, QH, QC8)                     \
        I_TOF(QT, QT)                          \
        I_TOF(QH, QH)                          \
        F_FMA(rl, QT, QP)                      \
        F_FMA(rh, QH, QP)

// QO4B_ROW is QO4_ROW of the bias variant: o += QP * u with the unsigned 4-bit values u (no
// subtraction of 8); the kernel adds -8 times the sum of the factors of the rows (QF) at
// the end of a chunk (QO4B_FIX).
#define QO4B_ROW(s, rl, rh)                    \
        I_LOADBU(QT, 0+(s)*(LANE_BYTES/4)(QX)) \
        I_SAR(QH, QT, 4)                       \
        B_AND(QT, QT, QC15)                    \
        I_TOF(QT, QT)                          \
        I_TOF(QH, QH)                          \
        F_FMA(rl, QT, QP)                      \
        F_FMA(rh, QH, QP)

// QO4B_FIX adds -8 * QF to the register r of o (the product is exact).
#define QO4B_FIX(s, r)  F_FMA(r, QF, QM8)

// QO1B_ROW is step s of a Q1 block of the bias variant: QT = ~0 where the bit of the lane
// is 1, r += QT & 2QP (QP2); the kernel subtracts the sum of the factors of the rows (QF)
// at the end of a chunk (QO1B_FIX). The same bits as AxpyRowsQ1BiasGo.
#define QO1B_ROW(s, r)          \
        B_ANDM(QT, QB, QBIT(s)) \
        I_EQ(QT, QT, QBIT(s))   \
        B_AND(QT, QT, QP2)      \
        F_ADD(r, r, QT)

// QO1B_FIX subtracts QF from the register r of o.
#define QO1B_FIX(s, r)  F_SUB(r, r, QF)

// QO1_ROW is step s of a Q1 block for the register r of o: QT = the bit of each lane,
// ~0 where it is 0, the sign bit there, QP with that sign bit flipped, r += QT.
#define QO1_ROW(s, r)           \
        B_ANDM(QT, QB, QBIT(s)) \
        I_EQ(QT, QT, QZ)        \
        B_AND(QT, QT, QSIGN)    \
        B_XOR(QT, QT, QP)       \
        F_ADD(r, r, QT)

// The Q4 encoder of the KV cache (EncodeRowQ4Go: EncodeQ4 for each block of a row), with
// the same bits as EncodeQ4 for all x. The target writes the loop over the blocks of a
// row: QE4_MAX for the steps of 128 bytes, QE4_HEAD, a test of the flag QEA (lane 0 not 0:
// the kernel ends and gives the block to EncodeQ4), the scale QED, QE4_ID, then QE4_Q for
// the steps of 64 bytes. The target gives QE_LOAD(d, df, off) (d = the values at byte off
// of the block of x; df the F name of d on arm64), QE_STOREB(s) (the int32 lanes of QEL
// as bytes at byte s*LANE_BYTES/4 of q), the vector registers QEMP, QEMN (the largest
// bits), QET, QEM, QEA, QEB, QED, QEID, QEL, QEH and QEZ (zero), with the X names QEMPX
// and QEMNX (I_HMAX), and the F names QETF, QELF and QEHF.
//
// The steps: QEMP is the largest of the bits of x as int32 (the negative values are
// negative int32 values), QEMN the largest of the bits of x ^ the sign bit (|x| of the
// negative values); m = max(QEMP, QEMN) is the largest |x| as bits. EncodeQ4 takes the
// first value with the largest |x|: if QEMP = QEMN (both signs) and m is not 0, or if m
// is a NaN (EncodeQ4 skips NaN), the flag is set. Else top = m with the sign bit where
// QEMP < m (m = 0 gives +0, as EncodeQ4), d = top * -0.125 (= top / -8, the same bits),
// id = 1 / d (0 if d = ±0), and for each value min(15, int32(x * id + 8.5)): AND 15 for
// values 0..15 (the low 4 bits), SHL 28 and SAR 24 for values 16..31 (the high 4 bits
// as a signed byte, for the signed saturation of I_STOREB).

// QE4_MAX is step s of the largest bits of a block.
#define QE4_MAX(s)                         \
        QE_LOAD(QET, QETF, (s)*LANE_BYTES) \
        I_MAX(QEMP, QEMP, QET)             \
        B_XOR(QET, QET, QSIGN)             \
        I_MAX(QEMN, QEMN, QET)

// QE4_HEAD sets the flag QEA and the scale QED of a block (QEB a temporary).
#define QE4_HEAD                  \
        I_HMAX(QEMPX, QEMP)       \
        I_HMAX(QEMNX, QEMN)       \
        F_SPREAD(QEMP, QEMPX)     \
        F_SPREAD(QEMN, QEMNX)     \
        I_MAX(QEM, QEMP, QEMN)    \
        I_EQ(QEA, QEMP, QEMN)     \
        I_EQ(QEB, QEM, QEZ)       \
        B_ANDNOT(QEB, QEB, QEA)   \
        I_MIN(QEA, QEM, QEINF)    \
        I_EQ(QEA, QEA, QEM)       \
        I_EQ(QEA, QEA, QEZ)       \
        B_OR(QEA, QEA, QEB)       \
        I_EQ(QEB, QEMP, QEM)      \
        B_ANDNOT(QEB, QEB, QSIGN) \
        B_OR(QED, QEM, QEB)       \
        F_MUL(QED, QED, QEC8)

// QE4_ID sets QEID to 1 / QED, 0 where QED is ±0.
#define QE4_ID                   \
        F_MOV(QEID, QEONE)       \
        F_DIV(QEID, QEID, QED)   \
        F_ABS(QET, QED)          \
        I_EQ(QET, QET, QEZ)      \
        B_ANDNOT(QET, QET, QEID) \
        F_MOV(QEID, QET)

// QE4_Q writes step s of the bytes of a block: values s*LANE_BYTES/4.. in the low 4 bits,
// the values 16 on in the high 4 bits.
#define QE4_Q(s)                              \
        QE_LOAD(QEL, QELF, (s)*LANE_BYTES)    \
        QE_LOAD(QEH, QEHF, 64+(s)*LANE_BYTES) \
        F_MUL(QEL, QEL, QEID)                 \
        F_MUL(QEH, QEH, QEID)                 \
        F_ADD(QEL, QEL, QEC85)                \
        F_ADD(QEH, QEH, QEC85)                \
        F_TOINT(QEL, QEL)                     \
        F_TOINT(QEH, QEH)                     \
        I_MIN(QEA, QEL, QC15)                 \
        I_MIN(QEB, QEH, QC15)                 \
        B_AND(QEL, QEA, QC15)                 \
        I_SHL(QEH, QEB, 28)                   \
        I_SAR(QEH, QEH, 24)                   \
        B_OR(QEL, QEL, QEH)                   \
        QE_STOREB(s)

// The Q1 encoder of the KV cache (EncodeRowQ1Go: EncodeQ1Lanes for each block of 64 values
// of a row), with the same bits as EncodeQ1Lanes for all x. The target writes the loop
// over the blocks: QE1_STEP for each step of 256 bytes with the register of the partial
// sums of the step (QE1Sums sums: the lanes of one register on avx512, 2 registers on avx2,
// 4 on sse and neon, in turn), the fold of the registers and F_HSUM (the halves) into lane
// 0, times 1/64 (QE164: the same bits as / 64). QE1_BITS(s) (the target) adds the bits of
// x >= 0 (0 for NaN, 1 for -0) of the lanes of step s in QET to the 64 bits of the block.

// QE1_STEP is step s of a Q1 block: acc += |x|, and the bits.
#define QE1_STEP(s, acc)                   \
        QE_LOAD(QET, QETF, (s)*LANE_BYTES) \
        F_ABS(QEA, QET)                    \
        F_ADD(acc, acc, QEA)               \
        QE1_BITS(s)
