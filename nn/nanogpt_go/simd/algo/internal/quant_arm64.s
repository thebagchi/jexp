//go:build arm64 && !purego

// The NEON kernels of quant_arm64.go: dot4 with 4 rows of a quantized matrix (quant.go).
// The weights of a block become float32 (the widen variants: SSHLL, SCVTF; the TBL variants
// at the end of the file: TBL, SCVTF with fraction bits); the block sum of each row is
// multiplied with the scale of the block and added to the row sum.
//
// The registers: R0 the arguments (QDotArgs), R1 R8 R9 R10 q of rows 0..3, R2 the bytes of
// a row of q, R3 R11 R12 R13 the scales of rows 0..3, R4 the bytes of a row of scales,
// R5 x, R6 the blocks, R7 sums. V24..V27 are the sums of the 4 rows.

#include "textflag.h"
#include "go_asm.h"
#include "lanes_arm64.h"

// The bit masks of the 8 values of one byte of Q1: bits 0..3 in V30, bits 4..7 in V31.
DATA q1bitsarm<>+0(SB)/4, $1
DATA q1bitsarm<>+4(SB)/4, $2
DATA q1bitsarm<>+8(SB)/4, $4
DATA q1bitsarm<>+12(SB)/4, $8
DATA q1bitsarm<>+16(SB)/4, $16
DATA q1bitsarm<>+20(SB)/4, $32
DATA q1bitsarm<>+24(SB)/4, $64
DATA q1bitsarm<>+28(SB)/4, $128
GLOBL q1bitsarm<>(SB), RODATA|NOPTR, $32

// QSTART reads the arguments, sets the row pointers and sets the row sums to zero; R6
// gets len(x) / block.
#define QSTART(BLOCKSHIFT)                \
        MOVD    a+0(FP), R0               \
        MOVD    QDotArgs_q(R0), R1        \
        MOVD    QDotArgs_rowBytes(R0), R2 \
        MOVD    QDotArgs_scales(R0), R3   \
        MOVD    QDotArgs_x(R0), R5        \
        MOVD    QDotArgs_x+8(R0), R6      \
        MOVD    QDotArgs_sums(R0), R7     \
        LSR     $(BLOCKSHIFT), R6, R6     \
        ADD     R2, R1, R8                \
        ADD     R2, R8, R9                \
        ADD     R2, R9, R10               \
        LSL     $2, R6, R4                \
        ADD     R4, R3, R11               \
        ADD     R4, R11, R12              \
        ADD     R4, R12, R13              \
        F_ZERO(V24)                       \
        F_ZERO(V25)                       \
        F_ZERO(V26)                       \
        F_ZERO(V27)

// QEND adds the 4 lanes of each row sum and writes the 4 sums.
#define QEND                           \
        NEON_VPADDQ_F32(V28, V24, V25) \
        NEON_VPADDQ_F32(V29, V26, V27) \
        NEON_VPADDQ_F32(V28, V28, V29) \
        VST1    [V28.S4], (R7)

// QQUAD adds 8 int16 values of H times x in XA (the low 4) and XB (the high 4) to V28 and
// V29.
#define QQUAD(H, XA, XB)             \
        NEON_VMOVL_S16(V22, H)       \
        NEON_VMOVL_HIGH_S16(V23, H)  \
        NEON_VCVTQ_F32_S32(V22, V22) \
        NEON_VCVTQ_F32_S32(V23, V23) \
        F_FMA(V28, V22, XA)          \
        F_FMA(V29, V23, XB)

// QBLOCK is one block of 32 int8 values of a row, V16 (values 0..15) and V17 (values
// 16..31), times x in V0..V7: ACC += the scale at SPTR times the block sum; SPTR += 4.
#define QBLOCK(SPTR, ACC)            \
        NEON_VMOVL_S8(V18, V16)      \
        NEON_VMOVL_HIGH_S8(V19, V16) \
        NEON_VMOVL_S8(V20, V17)      \
        NEON_VMOVL_HIGH_S8(V21, V17) \
        F_ZERO(V28)                  \
        F_ZERO(V29)                  \
        QQUAD(V18, V0, V1)           \
        QQUAD(V19, V2, V3)           \
        QQUAD(V20, V4, V5)           \
        QQUAD(V21, V6, V7)           \
        F_ADD(V28, V28, V29)         \
        F_UNIFORM(V30, SPTR)         \
        F_FMA(ACC, V28, V30)

// Q4SPLIT makes the 32 int8 values of a Q4 block from its 16 bytes in V16: the low 4 bits
// (values 0..15) to V16, the high 4 bits (values 16..31) to V17, minus 8. V31 has 15 in
// each byte, V9 has 8.
#define Q4SPLIT                      \
        NEON_VSHRQ_N_U8(V17, V16, 4) \
        NEON_VANDQ_U8(V16, V16, V31) \
        NEON_VSUBQ_S8(V16, V16, V9)  \
        NEON_VSUBQ_S8(V17, V17, V9)

// Q1BYTE adds the x values (V0, V1) of the bits of the byte at Q that are 1 to POSA and
// POSB; Q += 1.
#define Q1BYTE(Q, POSA, POSB)         \
        VLD1R.P 1(Q), [V16.B16]       \
        NEON_VTSTQ_U32(V17, V16, V30) \
        NEON_VTSTQ_U32(V18, V16, V31) \
        NEON_VANDQ_U8(V17, V17, V0)   \
        NEON_VANDQ_U8(V18, V18, V1)   \
        F_ADD(POSA, POSA, V17)        \
        F_ADD(POSB, POSB, V18)

// Q1ROW adds the block of a row to its sum: d * (2*pos - sum), pos = POSA + POSB, the sum
// of x in V4; SPTR += 4.
#define Q1ROW(POSA, POSB, SPTR, ACC) \
        F_ADD(POSA, POSA, POSB)      \
        F_ADD(POSA, POSA, POSA)      \
        F_SUB(POSA, POSA, V4)        \
        F_UNIFORM(V5, SPTR)          \
        F_FMA(ACC, POSA, V5)

// func Dot4Q8WidenNEONAsm(a *QDotArgs)
TEXT ·Dot4Q8WidenNEONAsm(SB), NOSPLIT, $0-8
        QSTART(5)

q8loop:
        VLD1.P  64(R5), [V0.S4, V1.S4, V2.S4, V3.S4]
        VLD1.P  64(R5), [V4.S4, V5.S4, V6.S4, V7.S4]
        VLD1.P  32(R1), [V16.B16, V17.B16]
        QBLOCK(R3, V24)
        VLD1.P  32(R8), [V16.B16, V17.B16]
        QBLOCK(R11, V25)
        VLD1.P  32(R9), [V16.B16, V17.B16]
        QBLOCK(R12, V26)
        VLD1.P  32(R10), [V16.B16, V17.B16]
        QBLOCK(R13, V27)
        SUBS    $1, R6, R6
        BNE     q8loop

        QEND
        RET

// func Dot4Q4WidenNEONAsm(a *QDotArgs)
TEXT ·Dot4Q4WidenNEONAsm(SB), NOSPLIT, $0-8
        QSTART(5)
        MOVD    $15, R14
        NEON_VDUPQ_N_U8(V31, R14)
        MOVD    $8, R14
        NEON_VDUPQ_N_U8(V9, R14)

q4loop:
        VLD1.P  64(R5), [V0.S4, V1.S4, V2.S4, V3.S4]
        VLD1.P  64(R5), [V4.S4, V5.S4, V6.S4, V7.S4]
        VLD1.P  16(R1), [V16.B16]
        Q4SPLIT
        QBLOCK(R3, V24)
        VLD1.P  16(R8), [V16.B16]
        Q4SPLIT
        QBLOCK(R11, V25)
        VLD1.P  16(R9), [V16.B16]
        Q4SPLIT
        QBLOCK(R12, V26)
        VLD1.P  16(R10), [V16.B16]
        Q4SPLIT
        QBLOCK(R13, V27)
        SUBS    $1, R6, R6
        BNE     q4loop

        QEND
        RET

// func Dot4Q1NEONAsm(a *QDotArgs)
// For each block: V2 + V3 the sum of x, V8..V15 the sums of x where the bit is 1 (2 for
// each row); then the row sum gets d * (2*pos - sum).
TEXT ·Dot4Q1NEONAsm(SB), NOSPLIT, $0-8
        QSTART(7)
        MOVD    $q1bitsarm<>(SB), R14
        VLD1    (R14), [V30.S4, V31.S4]

q1block:
        F_ZERO(V2)
        F_ZERO(V3)
        F_ZERO(V8)
        F_ZERO(V9)
        F_ZERO(V10)
        F_ZERO(V11)
        F_ZERO(V12)
        F_ZERO(V13)
        F_ZERO(V14)
        F_ZERO(V15)
        MOVD    $16, R15

q1byte:
        VLD1.P  32(R5), [V0.S4, V1.S4]
        F_ADD(V2, V2, V0)
        F_ADD(V3, V3, V1)
        Q1BYTE(R1, V8, V9)
        Q1BYTE(R8, V10, V11)
        Q1BYTE(R9, V12, V13)
        Q1BYTE(R10, V14, V15)
        SUBS    $1, R15, R15
        BNE     q1byte

        F_ADD(V4, V2, V3)
        Q1ROW(V8, V9, R3, V24)
        Q1ROW(V10, V11, R11, V25)
        Q1ROW(V12, V13, R12, V26)
        Q1ROW(V14, V15, R13, V27)
        SUBS    $1, R6, R6
        BNE     q1block

        QEND
        RET

// The integer kernels (qvector.go): x is Q8 blocks of int8 values (xq) with one scale for
// each block (xs). SDOT adds 4 products of int8 values into each int32 lane, thus 2 SDOT
// give the products of a block of 32 values in 4 lanes. Each row has its own registers,
// and the loads of the 4 rows come first: with one set of registers for all rows, the
// kernel needed 2.2 times the time on the Jetson Orin Nano. In the Q8 and Q4 kernels, ADDP
// puts the 4 int32 sums of the rows into the 4 lanes of one register, thus one SCVTF, one
// FMUL and one FMLA do the 4 rows (Q8: 18 vector operations for each block in place of
// 24).
//
// The registers: as QSTART, but R5 is xq and R14 xs. V0 V1 the 32 int8 values of x, V2
// d_x in all lanes, V4..V11 the 32 int8 values of rows 0..3 (two registers each),
// V12..V15 the int32 sums of rows 0..3, V20 the scales of the 4 rows (lanes), V24 the row
// sums (lanes).

// QINTSTART is QSTART for the integer kernels: R5 gets xq, R14 xs, R6 the number of
// blocks of a row, len(xq) >> SHIFT (5 for blocks of 32 values, 7 for 128).
#define QINTSTART(SHIFT)                  \
        MOVD    a+0(FP), R0               \
        MOVD    QDotArgs_q(R0), R1        \
        MOVD    QDotArgs_rowBytes(R0), R2 \
        MOVD    QDotArgs_scales(R0), R3   \
        MOVD    QDotArgs_xq(R0), R5       \
        MOVD    QDotArgs_xq+8(R0), R6     \
        MOVD    QDotArgs_xs(R0), R14      \
        MOVD    QDotArgs_sums(R0), R7     \
        LSR     $SHIFT, R6, R6            \
        ADD     R2, R1, R8                \
        ADD     R2, R8, R9                \
        ADD     R2, R9, R10               \
        LSL     $2, R6, R4                \
        ADD     R4, R3, R11               \
        ADD     R4, R11, R12              \
        ADD     R4, R12, R13              \
        F_ZERO(V24)                       \
        F_ZERO(V25)                       \
        F_ZERO(V26)                       \
        F_ZERO(V27)

// QINTX loads the 32 int8 values of a block of x into V0 V1 and its scale into V2.
#define QINTX                            \
        VLD1.P  32(R5), [V0.B16, V1.B16] \
        F_UNIFORM(V2, R14)

// Q4INTSPLIT makes the 32 int8 values of a Q4 block from its 16 bytes in LO: the low 4
// bits (values 0..15) to LO, the high 4 bits (values 16..31) to HI, minus 8. V30 has 15
// in each byte, V31 has 8.
#define Q4INTSPLIT(LO, HI)         \
        NEON_VSHRQ_N_U8(HI, LO, 4) \
        NEON_VANDQ_U8(LO, LO, V30) \
        NEON_VSUBQ_S8(LO, LO, V31) \
        NEON_VSUBQ_S8(HI, HI, V31)

// QINTSCALES loads the scales of the block of the 4 rows into the lanes of V20. A lane load
// waits for the value of the register before; FMOVS of lane 0 sets all of V20, thus the
// lane loads of a block do not wait for the block before.
#define QINTSCALES               \
        FMOVS.P 4(R3), F20       \
        VLD1.P  4(R11), V20.S[1] \
        VLD1.P  4(R12), V20.S[2] \
        VLD1.P  4(R13), V20.S[3]

// QINTLANES puts the int32 sums of the 4 rows (V12..V15) into the 4 lanes of V12 (ADDP),
// and adds them times the scales (V20) times d_x (V2) to the row sums in the lanes of V24.
#define QINTLANES                      \
        NEON_VPADDQ_S32(V12, V12, V13) \
        NEON_VPADDQ_S32(V14, V14, V15) \
        NEON_VPADDQ_S32(V12, V12, V14) \
        NEON_VCVTQ_F32_S32(V12, V12)   \
        F_MUL(V20, V20, V2)            \
        F_FMA(V24, V12, V20)

// QINTROW sets the int32 sum S (number SN) to the products of the row values (register
// numbers A and B) with x. VMOVI sets S to zero without a read of S: EOR S, S, S waits for
// the last SDOT of the block before (Q8: 228.9 -> 194.5 us in BenchmarkDot4Q on the Jetson
// Orin Nano).
#define QINTROW(A, B, S, SN)        \
        VMOVI   $0, S.B16           \
        DOTPROD_VDOTQ_S32(SN, A, 0) \
        DOTPROD_VDOTQ_S32(SN, B, 1)

// The Q8 integer kernel: as the Q4 kernel below, the sums of the 4 rows go into the 4
// lanes (QINTLANES) before SCVTF, FMUL and FMLA; V24 has the 4 row sums in its lanes.
//
// func Dot4IntQ8NEONAsm(a *QDotArgs)
TEXT ·Dot4IntQ8NEONAsm(SB), NOSPLIT, $0-8
        QINTSTART(5)

i8loop:
        QINTX
        VLD1.P  32(R1), [V4.B16, V5.B16]
        VLD1.P  32(R8), [V6.B16, V7.B16]
        VLD1.P  32(R9), [V8.B16, V9.B16]
        VLD1.P  32(R10), [V10.B16, V11.B16]
        QINTSCALES
        QINTROW(4, 5, V12, 12)
        QINTROW(6, 7, V13, 13)
        QINTROW(8, 9, V14, 14)
        QINTROW(10, 11, V15, 15)
        QINTLANES
        SUBS    $1, R6, R6
        BNE     i8loop

        VST1    [V24.S4], (R7)
        RET

// The Q4 integer kernel uses the 4-bit values 0..15 without the subtraction of 8: the
// products of x with the values -8..7 are the products with 0..15 plus -8 times the sum of
// x of the block. C (V16) is that sum (SDOT of x with -8 in each byte of V3), and the int32
// sum of each row starts at C. ADDP puts the sums of the 4 rows into the 4 lanes of V12,
// thus one SCVTF, one FMUL (the 4 scales in the lanes of V20, times d_x) and one FMLA do the
// 4 rows; V24 has the 4 row sums in its lanes. V30 has 15 in each byte.

// Q4NIBBLES sets LO to the low 4 bits (values 0..15 of the block) and HI to the high 4
// bits (values 16..31) of the 16 bytes in LO.
#define Q4NIBBLES(LO, HI)          \
        NEON_VSHRQ_N_U8(HI, LO, 4) \
        NEON_VANDQ_U8(LO, LO, V30)

// Q4INTROW sets the int32 sum S (number SN) to C plus the products of the row values
// (register numbers A and B) with x.
#define Q4INTROW(A, B, S, SN)       \
        NEON_VORRQ_S32(S, V16, V16) \
        DOTPROD_VDOTQ_S32(SN, A, 0) \
        DOTPROD_VDOTQ_S32(SN, B, 1)

// func Dot4IntQ4NEONAsm(a *QDotArgs)
TEXT ·Dot4IntQ4NEONAsm(SB), NOSPLIT, $0-8
        QINTSTART(5)
        MOVD    $15, R15
        NEON_VDUPQ_N_U8(V30, R15)
        MOVD    $248, R15
        NEON_VDUPQ_N_U8(V3, R15)

i4loop:
        QINTX
        VLD1.P  16(R1), [V4.B16]
        VLD1.P  16(R8), [V6.B16]
        VLD1.P  16(R9), [V8.B16]
        VLD1.P  16(R10), [V10.B16]
        QINTSCALES
        VMOVI   $0, V16.B16
        DOTPROD_VDOTQ_S32(16, 0, 3)
        DOTPROD_VDOTQ_S32(16, 1, 3)
        Q4NIBBLES(V4, V5)
        Q4NIBBLES(V6, V7)
        Q4NIBBLES(V8, V9)
        Q4NIBBLES(V10, V11)
        Q4INTROW(4, 5, V12, 12)
        Q4INTROW(6, 7, V13, 13)
        Q4INTROW(8, 9, V14, 14)
        Q4INTROW(10, 11, V15, 15)
        QINTLANES
        SUBS    $1, R6, R6
        BNE     i4loop

        VST1    [V24.S4], (R7)
        RET

// The packed Q4 integer kernel (QMatrix.PackInt): a block of the 4 rows is 64 bytes in
// V4..V7, part k (V4+k) has 4 bytes of each row. b << 4 (V8..V11) and b & 0xf0 (V4..V7)
// are the values of the low and the high 4 bits times 16; SDOT by lane k of x (V0 for the
// low values 0..15, V1 for the high values 16..31) adds them for the 4 rows into the 4
// lanes of V12 and V13. The 4 scales (divided by 16) are one load into V20: no lane
// loads. VMOVI sets V12 and V13 to zero: EOR V12, V12, V12 waits for the value of the block
// before, a chain of ~20 cycles for each block on the Jetson Orin Nano (15 with VMOVI).
// V30 has 0xf0 in each byte.
//
// func Dot4IntQ4PackedNEONAsm(a *QDotArgs)
TEXT ·Dot4IntQ4PackedNEONAsm(SB), NOSPLIT, $0-8
        MOVD    a+0(FP), R0
        MOVD    QDotArgs_q(R0), R1
        MOVD    QDotArgs_scales(R0), R3
        MOVD    QDotArgs_xq(R0), R5
        MOVD    QDotArgs_xq+8(R0), R6
        MOVD    QDotArgs_xs(R0), R14
        MOVD    QDotArgs_sums(R0), R7
        LSR     $5, R6, R6
        MOVD    $240, R15
        NEON_VDUPQ_N_U8(V30, R15)
        F_ZERO(V24)

p4loop:
        QINTX
        VLD1.P  64(R1), [V4.B16, V5.B16, V6.B16, V7.B16]
        VLD1.P  16(R3), [V20.S4]
        VMOVI   $0, V12.B16
        VMOVI   $0, V13.B16
        NEON_VSHLQ_N_U8(V8, V4, 4)
        NEON_VANDQ_U8(V4, V4, V30)
        NEON_VSHLQ_N_U8(V9, V5, 4)
        NEON_VANDQ_U8(V5, V5, V30)
        NEON_VSHLQ_N_U8(V10, V6, 4)
        NEON_VANDQ_U8(V6, V6, V30)
        NEON_VSHLQ_N_U8(V11, V7, 4)
        NEON_VANDQ_U8(V7, V7, V30)
        DOTPROD_VDOTQ_LANEQ_S32(12, 8, 0, 0)
        DOTPROD_VDOTQ_LANEQ_S32(13, 4, 1, 0)
        DOTPROD_VDOTQ_LANEQ_S32(12, 9, 0, 1)
        DOTPROD_VDOTQ_LANEQ_S32(13, 5, 1, 1)
        DOTPROD_VDOTQ_LANEQ_S32(12, 10, 0, 2)
        DOTPROD_VDOTQ_LANEQ_S32(13, 6, 1, 2)
        DOTPROD_VDOTQ_LANEQ_S32(12, 11, 0, 3)
        DOTPROD_VDOTQ_LANEQ_S32(13, 7, 1, 3)
        NEON_VADDQ_S32(V12, V12, V13)
        NEON_VCVTQ_F32_S32(V12, V12)
        F_MUL(V20, V20, V2)
        F_FMA(V24, V12, V20)
        SUBS    $1, R6, R6
        BNE     p4loop

        VST1    [V24.S4], (R7)
        RET

// The packed Q8 integer kernel (QMatrix.PackInt): a block of the 4 rows is 128 bytes in
// V4..V11, part k (V4+k) has 4 bytes of each row. SDOT by lane k of x (V0 for parts 0..3,
// V1 lane k-4 for parts 4..7) adds them for the 4 rows into the 4 lanes of V12 and V13.
// The 4 scales are one load into V20.
//
// func Dot4IntQ8PackedNEONAsm(a *QDotArgs)
TEXT ·Dot4IntQ8PackedNEONAsm(SB), NOSPLIT, $0-8
        MOVD    a+0(FP), R0
        MOVD    QDotArgs_q(R0), R1
        MOVD    QDotArgs_scales(R0), R3
        MOVD    QDotArgs_xq(R0), R5
        MOVD    QDotArgs_xq+8(R0), R6
        MOVD    QDotArgs_xs(R0), R14
        MOVD    QDotArgs_sums(R0), R7
        LSR     $5, R6, R6
        F_ZERO(V24)

p8loop:
        QINTX
        VLD1.P  64(R1), [V4.B16, V5.B16, V6.B16, V7.B16]
        VLD1.P  64(R1), [V8.B16, V9.B16, V10.B16, V11.B16]
        VLD1.P  16(R3), [V20.S4]
        VMOVI   $0, V12.B16
        VMOVI   $0, V13.B16
        DOTPROD_VDOTQ_LANEQ_S32(12, 4, 0, 0)
        DOTPROD_VDOTQ_LANEQ_S32(13, 5, 0, 1)
        DOTPROD_VDOTQ_LANEQ_S32(12, 6, 0, 2)
        DOTPROD_VDOTQ_LANEQ_S32(13, 7, 0, 3)
        DOTPROD_VDOTQ_LANEQ_S32(12, 8, 1, 0)
        DOTPROD_VDOTQ_LANEQ_S32(13, 9, 1, 1)
        DOTPROD_VDOTQ_LANEQ_S32(12, 10, 1, 2)
        DOTPROD_VDOTQ_LANEQ_S32(13, 11, 1, 3)
        NEON_VADDQ_S32(V12, V12, V13)
        NEON_VCVTQ_F32_S32(V12, V12)
        F_MUL(V20, V20, V2)
        F_FMA(V24, V12, V20)
        SUBS    $1, R6, R6
        BNE     p8loop

        VST1    [V24.S4], (R7)
        RET

// The Q1 integer kernel: a block of 128 values has 16 bytes of sign bits and one d_w; x
// has a scale for each 32 values, thus a block is 4 parts of 32 values (Q1INTPART). In a
// part, TBL copies each of the 4 sign bytes into 8 bytes, and CMTST keeps bit k of byte k:
// the mask is -1 if the bit is 1 (sign +1), else 0 (sign -1). SDOT of the mask with x gives
// M = -P, P the sum of the values of x with sign +1; with C the sum of the 32 values of x
// (QVector.sums), the products with the signs are P - (C - P) = -(2M + C). ADDP puts the
// sums of the 4 rows into the 4 lanes of V12, thus 2 ADD, one SCVTF, one FMUL and one FMLS
// do the 4 rows. On the Jetson Orin Nano, BenchmarkDot4Q Q1_0int: 336 us with ORN (+1 or
// -1 in each byte) and 4 FMLA for each part, 278 us with ADDP, 248 us without ORN.
//
// The registers: as the integer kernels, but V4..V7 the 16 sign bytes of rows 0..3, V8 V10
// V16 V18 the masks of a row, V20 the d_w of the 4 rows (lanes, QINTSCALES once for each
// block), V21 V20 times d_x, V22 C in each lane, R15 the pointer to C, V3 and V28 the TBL
// indices of values 0..15 and 16..31 of the part (bytes 0 1 and 2 3, +4 for each part),
// V29 4 in each byte, V9 15 in each byte, V31 the bits 1, 2, 4, ... 128.

// Q1INTMASK sets M to -1 (bit 1) or 0 (bit 0) for the 16 values of the sign bytes in W at
// the indices IDX.
#define Q1INTMASK(M, W, IDX)       \
        NEON_VQTBL1Q_U8(M, W, IDX) \
        NEON_VTSTQ_U8(M, M, V31)

// Q1INTROW sets the int32 sum S (number SN) to the products of the masks of a row (sign
// bytes in W, masks to M, number MN) with x.
#define Q1INTROW(W, M, MN, S, SN)    \
        F_ZERO(S)                    \
        Q1INTMASK(M, W, V3)          \
        DOTPROD_VDOTQ_S32(SN, 0, MN) \
        Q1INTMASK(M, W, V28)         \
        DOTPROD_VDOTQ_S32(SN, 1, MN)

// Q1INTADD puts the int32 sums M of the 4 rows (V12..V15) into the 4 lanes of V12 (ADDP),
// and subtracts 2M + C times d_w (V20) times d_x (V2) from the row sums in the lanes of
// V24.
#define Q1INTADD                       \
        NEON_VPADDQ_S32(V12, V12, V13) \
        NEON_VPADDQ_S32(V14, V14, V15) \
        NEON_VPADDQ_S32(V12, V12, V14) \
        NEON_VADDQ_S32(V12, V12, V12)  \
        NEON_VADDQ_S32(V12, V12, V22)  \
        NEON_VCVTQ_F32_S32(V12, V12)   \
        F_MUL(V21, V20, V2)            \
        F_FMS(V24, V12, V21)

// Q1INTPART does one part of 32 values of the 4 rows and moves the indices to the next part.
#define Q1INTPART                      \
        QINTX                          \
        VLD1R.P 4(R15), [V22.S4]       \
        Q1INTROW(V4, V8, 8, V12, 12)   \
        Q1INTROW(V5, V10, 10, V13, 13) \
        Q1INTROW(V6, V16, 16, V14, 14) \
        Q1INTROW(V7, V18, 18, V15, 15) \
        Q1INTADD                       \
        NEON_VADDQ_U8(V3, V3, V29)     \
        NEON_VADDQ_U8(V28, V28, V29)

// func Dot4IntQ1NEONAsm(a *QDotArgs)
TEXT ·Dot4IntQ1NEONAsm(SB), NOSPLIT, $0-8
        QINTSTART(7)
        MOVD    $4, R15
        NEON_VDUPQ_N_U8(V29, R15)
        MOVD    $15, R15
        NEON_VDUPQ_N_U8(V9, R15)
        MOVD    $0x8040201008040201, R15
        VDUP    R15, V31.D2
        F_ZERO(V3)
        MOVD    $0x0101010101010101, R15
        VMOV    R15, V3.D[1]
        MOVD    $0x0202020202020202, R15
        VMOV    R15, V28.D[0]
        MOVD    $0x0303030303030303, R15
        VMOV    R15, V28.D[1]
        MOVD    QDotArgs_xsums(R0), R15

i1loop:
        VLD1.P  16(R1), [V4.B16]
        VLD1.P  16(R8), [V5.B16]
        VLD1.P  16(R9), [V6.B16]
        VLD1.P  16(R10), [V7.B16]
        QINTSCALES
        Q1INTPART
        Q1INTPART
        Q1INTPART
        Q1INTPART
        NEON_VANDQ_U8(V3, V3, V9)
        NEON_VANDQ_U8(V28, V28, V9)
        SUBS    $1, R6, R6
        BNE     i1loop

        VST1    [V24.S4], (R7)
        RET

// The Q1 integer kernel of the rows of the KV cache (QRows, Kernels.DotRowsQ): as
// Dot4IntQ1NEONAsm, but a block is 64 values (8 sign bytes of each row, one scale), thus 2
// parts, and V9 has 7 in each byte: the TBL indices go back to bytes 0..3 after a block.
//
// func Dot4RowsQ1NEONAsm(a *QDotArgs)
TEXT ·Dot4RowsQ1NEONAsm(SB), NOSPLIT, $0-8
        QINTSTART(6)
        MOVD    $4, R15
        NEON_VDUPQ_N_U8(V29, R15)
        MOVD    $7, R15
        NEON_VDUPQ_N_U8(V9, R15)
        MOVD    $0x8040201008040201, R15
        VDUP    R15, V31.D2
        F_ZERO(V3)
        MOVD    $0x0101010101010101, R15
        VMOV    R15, V3.D[1]
        MOVD    $0x0202020202020202, R15
        VMOV    R15, V28.D[0]
        MOVD    $0x0303030303030303, R15
        VMOV    R15, V28.D[1]
        MOVD    QDotArgs_xsums(R0), R15

r1loop:
        VLD1.P  8(R1), [V4.B8]
        VLD1.P  8(R8), [V5.B8]
        VLD1.P  8(R9), [V6.B8]
        VLD1.P  8(R10), [V7.B8]
        QINTSCALES
        Q1INTPART
        Q1INTPART
        NEON_VANDQ_U8(V3, V3, V9)
        NEON_VANDQ_U8(V28, V28, V9)
        SUBS    $1, R6, R6
        BNE     r1loop

        VST1    [V24.S4], (R7)
        RET

// The Q8 and Q4 decode kernels (QMatrix.DecodeRow): y = d * the values of len(scales)
// blocks of q. DEC16 widens 16 int8 values to int32, changes them into float32, multiplies
// them by d and stores them; the Q4 kernel first makes the int8 values (Q4INTSPLIT). The
// results are the same as the Go decoders. The steps of decode.h (4 bytes a step) are
// slower here: Q8 +3 %, Q4 +10 % on the Jetson Orin Nano. The Q1 kernel is in
// decode_arm64.s, with the steps of decode.h.
//
// The registers: R0 y, R1 q, R2 scales, R3 the blocks left; V2 d in all lanes; DEC16A
// uses V16..V21, DEC16B V22..V27, so that two DEC16 do not wait for each other.

// DEC16 writes the 16 int8 values in S times d (V2) to y as float32, with the int16
// values in H0 H1 and the float32 values in F0..F3; R0 += 64.
#define DEC16(S, H0, H1, F0, F1, F2, F3)             \
        NEON_VMOVL_S8(H0, S)                         \
        NEON_VMOVL_HIGH_S8(H1, S)                    \
        NEON_VMOVL_S16(F0, H0)                       \
        NEON_VMOVL_HIGH_S16(F1, H0)                  \
        NEON_VMOVL_S16(F2, H1)                       \
        NEON_VMOVL_HIGH_S16(F3, H1)                  \
        NEON_VCVTQ_F32_S32(F0, F0)                   \
        NEON_VCVTQ_F32_S32(F1, F1)                   \
        NEON_VCVTQ_F32_S32(F2, F2)                   \
        NEON_VCVTQ_F32_S32(F3, F3)                   \
        F_MUL(F0, F0, V2)                            \
        F_MUL(F1, F1, V2)                            \
        F_MUL(F2, F2, V2)                            \
        F_MUL(F3, F3, V2)                            \
        VST1.P  [F0.S4, F1.S4, F2.S4, F3.S4], 64(R0)

// DEC16A and DEC16B are DEC16 with two sets of registers.
#define DEC16A(S) DEC16(S, V20, V21, V16, V17, V18, V19)
#define DEC16B(S) DEC16(S, V26, V27, V22, V23, V24, V25)

// func DecodeQ8WidenNEONAsm(y []float32, q []byte, scales []float32)
TEXT ·DecodeQ8WidenNEONAsm(SB), NOSPLIT, $0-72
        MOVD    y+0(FP), R0
        MOVD    q+24(FP), R1
        MOVD    scales+48(FP), R2
        MOVD    scales_len+56(FP), R3

d8loop:
        F_UNIFORM(V2, R2)
        VLD1.P  32(R1), [V0.B16, V1.B16]
        DEC16A(V0)
        DEC16B(V1)
        SUBS    $1, R3, R3
        BNE     d8loop
        RET

// func DecodeQ4WidenNEONAsm(y []float32, q []byte, scales []float32)
TEXT ·DecodeQ4WidenNEONAsm(SB), NOSPLIT, $0-72
        MOVD    y+0(FP), R0
        MOVD    q+24(FP), R1
        MOVD    scales+48(FP), R2
        MOVD    scales_len+56(FP), R3
        MOVD    $15, R4
        NEON_VDUPQ_N_U8(V30, R4)
        MOVD    $8, R4
        NEON_VDUPQ_N_U8(V31, R4)

d4loop:
        F_UNIFORM(V2, R2)
        VLD1.P  16(R1), [V0.B16]
        Q4INTSPLIT(V0, V1)
        DEC16A(V0)
        DEC16B(V1)
        SUBS    $1, R3, R3
        BNE     d4loop
        RET

// The TBL variants of the float dot4 and decode kernels of Q8 and Q4. TBL puts each int8
// value into the top byte of an int32 lane (the other bytes 0: index 0xff), and SCVTF with
// 24 fraction bits gives the value as float32: 4 TBL in place of 6 SSHLL for 16 values.
// For Q4, XOR 0x88 makes each 4-bit value v + 8 into v with the sign bit 3; SHL 4 (the low
// 4 bits) and AND 0xf0 (the high 4 bits) give 16 v as int8, thus TBL and SCVTF with 28
// fraction bits give v: no subtraction of 8. The float32 values are the same as those of
// the widen variants, and the products and sums are in the same order: the same bits.
//
// The registers: as the widen variants; V12..V15 the TBL indices of lanes 0..3, 4..7,
// 8..11 and 12..15 (qtblarm<>); Q4: V9 0x88 and V31 0xf0 in each byte.

// The TBL indices: lane j of index register g takes byte 4g + j into its top byte.
DATA qtblarm<>+0(SB)/8, $0x01ffffff00ffffff
DATA qtblarm<>+8(SB)/8, $0x03ffffff02ffffff
DATA qtblarm<>+16(SB)/8, $0x05ffffff04ffffff
DATA qtblarm<>+24(SB)/8, $0x07ffffff06ffffff
DATA qtblarm<>+32(SB)/8, $0x09ffffff08ffffff
DATA qtblarm<>+40(SB)/8, $0x0bffffff0affffff
DATA qtblarm<>+48(SB)/8, $0x0dffffff0cffffff
DATA qtblarm<>+56(SB)/8, $0x0fffffff0effffff
GLOBL qtblarm<>(SB), RODATA|NOPTR, $64

// QTBLIDX loads the TBL indices into V12..V15.
#define QTBLIDX                                             \
        MOVD    $qtblarm<>(SB), R15                         \
        VLD1    (R15), [V12.B16, V13.B16, V14.B16, V15.B16]

// QTBL4 sets F0..F3 (numbers N0..N3) to the 16 int8 values of S (the top byte of each
// lane, QTBLIDX) as float32, with FB fraction bits: 24, or 28 for 16 v.
#define QTBL4(S, F0, F1, F2, F3, N0, N1, N2, N3, FB) \
        NEON_VQTBL1Q_S8(F0, S, V12)                  \
        NEON_VQTBL1Q_S8(F1, S, V13)                  \
        NEON_VQTBL1Q_S8(F2, S, V14)                  \
        NEON_VQTBL1Q_S8(F3, S, V15)                  \
        NEON_VCVTQ_N_F32_S32(N0, N0, FB)             \
        NEON_VCVTQ_N_F32_S32(N1, N1, FB)             \
        NEON_VCVTQ_N_F32_S32(N2, N2, FB)             \
        NEON_VCVTQ_N_F32_S32(N3, N3, FB)

// QBLOCKT is QBLOCK with TBL: the block in V16 (values 0..15) and V17 (values 16..31),
// FB the fraction bits.
#define QBLOCKT(SPTR, ACC, FB)                             \
        F_ZERO(V28)                                        \
        F_ZERO(V29)                                        \
        QTBL4(V16, V18, V19, V20, V21, 18, 19, 20, 21, FB) \
        F_FMA(V28, V18, V0)                                \
        F_FMA(V29, V19, V1)                                \
        F_FMA(V28, V20, V2)                                \
        F_FMA(V29, V21, V3)                                \
        QTBL4(V17, V18, V19, V20, V21, 18, 19, 20, 21, FB) \
        F_FMA(V28, V18, V4)                                \
        F_FMA(V29, V19, V5)                                \
        F_FMA(V28, V20, V6)                                \
        F_FMA(V29, V21, V7)                                \
        F_ADD(V28, V28, V29)                               \
        F_UNIFORM(V30, SPTR)                               \
        F_FMA(ACC, V28, V30)

// Q4T splits the 16 bytes of a Q4 block in LO: 16 v of the low 4 bits to LO, of the high
// 4 bits to HI (V9 0x88, V31 0xf0).
#define Q4T(LO, HI)                \
        NEON_VEORQ_U8(LO, LO, V9)  \
        NEON_VANDQ_U8(HI, LO, V31) \
        NEON_VSHLQ_N_U8(LO, LO, 4)

// Q4TCONST sets V9 to 0x88 and V31 to 0xf0 in each byte.
#define Q4TCONST                  \
        MOVD    $0x88, R14        \
        NEON_VDUPQ_N_U8(V9, R14)  \
        MOVD    $0xf0, R14        \
        NEON_VDUPQ_N_U8(V31, R14)

// func Dot4Q8TBLNEONAsm(a *QDotArgs)
TEXT ·Dot4Q8TBLNEONAsm(SB), NOSPLIT, $0-8
        QSTART(5)
        QTBLIDX

q8tloop:
        VLD1.P  64(R5), [V0.S4, V1.S4, V2.S4, V3.S4]
        VLD1.P  64(R5), [V4.S4, V5.S4, V6.S4, V7.S4]
        VLD1.P  32(R1), [V16.B16, V17.B16]
        QBLOCKT(R3, V24, 24)
        VLD1.P  32(R8), [V16.B16, V17.B16]
        QBLOCKT(R11, V25, 24)
        VLD1.P  32(R9), [V16.B16, V17.B16]
        QBLOCKT(R12, V26, 24)
        VLD1.P  32(R10), [V16.B16, V17.B16]
        QBLOCKT(R13, V27, 24)
        SUBS    $1, R6, R6
        BNE     q8tloop

        QEND
        RET

// func Dot4Q4TBLNEONAsm(a *QDotArgs)
TEXT ·Dot4Q4TBLNEONAsm(SB), NOSPLIT, $0-8
        QSTART(5)
        QTBLIDX
        Q4TCONST

q4tloop:
        VLD1.P  64(R5), [V0.S4, V1.S4, V2.S4, V3.S4]
        VLD1.P  64(R5), [V4.S4, V5.S4, V6.S4, V7.S4]
        VLD1.P  16(R1), [V16.B16]
        Q4T(V16, V17)
        QBLOCKT(R3, V24, 28)
        VLD1.P  16(R8), [V16.B16]
        Q4T(V16, V17)
        QBLOCKT(R11, V25, 28)
        VLD1.P  16(R9), [V16.B16]
        Q4T(V16, V17)
        QBLOCKT(R12, V26, 28)
        VLD1.P  16(R10), [V16.B16]
        Q4T(V16, V17)
        QBLOCKT(R13, V27, 28)
        SUBS    $1, R6, R6
        BNE     q4tloop

        QEND
        RET

// DEC16T is DEC16 with TBL (QTBL4, FB fraction bits).
#define DEC16T(S, F0, F1, F2, F3, N0, N1, N2, N3, FB) \
        QTBL4(S, F0, F1, F2, F3, N0, N1, N2, N3, FB)  \
        F_MUL(F0, F0, V2)                             \
        F_MUL(F1, F1, V2)                             \
        F_MUL(F2, F2, V2)                             \
        F_MUL(F3, F3, V2)                             \
        VST1.P  [F0.S4, F1.S4, F2.S4, F3.S4], 64(R0)

// DEC16TA and DEC16TB are DEC16T with two sets of registers.
#define DEC16TA(S, FB) DEC16T(S, V16, V17, V18, V19, 16, 17, 18, 19, FB)
#define DEC16TB(S, FB) DEC16T(S, V22, V23, V24, V25, 22, 23, 24, 25, FB)

// func DecodeQ8TBLNEONAsm(y []float32, q []byte, scales []float32)
TEXT ·DecodeQ8TBLNEONAsm(SB), NOSPLIT, $0-72
        MOVD    y+0(FP), R0
        MOVD    q+24(FP), R1
        MOVD    scales+48(FP), R2
        MOVD    scales_len+56(FP), R3
        QTBLIDX

d8tloop:
        F_UNIFORM(V2, R2)
        VLD1.P  32(R1), [V0.B16, V1.B16]
        DEC16TA(V0, 24)
        DEC16TB(V1, 24)
        SUBS    $1, R3, R3
        BNE     d8tloop
        RET

// func DecodeQ4TBLNEONAsm(y []float32, q []byte, scales []float32)
TEXT ·DecodeQ4TBLNEONAsm(SB), NOSPLIT, $0-72
        MOVD    y+0(FP), R0
        MOVD    q+24(FP), R1
        MOVD    scales+48(FP), R2
        MOVD    scales_len+56(FP), R3
        QTBLIDX
        Q4TCONST

d4tloop:
        F_UNIFORM(V2, R2)
        VLD1.P  16(R1), [V0.B16]
        Q4T(V0, V1)
        DEC16TA(V0, 28)
        DEC16TB(V1, 28)
        SUBS    $1, R3, R3
        BNE     d4tloop
        RET
