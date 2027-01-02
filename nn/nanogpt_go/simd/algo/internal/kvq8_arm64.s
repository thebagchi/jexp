//go:build arm64 && !purego

// The neon values kernels of kvq8_arm64.go that do 64 values of a row in one step (Q8, Q4
// and Q1; the kernels with the steps of kvq8.h are in kvq_arm64.s): o += p[j] * row j
// for each j. The Go wrapper checks the bounds and gives n = len(o) as a multiple of 64:
// row j is at q + j*n bytes (Q8), q + j*n/2 bytes (Q4) or q + j*n/8 bytes (Q1), its scales
// at scales + j*n/8 bytes (Q8, Q4) or scales + j*n/16 bytes (Q1).
//
// A chunk of 64 values of o stays in V0..V15 for all rows (2 blocks of Q8 and Q4, 1 block
// of Q1). The registers: R0 o, R7 R8 R12 o + 64, 128, 192, R1 the values of row 0 of the
// chunk, R2 the values of a row, R9 the row bytes, R6 the scales of row 0 of the chunk,
// R14 the scales of a row, R13 the scale bytes of a row, R10 p, R3 the pointer to p[j],
// R11 len(p), R4 the rows left, R5 the chunks, R15 a constant. V16 p[j], V17 the factors
// p[j] * scale of the blocks of the row.
//
// The variants (AxpyVariants, BenchmarkAxpyVariants; the Jetson Orin Nano, 1024 rows of
// 64 values, us): Q8 widen 22.3, biastbl 21.2; Q4 steps 33.3 (kvq_arm64.s), split 27.6,
// bias 24.5, biastbl 21.1, tbl 27.4; Q1 steps 27.7 (kvq_arm64.s), test 21.3, bias 16.6.
// The bias variants add f * u for the unsigned values u = v + zero of a row and subtract
// zero * the sum of f of the rows (V29, V28 for Q1) at the end of a chunk: one operation
// less for each 16 values of a row.

#include "textflag.h"
#include "lanes_arm64.h"

// The bit of lane i of 32 values: 1 << i.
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

// Q64ARGS reads the arguments: R9 gets n >> shift (the row bytes), R13 n >> sshift (the
// scale bytes of a row), R5 the chunks; the kernel ends at done if there is no chunk or
// no row.
#define Q64ARGS(shift, sshift)         \
        MOVD    o_base+0(FP), R0       \
        MOVD    o_len+8(FP), R5        \
        MOVD    q_base+24(FP), R1      \
        MOVD    scales_base+48(FP), R6 \
        MOVD    p_base+72(FP), R10     \
        MOVD    p_len+80(FP), R11      \
        LSR     $(shift), R5, R9       \
        LSR     $(sshift), R5, R13     \
        LSR     $6, R5, R5             \
        CBZ     R5, done               \
        CBZ     R11, done

// Q64CHUNK loads the chunk of o and sets the pointers of row 0.
#define Q64CHUNK                                        \
        ADD     $64, R0, R7                             \
        ADD     $128, R0, R8                            \
        ADD     $192, R0, R12                           \
        VLD1    (R0), [V0.S4, V1.S4, V2.S4, V3.S4]      \
        VLD1    (R7), [V4.S4, V5.S4, V6.S4, V7.S4]      \
        VLD1    (R8), [V8.S4, V9.S4, V10.S4, V11.S4]    \
        VLD1    (R12), [V12.S4, V13.S4, V14.S4, V15.S4] \
        MOVD    R1, R2                                  \
        MOVD    R6, R14                                 \
        MOVD    R10, R3                                 \
        MOVD    R11, R4

// Q64NEXT writes the chunk of o and moves to the next chunk: qb the bytes of a row of the
// chunk, sb the bytes of its scales.
#define Q64NEXT(qb, sb)                                 \
        VST1    [V0.S4, V1.S4, V2.S4, V3.S4], (R0)      \
        VST1    [V4.S4, V5.S4, V6.S4, V7.S4], (R7)      \
        VST1    [V8.S4, V9.S4, V10.S4, V11.S4], (R8)    \
        VST1    [V12.S4, V13.S4, V14.S4, V15.S4], (R12) \
        ADD     $256, R0, R0                            \
        ADD     $(qb), R1, R1                           \
        ADD     $(sb), R6, R6                           \
        SUBS    $1, R5, R5                              \
        BNE     chunk

// Q64FACTORS sets V17 to the 2 factors p[j] * scale of the blocks of row j (Q8 and Q4).
#define Q64FACTORS              \
        VLD1R.P 4(R3), [V16.S4] \
        VLD1    (R14), [V17.S2] \
        ADD     R13, R14, R14   \
        F_MUL(V17, V17, V16)

// Q64EACH gives m(i, Vi, b) for each register Vi of the chunk, b the block of Q8 and Q4.
#define Q64EACH(m)    \
        m(0, V0, 0)   \
        m(1, V1, 0)   \
        m(2, V2, 0)   \
        m(3, V3, 0)   \
        m(4, V4, 0)   \
        m(5, V5, 0)   \
        m(6, V6, 0)   \
        m(7, V7, 0)   \
        m(8, V8, 1)   \
        m(9, V9, 1)   \
        m(10, V10, 1) \
        m(11, V11, 1) \
        m(12, V12, 1) \
        m(13, V13, 1) \
        m(14, V14, 1) \
        m(15, V15, 1)

// Q64FIX adds V28 (-zero) times the sum of the factors of block b (lane b of V29) to the
// register i of o: the end of a chunk of the bias variants of Q8 and Q4 (the product is
// exact).
#define Q64FIX(i, r, b) NEON_VFMAQ_LANEQ_F32(i, 28, 29, b)

// Q64IDX sets V to the TBL indices lo (bytes 0..7) and hi (bytes 8..15).
#define Q64IDX(V, lo, hi)   \
        MOVD    lo, R15     \
        VMOV    R15, V.D[0] \
        MOVD    hi, R15     \
        VMOV    R15, V.D[1]

// Q64TBLU sets V24..V27 to the TBL indices that widen the bytes 0..3, 4..7, 8..11 and
// 12..15 of a register to uint32 lanes (the indices 0xff give 0).
#define Q64TBLU                                               \
        Q64IDX(V24, $0xffffff01ffffff00, $0xffffff03ffffff02) \
        Q64IDX(V25, $0xffffff05ffffff04, $0xffffff07ffffff06) \
        Q64IDX(V26, $0xffffff09ffffff08, $0xffffff0bffffff0a) \
        Q64IDX(V27, $0xffffff0dffffff0c, $0xffffff0fffffff0e)

// Q8G adds the 16 int8 values in S times the factor in lane L of V17 to the 4 sums
// A0..A3 (register numbers): SXTL to int16 in T0 T1, SADDL with the zeros of V31 to int32
// in T2 T0 T3 T1 (SADDL runs on both vector pipes of the Cortex-A78, SXTL on one: 1.06x),
// SCVTF. t0..t3 are the numbers of T0..T3.
#define Q8G(S, T0, T1, T2, T3, t0, t1, t2, t3, A0, L) \
        NEON_VMOVL_S8(T0, S)                          \
        NEON_VMOVL_HIGH_S8(T1, S)                     \
        NEON_VADDL_S16(t2, t0, 31)                    \
        NEON_VADDL_HIGH_S16(t0, t0, 31)               \
        NEON_VADDL_S16(t3, t1, 31)                    \
        NEON_VADDL_HIGH_S16(t1, t1, 31)               \
        NEON_VCVTQ_F32_S32(T2, T2)                    \
        NEON_VCVTQ_F32_S32(T0, T0)                    \
        NEON_VCVTQ_F32_S32(T3, T3)                    \
        NEON_VCVTQ_F32_S32(T1, T1)                    \
        NEON_VFMAQ_LANEQ_F32(A0, t2, 17, L)           \
        NEON_VFMAQ_LANEQ_F32(A0+1, t0, 17, L)         \
        NEON_VFMAQ_LANEQ_F32(A0+2, t3, 17, L)         \
        NEON_VFMAQ_LANEQ_F32(A0+3, t1, 17, L)

// Q8U is Q8G for the 16 unsigned values in S: UXTL and UADDL, UCVTF.
#define Q8U(S, T0, T1, T2, T3, t0, t1, t2, t3, A0, L) \
        NEON_VMOVL_U8(T0, S)                          \
        NEON_VMOVL_HIGH_U8(T1, S)                     \
        NEON_VADDL_U16(t2, t0, 31)                    \
        NEON_VADDL_HIGH_U16(t0, t0, 31)               \
        NEON_VADDL_U16(t3, t1, 31)                    \
        NEON_VADDL_HIGH_U16(t1, t1, 31)               \
        NEON_VCVTQ_F32_U32(T2, T2)                    \
        NEON_VCVTQ_F32_U32(T0, T0)                    \
        NEON_VCVTQ_F32_U32(T3, T3)                    \
        NEON_VCVTQ_F32_U32(T1, T1)                    \
        NEON_VFMAQ_LANEQ_F32(A0, t2, 17, L)           \
        NEON_VFMAQ_LANEQ_F32(A0+1, t0, 17, L)         \
        NEON_VFMAQ_LANEQ_F32(A0+2, t3, 17, L)         \
        NEON_VFMAQ_LANEQ_F32(A0+3, t1, 17, L)

// Q8T is Q8U with TBL (the indices of Q64TBLU): 4 TBL widen the 16 bytes in S to uint32
// lanes in one step, in place of 2 UXTL and 4 UADDL. V22 V23 V31 V16 the values.
#define Q8T(S, A0, L)                         \
        NEON_VQTBL1Q_U8(V22, S, V24)          \
        NEON_VQTBL1Q_U8(V23, S, V25)          \
        NEON_VQTBL1Q_U8(V31, S, V26)          \
        NEON_VQTBL1Q_U8(V16, S, V27)          \
        NEON_VCVTQ_F32_U32(V22, V22)          \
        NEON_VCVTQ_F32_U32(V23, V23)          \
        NEON_VCVTQ_F32_U32(V31, V31)          \
        NEON_VCVTQ_F32_U32(V16, V16)          \
        NEON_VFMAQ_LANEQ_F32(A0, 22, 17, L)   \
        NEON_VFMAQ_LANEQ_F32(A0+1, 23, 17, L) \
        NEON_VFMAQ_LANEQ_F32(A0+2, 31, 17, L) \
        NEON_VFMAQ_LANEQ_F32(A0+3, 16, 17, L)

// Q8S is Q8G with TBL: the indices of V24..V27 put each byte into the top byte of a
// lane, SSHR by 24 gives the int32 value. V22 V23 V31 V16 the values.
#define Q8S(S, A0, L)                         \
        NEON_VQTBL1Q_U8(V22, S, V24)          \
        NEON_VQTBL1Q_U8(V23, S, V25)          \
        NEON_VQTBL1Q_U8(V31, S, V26)          \
        NEON_VQTBL1Q_U8(V16, S, V27)          \
        NEON_VSHRQ_N_S32(V22, V22, 24)        \
        NEON_VSHRQ_N_S32(V23, V23, 24)        \
        NEON_VSHRQ_N_S32(V31, V31, 24)        \
        NEON_VSHRQ_N_S32(V16, V16, 24)        \
        NEON_VCVTQ_F32_S32(V22, V22)          \
        NEON_VCVTQ_F32_S32(V23, V23)          \
        NEON_VCVTQ_F32_S32(V31, V31)          \
        NEON_VCVTQ_F32_S32(V16, V16)          \
        NEON_VFMAQ_LANEQ_F32(A0, 22, 17, L)   \
        NEON_VFMAQ_LANEQ_F32(A0+1, 23, 17, L) \
        NEON_VFMAQ_LANEQ_F32(A0+2, 31, 17, L) \
        NEON_VFMAQ_LANEQ_F32(A0+3, 16, 17, L)

// Q4SPLIT makes the 32 int8 values of a Q4 block from its 16 bytes in S: values 0..15 to
// S, values 16..31 to H. With V30 = 0x88 in each byte, v ^ 8 as a signed 4-bit value is
// v - 8 for each 4-bit value v: SSHR by 4 gives the high half, SHL and SSHR the low half.
#define Q4SPLIT(S, H)            \
        NEON_VEORQ_U8(S, S, V30) \
        NEON_VSHRQ_N_S8(H, S, 4) \
        NEON_VSHLQ_N_U8(S, S, 4) \
        NEON_VSHRQ_N_S8(S, S, 4)

// Q4UNSIGNED makes the 32 unsigned 4-bit values of a Q4 block from its 16 bytes in S:
// values 0..15 (AND 15, V30) to S, values 16..31 (USHR by 4) to H.
#define Q4UNSIGNED(S, H)         \
        NEON_VSHRQ_N_U8(H, S, 4) \
        NEON_VANDQ_U8(S, S, V30)

// Q4ROW loads the 32 bytes of the 2 blocks of a Q4 row into V18 V19.
#define Q4ROW                            \
        VLD1    (R2), [V18.B16, V19.B16] \
        ADD     R9, R2, R2

// Q8ROW loads the 64 bytes of the 2 blocks of a Q8 row into V18..V21.
#define Q8ROW                                              \
        VLD1    (R2), [V18.B16, V19.B16, V20.B16, V21.B16] \
        ADD     R9, R2, R2

// func AxpyRowsQ8WidenNEONAsm(o []float32, q []byte, scales []float32, p []float32)
// The widen variant of Q8: the 64 int8 values of a row in V18..V21, Q8G with V22..V25 and
// V26..V29 in turn, zeros in V31.
TEXT ·AxpyRowsQ8WidenNEONAsm(SB), NOSPLIT, $0-96
        Q64ARGS(0, 3)
        VMOVI   $0, V31.B16

chunk:
        Q64CHUNK

row:
        Q64FACTORS
        Q8ROW
        Q8G(V18, V22, V23, V24, V25, 22, 23, 24, 25, 0, 0)
        Q8G(V19, V26, V27, V28, V29, 26, 27, 28, 29, 4, 0)
        Q8G(V20, V22, V23, V24, V25, 22, 23, 24, 25, 8, 1)
        Q8G(V21, V26, V27, V28, V29, 26, 27, 28, 29, 12, 1)
        SUBS    $1, R4, R4
        BNE     row
        Q64NEXT(64, 8)

done:
        RET

// func AxpyRowsQ8BiasTBLNEONAsm(o []float32, q []byte, scales []float32, p []float32)
// The bias and TBL variant of Q8: XOR 0x80 (V30) makes u = v + 128 (0..255), Q8T, and
// Q64FIX with -128 (V28) at the end of a chunk.
TEXT ·AxpyRowsQ8BiasTBLNEONAsm(SB), NOSPLIT, $0-96
        Q64ARGS(0, 3)
        MOVD    $0x80, R15
        NEON_VDUPQ_N_U8(V30, R15)
        MOVD    $0xc3000000, R15
        VDUP    R15, V28.S4
        Q64TBLU

chunk:
        Q64CHUNK
        VMOVI   $0, V29.B16

row:
        Q64FACTORS
        Q8ROW
        NEON_VADDQ_F32(V29, V29, V17)
        NEON_VEORQ_U8(V18, V18, V30)
        NEON_VEORQ_U8(V19, V19, V30)
        NEON_VEORQ_U8(V20, V20, V30)
        NEON_VEORQ_U8(V21, V21, V30)
        Q8T(V18, 0, 0)
        Q8T(V19, 4, 0)
        Q8T(V20, 8, 1)
        Q8T(V21, 12, 1)
        SUBS    $1, R4, R4
        BNE     row
        Q64EACH(Q64FIX)
        Q64NEXT(64, 8)

done:
        RET

// func AxpyRowsQ4SplitNEONAsm(o []float32, q []byte, scales []float32, p []float32)
// The split variant of Q4: Q4SPLIT gives the int8 values in V18 V20 (block 0) and V19 V21
// (block 1), then Q8G as the widen variant of Q8. V30 0x88 in each byte.
TEXT ·AxpyRowsQ4SplitNEONAsm(SB), NOSPLIT, $0-96
        Q64ARGS(1, 3)
        VMOVI   $0, V31.B16
        MOVD    $0x88, R15
        NEON_VDUPQ_N_U8(V30, R15)

chunk:
        Q64CHUNK

row:
        Q64FACTORS
        Q4ROW
        Q4SPLIT(V18, V20)
        Q4SPLIT(V19, V21)
        Q8G(V18, V22, V23, V24, V25, 22, 23, 24, 25, 0, 0)
        Q8G(V20, V26, V27, V28, V29, 26, 27, 28, 29, 4, 0)
        Q8G(V19, V22, V23, V24, V25, 22, 23, 24, 25, 8, 1)
        Q8G(V21, V26, V27, V28, V29, 26, 27, 28, 29, 12, 1)
        SUBS    $1, R4, R4
        BNE     row
        Q64NEXT(32, 8)

done:
        RET

// func AxpyRowsQ4BiasNEONAsm(o []float32, q []byte, scales []float32, p []float32)
// The bias variant of Q4: Q4UNSIGNED, Q8U, and Q64FIX with -8 (V28) at the end of a chunk.
// V30 15 in each byte, V31 zero.
TEXT ·AxpyRowsQ4BiasNEONAsm(SB), NOSPLIT, $0-96
        Q64ARGS(1, 3)
        VMOVI   $0, V31.B16
        MOVD    $15, R15
        NEON_VDUPQ_N_U8(V30, R15)
        MOVD    $0xc1000000, R15
        VDUP    R15, V28.S4

chunk:
        Q64CHUNK
        VMOVI   $0, V29.B16

row:
        Q64FACTORS
        Q4ROW
        NEON_VADDQ_F32(V29, V29, V17)
        Q4UNSIGNED(V18, V20)
        Q4UNSIGNED(V19, V21)
        Q8U(V18, V22, V23, V24, V25, 22, 23, 24, 25, 0, 0)
        Q8U(V20, V26, V27, V24, V25, 26, 27, 24, 25, 4, 0)
        Q8U(V19, V22, V23, V24, V25, 22, 23, 24, 25, 8, 1)
        Q8U(V21, V26, V27, V24, V25, 26, 27, 24, 25, 12, 1)
        SUBS    $1, R4, R4
        BNE     row
        Q64EACH(Q64FIX)
        Q64NEXT(32, 8)

done:
        RET

// func AxpyRowsQ4BiasTBLNEONAsm(o []float32, q []byte, scales []float32, p []float32)
// The bias and TBL variant of Q4: Q4UNSIGNED, Q8T, and Q64FIX with -8 (V28) at the end of a
// chunk. V30 15 in each byte.
TEXT ·AxpyRowsQ4BiasTBLNEONAsm(SB), NOSPLIT, $0-96
        Q64ARGS(1, 3)
        MOVD    $15, R15
        NEON_VDUPQ_N_U8(V30, R15)
        MOVD    $0xc1000000, R15
        VDUP    R15, V28.S4
        Q64TBLU

chunk:
        Q64CHUNK
        VMOVI   $0, V29.B16

row:
        Q64FACTORS
        Q4ROW
        NEON_VADDQ_F32(V29, V29, V17)
        Q4UNSIGNED(V18, V20)
        Q4UNSIGNED(V19, V21)
        Q8T(V18, 0, 0)
        Q8T(V20, 4, 0)
        Q8T(V19, 8, 1)
        Q8T(V21, 12, 1)
        SUBS    $1, R4, R4
        BNE     row
        Q64EACH(Q64FIX)
        Q64NEXT(32, 8)

done:
        RET

// func AxpyRowsQ4TBLNEONAsm(o []float32, q []byte, scales []float32, p []float32)
// The TBL variant of Q4: Q4SPLIT, then Q8S, without a correction. V30 0x88 in each byte.
TEXT ·AxpyRowsQ4TBLNEONAsm(SB), NOSPLIT, $0-96
        Q64ARGS(1, 3)
        MOVD    $0x88, R15
        NEON_VDUPQ_N_U8(V30, R15)
        Q64IDX(V24, $0x01ffffff00ffffff, $0x03ffffff02ffffff)
        Q64IDX(V25, $0x05ffffff04ffffff, $0x07ffffff06ffffff)
        Q64IDX(V26, $0x09ffffff08ffffff, $0x0bffffff0affffff)
        Q64IDX(V27, $0x0dffffff0cffffff, $0x0fffffff0effffff)

chunk:
        Q64CHUNK

row:
        Q64FACTORS
        Q4ROW
        Q4SPLIT(V18, V20)
        Q4SPLIT(V19, V21)
        Q8S(V18, 0, 0)
        Q8S(V20, 4, 0)
        Q8S(V19, 8, 1)
        Q8S(V21, 12, 1)
        SUBS    $1, R4, R4
        BNE     row
        Q64NEXT(32, 8)

done:
        RET

// Q1ARGS is Q64ARGS for Q1 rows: R9 the row bytes minus 4 (Q1ROW reads the 2 words with a
// post-index), R13 the scale bytes of a row; V20..V27 the bits of the lanes of 32 values.
#define Q1ARGS                                            \
        Q64ARGS(3, 4)                                     \
        SUB     $4, R9, R9                                \
        MOVD    $kvqb<>(SB), R12                          \
        VLD1.P  64(R12), [V20.S4, V21.S4, V22.S4, V23.S4] \
        VLD1    (R12), [V24.S4, V25.S4, V26.S4, V27.S4]

// Q1ROW sets V16 to the factor p[j] * scale of row j and V18 V19 to the bits 0..31 and
// 32..63 of the row in all lanes.
#define Q1ROW                   \
        VLD1R.P 4(R3), [V16.S4] \
        VLD1R   (R14), [V17.S4] \
        ADD     R13, R14, R14   \
        VLD1R.P 4(R2), [V18.S4] \
        VLD1R   (R2), [V19.S4]  \
        ADD     R9, R2, R2      \
        F_MUL(V16, V16, V17)

// Q1TEST adds +f or -f (V16) to the register A of o: CMTST of the word W and the bits B
// gives ~0 where the bit is 1, BIC clears the sign bit (V28) there, EOR flips the sign of f
// where the bit is 0 (T a temporary).
#define Q1TEST(A, W, B, T)       \
        NEON_VTSTQ_U32(T, W, B)  \
        NEON_VBICQ_U8(T, V28, T) \
        NEON_VEORQ_U8(T, T, V16) \
        NEON_VADDQ_F32(A, A, T)

// func AxpyRowsQ1TestNEONAsm(o []float32, q []byte, scales []float32, p []float32)
// The test variant of Q1: Q1TEST for the 64 values; the same bits as AxpyRowsQ1Go. V28
// the sign bit.
TEXT ·AxpyRowsQ1TestNEONAsm(SB), NOSPLIT, $0-96
        Q1ARGS
        MOVD    $0x80000000, R15
        VDUP    R15, V28.S4

chunk:
        Q64CHUNK

row:
        Q1ROW
        Q1TEST(V0, V18, V20, V29)
        Q1TEST(V1, V18, V21, V30)
        Q1TEST(V2, V18, V22, V31)
        Q1TEST(V3, V18, V23, V17)
        Q1TEST(V4, V18, V24, V29)
        Q1TEST(V5, V18, V25, V30)
        Q1TEST(V6, V18, V26, V31)
        Q1TEST(V7, V18, V27, V17)
        Q1TEST(V8, V19, V20, V29)
        Q1TEST(V9, V19, V21, V30)
        Q1TEST(V10, V19, V22, V31)
        Q1TEST(V11, V19, V23, V17)
        Q1TEST(V12, V19, V24, V29)
        Q1TEST(V13, V19, V25, V30)
        Q1TEST(V14, V19, V26, V31)
        Q1TEST(V15, V19, V27, V17)
        SUBS    $1, R4, R4
        BNE     row
        Q64NEXT(8, 4)

done:
        RET

// Q1BIAS adds 2f (V17) to the register A of o where the bit is 1: CMTST of the word W and
// the bits B, AND (T a temporary).
#define Q1BIAS(A, W, B, T)       \
        NEON_VTSTQ_U32(T, W, B)  \
        NEON_VANDQ_U8(T, T, V17) \
        NEON_VADDQ_F32(A, A, T)

// Q1FIX subtracts the sum of the factors of the rows (V28) from the register r of o.
#define Q1FIX(i, r, b) NEON_VSUBQ_F32(r, r, V28)

// func AxpyRowsQ1BiasNEONAsm(o []float32, q []byte, scales []float32, p []float32)
// The bias variant of Q1: Q1BIAS for the 64 values, and Q1FIX at the end of a chunk; the
// same bits as AxpyRowsQ1BiasGo.
TEXT ·AxpyRowsQ1BiasNEONAsm(SB), NOSPLIT, $0-96
        Q1ARGS

chunk:
        Q64CHUNK
        VMOVI   $0, V28.B16

row:
        Q1ROW
        NEON_VADDQ_F32(V28, V28, V16)
        NEON_VADDQ_F32(V17, V16, V16)
        Q1BIAS(V0, V18, V20, V29)
        Q1BIAS(V1, V18, V21, V30)
        Q1BIAS(V2, V18, V22, V31)
        Q1BIAS(V3, V18, V23, V29)
        Q1BIAS(V4, V18, V24, V30)
        Q1BIAS(V5, V18, V25, V31)
        Q1BIAS(V6, V18, V26, V29)
        Q1BIAS(V7, V18, V27, V30)
        Q1BIAS(V8, V19, V20, V31)
        Q1BIAS(V9, V19, V21, V29)
        Q1BIAS(V10, V19, V22, V30)
        Q1BIAS(V11, V19, V23, V31)
        Q1BIAS(V12, V19, V24, V29)
        Q1BIAS(V13, V19, V25, V30)
        Q1BIAS(V14, V19, V26, V31)
        Q1BIAS(V15, V19, V27, V29)
        SUBS    $1, R4, R4
        BNE     row
        Q64EACH(Q1FIX)
        Q64NEXT(8, 4)

done:
        RET
