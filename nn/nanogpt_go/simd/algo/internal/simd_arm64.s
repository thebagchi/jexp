//go:build arm64 && !purego

// The arm64 kernels of simd_arm64.go. The Go wrappers check the bounds and give n as a
// multiple of 8. Row k of a 4-row block is at base + k*stride*4 bytes.
// The NEON_ macros of simd/arch (arch_arm64.h) are named after their intrinsics and put
// the destination first. NEON_VPADDQ_F32(d, a, b) puts the pair sums of a in the low
// half of d and the pair sums of b in the high half.

#include "textflag.h"
#include "go_asm.h"
#include "arch_arm64.h"

// func dot4NEONAsm(x []float32, stride int, w []float32, sums *[4]float32)
// sums[k] = x row k . w; 8 floats a step, 2 accumulators for each row.
TEXT ·Dot4NEONAsm(SB), NOSPLIT, $0-64
        MOVD    x_base+0(FP), R0
        MOVD    stride+24(FP), R9
        LSL     $2, R9, R9
        ADD     R9, R0, R1
        ADD     R9, R1, R2
        ADD     R9, R2, R3
        MOVD    w_base+32(FP), R4
        MOVD    w_len+40(FP), R5
        MOVD    sums+56(FP), R6
        NEON_VEORQ_U8(V0, V0, V0)
        NEON_VEORQ_U8(V1, V1, V1)
        NEON_VEORQ_U8(V2, V2, V2)
        NEON_VEORQ_U8(V3, V3, V3)
        NEON_VEORQ_U8(V4, V4, V4)
        NEON_VEORQ_U8(V5, V5, V5)
        NEON_VEORQ_U8(V6, V6, V6)
        NEON_VEORQ_U8(V7, V7, V7)
        LSR     $3, R5, R5
        CBZ     R5, sum

loop:
        VLD1.P  32(R4), [V16.S4, V17.S4]
        VLD1.P  32(R0), [V18.S4, V19.S4]
        VLD1.P  32(R1), [V20.S4, V21.S4]
        VLD1.P  32(R2), [V22.S4, V23.S4]
        VLD1.P  32(R3), [V24.S4, V25.S4]
        NEON_VFMAQ_F32(V0, V18, V16)
        NEON_VFMAQ_F32(V4, V19, V17)
        NEON_VFMAQ_F32(V1, V20, V16)
        NEON_VFMAQ_F32(V5, V21, V17)
        NEON_VFMAQ_F32(V2, V22, V16)
        NEON_VFMAQ_F32(V6, V23, V17)
        NEON_VFMAQ_F32(V3, V24, V16)
        NEON_VFMAQ_F32(V7, V25, V17)
        SUBS    $1, R5, R5
        BNE     loop

sum:
        NEON_VADDQ_F32(V0, V0, V4)
        NEON_VADDQ_F32(V1, V1, V5)
        NEON_VADDQ_F32(V2, V2, V6)
        NEON_VADDQ_F32(V3, V3, V7)
        NEON_VPADDQ_F32(V8, V0, V1)
        NEON_VPADDQ_F32(V9, V2, V3)
        NEON_VPADDQ_F32(V10, V8, V9)
        VST1    [V10.S4], (R6)
        RET

// func axpy4NEONAsm(dst, w []float32, stride int, c *[4]float32)
// dst += sum over k of c[k] * w row k; 8 floats a step.
TEXT ·Axpy4NEONAsm(SB), NOSPLIT, $0-64
        MOVD    dst_base+0(FP), R0
        MOVD    dst_len+8(FP), R5
        MOVD    w_base+24(FP), R1
        MOVD    stride+48(FP), R9
        LSL     $2, R9, R9
        ADD     R9, R1, R2
        ADD     R9, R2, R3
        ADD     R9, R3, R4
        MOVD    c+56(FP), R6
        VLD1    (R6), [V28.S4]
        NEON_VDUPQ_LANEQ_F32(V24, V28, 0)
        NEON_VDUPQ_LANEQ_F32(V25, V28, 1)
        NEON_VDUPQ_LANEQ_F32(V26, V28, 2)
        NEON_VDUPQ_LANEQ_F32(V27, V28, 3)
        LSR     $3, R5, R5
        CBZ     R5, done

loop:
        VLD1    (R0), [V0.S4, V1.S4]
        VLD1.P  32(R1), [V2.S4, V3.S4]
        VLD1.P  32(R2), [V4.S4, V5.S4]
        VLD1.P  32(R3), [V6.S4, V7.S4]
        VLD1.P  32(R4), [V16.S4, V17.S4]
        NEON_VFMAQ_F32(V0, V2, V24)
        NEON_VFMAQ_F32(V1, V3, V24)
        NEON_VFMAQ_F32(V0, V4, V25)
        NEON_VFMAQ_F32(V1, V5, V25)
        NEON_VFMAQ_F32(V0, V6, V26)
        NEON_VFMAQ_F32(V1, V7, V26)
        NEON_VFMAQ_F32(V0, V16, V27)
        NEON_VFMAQ_F32(V1, V17, V27)
        VST1.P  [V0.S4, V1.S4], 32(R0)
        SUBS    $1, R5, R5
        BNE     loop

done:
        RET

// func ger4NEONAsm(g []float32, stride int, x []float32, c *[4]float32)
// g row k += c[k] * x; 8 floats a step.
TEXT ·Ger4NEONAsm(SB), NOSPLIT, $0-64
        MOVD    g_base+0(FP), R0
        MOVD    stride+24(FP), R9
        LSL     $2, R9, R9
        ADD     R9, R0, R1
        ADD     R9, R1, R2
        ADD     R9, R2, R3
        MOVD    x_base+32(FP), R4
        MOVD    x_len+40(FP), R5
        MOVD    c+56(FP), R6
        VLD1    (R6), [V28.S4]
        NEON_VDUPQ_LANEQ_F32(V24, V28, 0)
        NEON_VDUPQ_LANEQ_F32(V25, V28, 1)
        NEON_VDUPQ_LANEQ_F32(V26, V28, 2)
        NEON_VDUPQ_LANEQ_F32(V27, V28, 3)
        LSR     $3, R5, R5
        CBZ     R5, done

loop:
        VLD1.P  32(R4), [V16.S4, V17.S4]
        VLD1    (R0), [V0.S4, V1.S4]
        VLD1    (R1), [V2.S4, V3.S4]
        VLD1    (R2), [V4.S4, V5.S4]
        VLD1    (R3), [V6.S4, V7.S4]
        NEON_VFMAQ_F32(V0, V16, V24)
        NEON_VFMAQ_F32(V1, V17, V24)
        NEON_VFMAQ_F32(V2, V16, V25)
        NEON_VFMAQ_F32(V3, V17, V25)
        NEON_VFMAQ_F32(V4, V16, V26)
        NEON_VFMAQ_F32(V5, V17, V26)
        NEON_VFMAQ_F32(V6, V16, V27)
        NEON_VFMAQ_F32(V7, V17, V27)
        VST1.P  [V0.S4, V1.S4], 32(R0)
        VST1.P  [V2.S4, V3.S4], 32(R1)
        VST1.P  [V4.S4, V5.S4], 32(R2)
        VST1.P  [V6.S4, V7.S4], 32(R3)
        SUBS    $1, R5, R5
        BNE     loop

done:
        RET

// TILE_ROW(r, a, i) adds A row r (lane i of V<a>) times the 12 B columns (V2..V4) to
// the 3 sums of row r (V<8+3r>..V<10+3r>). The arguments are register numbers.
#define TILE_ROW(r, a, i)                       \
        NEON_VFMAQ_LANEQ_F32(8+3*(r), 2, a, i)  \
        NEON_VFMAQ_LANEQ_F32(9+3*(r), 3, a, i)  \
        NEON_VFMAQ_LANEQ_F32(10+3*(r), 4, a, i)

// TileNEON8x12Asm: C (8 rows, 12 columns) += A . B for A with the 8 rows of each k next
// to each other (aRow 1; aK floats from one k to the next, 8 for packed A) and B with
// the 12 floats of each k next to each other (bStride floats from one k to the next, 12
// for packed B). The 24 sums are in V8..V31; A is in V0 (rows 0..3) and V1
// (rows 4..7), B in V2..V4 for each k. It does the tiles side by side (panels, at least
// 1): after the k values of a panel, B is at the next panel; A starts again (R20, R21).
TEXT ·TileNEON8x12Asm(SB), NOSPLIT, $0-8
        MOVD    t+0(FP), R9
        MOVD    TileArgs_c(R9), R0
        MOVD    TileArgs_cStride(R9), R1
        MOVD    TileArgs_a(R9), R2
        MOVD    TileArgs_aK(R9), R6
        MOVD    TileArgs_b(R9), R5
        MOVD    TileArgs_bStride(R9), R8
        MOVD    TileArgs_k(R9), R7
        MOVD    TileArgs_panels(R9), R22
        MOVD    R2, R20
        MOVD    R7, R21
        LSL     $2, R1, R1
        LSL     $2, R6, R6
        LSL     $2, R8, R8
        ADD     R1, R0, R10
        ADD     R1, R10, R11
        ADD     R1, R11, R12
        ADD     R1, R12, R13
        ADD     R1, R13, R14
        ADD     R1, R14, R15
        ADD     R1, R15, R19

panel8:
        VLD1    (R0), [V8.S4, V9.S4, V10.S4]
        VLD1    (R10), [V11.S4, V12.S4, V13.S4]
        VLD1    (R11), [V14.S4, V15.S4, V16.S4]
        VLD1    (R12), [V17.S4, V18.S4, V19.S4]
        VLD1    (R13), [V20.S4, V21.S4, V22.S4]
        VLD1    (R14), [V23.S4, V24.S4, V25.S4]
        VLD1    (R15), [V26.S4, V27.S4, V28.S4]
        VLD1    (R19), [V29.S4, V30.S4, V31.S4]
        CBZ     R7, store8

loop8:
        VLD1.P  (R2)(R6), [V0.S4, V1.S4]
        VLD1.P  (R5)(R8), [V2.S4, V3.S4, V4.S4]
        TILE_ROW(0, 0, 0)
        TILE_ROW(1, 0, 1)
        TILE_ROW(2, 0, 2)
        TILE_ROW(3, 0, 3)
        TILE_ROW(4, 1, 0)
        TILE_ROW(5, 1, 1)
        TILE_ROW(6, 1, 2)
        TILE_ROW(7, 1, 3)
        SUBS    $1, R7, R7
        BNE     loop8

store8:
        VST1    [V8.S4, V9.S4, V10.S4], (R0)
        VST1    [V11.S4, V12.S4, V13.S4], (R10)
        VST1    [V14.S4, V15.S4, V16.S4], (R11)
        VST1    [V17.S4, V18.S4, V19.S4], (R12)
        VST1    [V20.S4, V21.S4, V22.S4], (R13)
        VST1    [V23.S4, V24.S4, V25.S4], (R14)
        VST1    [V26.S4, V27.S4, V28.S4], (R15)
        VST1    [V29.S4, V30.S4, V31.S4], (R19)
        SUBS    $1, R22, R22
        BLE     done8
        ADD     $48, R0, R0
        ADD     $48, R10, R10
        ADD     $48, R11, R11
        ADD     $48, R12, R12
        ADD     $48, R13, R13
        ADD     $48, R14, R14
        ADD     $48, R15, R15
        ADD     $48, R19, R19
        MOVD    R20, R2
        MOVD    R21, R7
        B       panel8

done8:
        RET

// NARROW_ROW(r, a, i) adds A row r (lane i of V<a>) times the 8 B columns (V2, V3) to
// the 2 sums of row r (V<16+2r>, V<17+2r>). The arguments are register numbers.
#define NARROW_ROW(r, a, i)                     \
        NEON_VFMAQ_LANEQ_F32(16+2*(r), 2, a, i) \
        NEON_VFMAQ_LANEQ_F32(17+2*(r), 3, a, i)

// TileNEON8x8Asm is TileNEON8x12Asm for 8 columns: the panel at the edge of C when the
// columns are not a multiple of 12 (128 = 10 x 12 + 8). It reads the first 8 floats of
// each k of B. The 16 sums are in V16..V31; A is in V0 and V1, B in V2 and V3.
TEXT ·TileNEON8x8Asm(SB), NOSPLIT, $0-8
        MOVD    t+0(FP), R9
        MOVD    TileArgs_c(R9), R0
        MOVD    TileArgs_cStride(R9), R1
        MOVD    TileArgs_a(R9), R2
        MOVD    TileArgs_aK(R9), R6
        MOVD    TileArgs_b(R9), R5
        MOVD    TileArgs_bStride(R9), R8
        MOVD    TileArgs_k(R9), R7
        LSL     $2, R1, R1
        LSL     $2, R6, R6
        LSL     $2, R8, R8
        ADD     R1, R0, R10
        ADD     R1, R10, R11
        ADD     R1, R11, R12
        ADD     R1, R12, R13
        ADD     R1, R13, R14
        ADD     R1, R14, R15
        ADD     R1, R15, R19
        VLD1    (R0), [V16.S4, V17.S4]
        VLD1    (R10), [V18.S4, V19.S4]
        VLD1    (R11), [V20.S4, V21.S4]
        VLD1    (R12), [V22.S4, V23.S4]
        VLD1    (R13), [V24.S4, V25.S4]
        VLD1    (R14), [V26.S4, V27.S4]
        VLD1    (R15), [V28.S4, V29.S4]
        VLD1    (R19), [V30.S4, V31.S4]
        CBZ     R7, storen

loopn:
        VLD1.P  (R2)(R6), [V0.S4, V1.S4]
        VLD1.P  (R5)(R8), [V2.S4, V3.S4]
        NARROW_ROW(0, 0, 0)
        NARROW_ROW(1, 0, 1)
        NARROW_ROW(2, 0, 2)
        NARROW_ROW(3, 0, 3)
        NARROW_ROW(4, 1, 0)
        NARROW_ROW(5, 1, 1)
        NARROW_ROW(6, 1, 2)
        NARROW_ROW(7, 1, 3)
        SUBS    $1, R7, R7
        BNE     loopn

storen:
        VST1    [V16.S4, V17.S4], (R0)
        VST1    [V18.S4, V19.S4], (R10)
        VST1    [V20.S4, V21.S4], (R11)
        VST1    [V22.S4, V23.S4], (R12)
        VST1    [V24.S4, V25.S4], (R13)
        VST1    [V26.S4, V27.S4], (R14)
        VST1    [V28.S4, V29.S4], (R15)
        VST1    [V30.S4, V31.S4], (R19)
        RET

// PackRows8NEONAsm: ap[kk*8 + r] = a[r*row + kk] for the 8 rows r and k values kk, k a
// multiple of 4. Each step loads 4 values of each row (V0..V7), transposes the two 4 x 4
// blocks (rows 0..3 and 4..7) with TRN1 and TRN2 on 32-bit and on 64-bit lanes, and
// stores the 8 rows of each of the 4 k values next to each other (V20..V27).
TEXT ·PackRows8NEONAsm(SB), NOSPLIT, $0-64
        MOVD    ap_base+0(FP), R0
        MOVD    a_base+24(FP), R1
        MOVD    row+48(FP), R2
        MOVD    k+56(FP), R3
        LSL     $2, R2, R2
        ADD     R2, R1, R4
        ADD     R2, R4, R5
        ADD     R2, R5, R6
        ADD     R2, R6, R7
        ADD     R2, R7, R8
        ADD     R2, R8, R9
        ADD     R2, R9, R10
        LSR     $2, R3, R3
        CBZ     R3, packdone

packloop:
        VLD1.P  16(R1), [V0.S4]
        VLD1.P  16(R4), [V1.S4]
        VLD1.P  16(R5), [V2.S4]
        VLD1.P  16(R6), [V3.S4]
        VLD1.P  16(R7), [V4.S4]
        VLD1.P  16(R8), [V5.S4]
        VLD1.P  16(R9), [V6.S4]
        VLD1.P  16(R10), [V7.S4]
        NEON_VTRN1Q_F32(V16, V0, V1)
        NEON_VTRN2Q_F32(V17, V0, V1)
        NEON_VTRN1Q_F32(V18, V2, V3)
        NEON_VTRN2Q_F32(V19, V2, V3)
        NEON_VTRN1Q_F64(V20, V16, V18)
        NEON_VTRN1Q_F64(V22, V17, V19)
        NEON_VTRN2Q_F64(V24, V16, V18)
        NEON_VTRN2Q_F64(V26, V17, V19)
        NEON_VTRN1Q_F32(V16, V4, V5)
        NEON_VTRN2Q_F32(V17, V4, V5)
        NEON_VTRN1Q_F32(V18, V6, V7)
        NEON_VTRN2Q_F32(V19, V6, V7)
        NEON_VTRN1Q_F64(V21, V16, V18)
        NEON_VTRN1Q_F64(V23, V17, V19)
        NEON_VTRN2Q_F64(V25, V16, V18)
        NEON_VTRN2Q_F64(V27, V17, V19)
        VST1.P  [V20.S4, V21.S4, V22.S4, V23.S4], 64(R0)
        VST1.P  [V24.S4, V25.S4, V26.S4, V27.S4], 64(R0)
        SUBS    $1, R3, R3
        BNE     packloop

packdone:
        RET

// PackRows12NEONAsm is PackRows8NEONAsm for 12 rows: ap[kk*12 + r] = a[r*row + kk], k a
// multiple of 4. Each step loads 4 values of each row (V0..V11), transposes the three
// 4 x 4 blocks and stores the 12 rows of each of the 4 k values next to each other
// (V20..V31: k value i, rows 4g..4g+3 in V<20+3i+g>).
TEXT ·PackRows12NEONAsm(SB), NOSPLIT, $0-64
        MOVD    ap_base+0(FP), R0
        MOVD    a_base+24(FP), R1
        MOVD    row+48(FP), R2
        MOVD    k+56(FP), R3
        LSL     $2, R2, R2
        ADD     R2, R1, R4
        ADD     R2, R4, R5
        ADD     R2, R5, R6
        ADD     R2, R6, R7
        ADD     R2, R7, R8
        ADD     R2, R8, R9
        ADD     R2, R9, R10
        ADD     R2, R10, R11
        ADD     R2, R11, R12
        ADD     R2, R12, R13
        ADD     R2, R13, R14
        LSR     $2, R3, R3
        CBZ     R3, pack12done

pack12loop:
        VLD1.P  16(R1), [V0.S4]
        VLD1.P  16(R4), [V1.S4]
        VLD1.P  16(R5), [V2.S4]
        VLD1.P  16(R6), [V3.S4]
        VLD1.P  16(R7), [V4.S4]
        VLD1.P  16(R8), [V5.S4]
        VLD1.P  16(R9), [V6.S4]
        VLD1.P  16(R10), [V7.S4]
        VLD1.P  16(R11), [V8.S4]
        VLD1.P  16(R12), [V9.S4]
        VLD1.P  16(R13), [V10.S4]
        VLD1.P  16(R14), [V11.S4]
        NEON_VTRN1Q_F32(V12, V0, V1)
        NEON_VTRN2Q_F32(V13, V0, V1)
        NEON_VTRN1Q_F32(V14, V2, V3)
        NEON_VTRN2Q_F32(V15, V2, V3)
        NEON_VTRN1Q_F64(V20, V12, V14)
        NEON_VTRN1Q_F64(V23, V13, V15)
        NEON_VTRN2Q_F64(V26, V12, V14)
        NEON_VTRN2Q_F64(V29, V13, V15)
        NEON_VTRN1Q_F32(V12, V4, V5)
        NEON_VTRN2Q_F32(V13, V4, V5)
        NEON_VTRN1Q_F32(V14, V6, V7)
        NEON_VTRN2Q_F32(V15, V6, V7)
        NEON_VTRN1Q_F64(V21, V12, V14)
        NEON_VTRN1Q_F64(V24, V13, V15)
        NEON_VTRN2Q_F64(V27, V12, V14)
        NEON_VTRN2Q_F64(V30, V13, V15)
        NEON_VTRN1Q_F32(V12, V8, V9)
        NEON_VTRN2Q_F32(V13, V8, V9)
        NEON_VTRN1Q_F32(V14, V10, V11)
        NEON_VTRN2Q_F32(V15, V10, V11)
        NEON_VTRN1Q_F64(V22, V12, V14)
        NEON_VTRN1Q_F64(V25, V13, V15)
        NEON_VTRN2Q_F64(V28, V12, V14)
        NEON_VTRN2Q_F64(V31, V13, V15)
        VST1.P  [V20.S4, V21.S4, V22.S4, V23.S4], 64(R0)
        VST1.P  [V24.S4, V25.S4, V26.S4, V27.S4], 64(R0)
        VST1.P  [V28.S4, V29.S4, V30.S4, V31.S4], 64(R0)
        SUBS    $1, R3, R3
        BNE     pack12loop

pack12done:
        RET

// CopyRows12NEONAsm: ap[kk*12 + j] = b[kk*stride + j] for the 12 columns j and k values
// kk, k a multiple of 2: two rows of B a step.
TEXT ·CopyRows12NEONAsm(SB), NOSPLIT, $0-64
        MOVD    ap_base+0(FP), R0
        MOVD    b_base+24(FP), R1
        MOVD    stride+48(FP), R2
        MOVD    k+56(FP), R3
        LSL     $3, R2, R2
        LSR     $1, R3, R3
        MOVD    stride+48(FP), R4
        LSL     $2, R4, R4
        ADD     R1, R4, R4
        CBZ     R3, copy12done

copy12loop:
        VLD1.P  (R1)(R2), [V0.S4, V1.S4, V2.S4]
        VLD1.P  (R4)(R2), [V3.S4, V4.S4, V5.S4]
        VST1.P  [V0.S4, V1.S4, V2.S4], 48(R0)
        VST1.P  [V3.S4, V4.S4, V5.S4], 48(R0)
        SUBS    $1, R3, R3
        BNE     copy12loop

copy12done:
        RET
