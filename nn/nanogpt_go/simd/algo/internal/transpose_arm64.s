//go:build arm64 && !purego

// The NEON Transpose kernel of transpose_arm64.go: a tile of TransposeArgs in blocks of
// 4 x 4 float32 values (F_T4X4 of lanes_arm64.h). rows and cols are multiples of 4, and the
// Go code checks that the tile is in src and dst.
//
// The registers: R0 the arguments, R1 and R3 the first block of a row of blocks in dst and
// src, R2 and R4 the strides of dst and src in bytes, R5 and R12 the rows and the columns
// that stay, R6 the columns of the tile, R7..R10 the 4 rows of the block in src, R11 the
// rows of the block in dst; V0..V3 the rows (then the columns), V4..V7 scratch.

#include "textflag.h"
#include "go_asm.h"
#include "lanes_arm64.h"

// func TransposeNEONAsm(t *TransposeArgs)
TEXT ·TransposeNEONAsm(SB), NOSPLIT, $0-8
        MOVD    t+0(FP), R0
        MOVD    TransposeArgs_dst(R0), R1
        MOVD    TransposeArgs_dstStride(R0), R2
        MOVD    TransposeArgs_src(R0), R3
        MOVD    TransposeArgs_srcStride(R0), R4
        MOVD    TransposeArgs_rows(R0), R5
        MOVD    TransposeArgs_cols(R0), R6
        LSL     $2, R2
        LSL     $2, R4
        CBZ     R5, transposedone
        CBZ     R6, transposedone

transposerows:
        MOVD    R3, R7
        ADD     R4, R7, R8
        ADD     R4, R8, R9
        ADD     R4, R9, R10
        MOVD    R1, R11
        MOVD    R6, R12

transposecols:
        VLD1.P  16(R7), [V0.S4]
        VLD1.P  16(R8), [V1.S4]
        VLD1.P  16(R9), [V2.S4]
        VLD1.P  16(R10), [V3.S4]
        F_T4X4(V0, V1, V2, V3, V4, V5, V6, V7)
        VST1.P  [V0.S4], (R11)(R2)
        VST1.P  [V1.S4], (R11)(R2)
        VST1.P  [V2.S4], (R11)(R2)
        VST1.P  [V3.S4], (R11)(R2)
        SUBS    $4, R12, R12
        BNE     transposecols
        ADD     R4<<2, R3, R3
        ADD     $16, R1, R1
        SUBS    $4, R5, R5
        BNE     transposerows

transposedone:
        RET
