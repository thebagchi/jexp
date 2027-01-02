// The Transpose kernel of the amd64 sets (transpose_amd64.go), with the step of
// transpose.h: transpose_avx2_amd64.s and transpose_sse_amd64.s give the lane macros
// (lanes_*_amd64.h), the name of the kernel (NAME_TRANSPOSE), the rows of a block (T_ROWS:
// 4 with X registers, 8 with Y registers) and the vector registers, then include this file.
// The kernel does a tile of TransposeArgs: rows is a multiple of T_ROWS and cols of 4, and
// the Go code checks that the tile is in src and dst.
//
// The registers: AX the arguments, then 3 times the stride of dst in bytes; SI and DI the
// first block of a row of blocks in src and dst, R9 and R8 the strides of src and dst in
// bytes, R13 3 times the stride of src, R10 and CX the rows and the columns that stay, R11
// the columns of the tile, BX and R12 rows 0 and 4 of the block in src, DX row 0 of the
// block in dst.

#include "transpose.h"

// The addresses of the rows of a block in src and dst.
#define TS0 (BX)
#define TS1 (BX)(R9*1)
#define TS2 (BX)(R9*2)
#define TS3 (BX)(R13*1)
#define TH0 (R12)
#define TH1 (R12)(R9*1)
#define TH2 (R12)(R9*2)
#define TH3 (R12)(R13*1)
#define TD0 (DX)
#define TD1 (DX)(R8*1)
#define TD2 (DX)(R8*2)
#define TD3 (DX)(AX*1)

// func NAME_TRANSPOSE(t *TransposeArgs)
TEXT NAME_TRANSPOSE(SB), NOSPLIT, $0-8
        MOVQ    t+0(FP), AX
        MOVQ    TransposeArgs_dst(AX), DI
        MOVQ    TransposeArgs_dstStride(AX), R8
        MOVQ    TransposeArgs_src(AX), SI
        MOVQ    TransposeArgs_srcStride(AX), R9
        MOVQ    TransposeArgs_rows(AX), R10
        MOVQ    TransposeArgs_cols(AX), R11
        SHLQ    $2, R8
        SHLQ    $2, R9
        LEAQ    (R9)(R9*2), R13
        LEAQ    (R8)(R8*2), AX
        TESTQ   R10, R10
        JZ      transposedone
        TESTQ   R11, R11
        JZ      transposedone

transposerows:
        MOVQ    SI, BX
        LEAQ    (SI)(R9*4), R12
        MOVQ    DI, DX
        MOVQ    R11, CX

transposecols:
        T_BLOCK
        ADDQ    $16, BX
        ADDQ    $16, R12
        LEAQ    (DX)(R8*4), DX
        SUBQ    $4, CX
        JNZ     transposecols
        LEAQ    (SI)(R9*T_ROWS), SI
        ADDQ    $(4*T_ROWS), DI
        SUBQ    $T_ROWS, R10
        JNZ     transposerows

transposedone:
        LANE_END
        RET
