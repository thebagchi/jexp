//go:build amd64 && !purego

// The AVX2 (8 lanes) kernel of packcols_amd64.go: the PackColumns kernel (packcols.h) for
// the 16 columns of the tile of the avx2 set. The Go wrapper gives k as a multiple of 8.

#include "textflag.h"
#include "lanes_avx2_amd64.h"

// The kernel, the columns of a panel and the floats in a register (1 << PC_SHIFT).
#define NAME_PC ·PackColumnsAVX2Asm
#define PC_WIDTH 16
#define PC_SHIFT 3

// PC_ROWS stores row m and row 4+m of the panel for the columns j..j+7: the low 128-bit
// parts of a (columns j..j+3) and b (j+4..j+7), then the high parts.
#define PC_ROWS(a, b, m, j)                            \
        AVX2_MM256_PERMUTE2X128_SI256(Y12, a, b, 0x20) \
        AVX2_MM256_PERMUTE2X128_SI256(Y13, a, b, 0x31) \
        F_MOV(PC_AT(m, j)(DI), Y12)                    \
        F_MOV(PC_AT(4+(m), j)(DI), Y13)

// PC_GROUP: the columns j..j+3 into Y0..Y3 and j+4..j+7 into Y4..Y7 (PC_QUAD with
// Y8..Y11), then the rows of the panel.
#define PC_GROUP(j)                               \
        PC_LOAD4(Y0, Y1, Y2, Y3)                  \
        PC_QUAD(Y0, Y1, Y2, Y3, Y8, Y9, Y10, Y11) \
        PC_LOAD4(Y4, Y5, Y6, Y7)                  \
        PC_QUAD(Y4, Y5, Y6, Y7, Y8, Y9, Y10, Y11) \
        PC_ROWS(Y0, Y4, 0, j)                     \
        PC_ROWS(Y1, Y5, 1, j)                     \
        PC_ROWS(Y2, Y6, 2, j)                     \
        PC_ROWS(Y3, Y7, 3, j)

// PC_STEP: the columns 0..7, then 8..15.
#define PC_STEP     \
        PC_GROUP(0) \
        PC_GROUP(8)

#include "packcols.h"
