//go:build amd64 && !purego

// The AVX-512 (16 lanes) kernel of packcols_amd64.go: the PackColumns kernel (packcols.h)
// for the 16 columns of the tile of the avx512 set (the tile of avx2). The Go wrapper
// gives k as a multiple of 16.

#include "textflag.h"
#include "lanes_avx512_amd64.h"

// The kernel, the columns of a panel and the floats in a register (1 << PC_SHIFT).
#define NAME_PC ·PackColumnsAVX512Asm
#define PC_WIDTH 16
#define PC_SHIFT 4

// PC_ROWS stores the rows m, 4+m, 8+m and 12+m of the panel: part q of a, b, c and d
// (columns 0..3, 4..7, 8..11, 12..15) holds the k value 4q+m; a 4x4 transpose of the
// 128-bit parts gives the rows.
#define PC_ROWS(a, b, c, d, m)                           \
        AVX512F_MM512_SHUFFLE_F32X4(Z24, a, b, 0x44)     \
        AVX512F_MM512_SHUFFLE_F32X4(Z25, a, b, 0xee)     \
        AVX512F_MM512_SHUFFLE_F32X4(Z26, c, d, 0x44)     \
        AVX512F_MM512_SHUFFLE_F32X4(Z27, c, d, 0xee)     \
        AVX512F_MM512_SHUFFLE_F32X4(Z16, Z24, Z26, 0x88) \
        AVX512F_MM512_SHUFFLE_F32X4(Z17, Z24, Z26, 0xdd) \
        AVX512F_MM512_SHUFFLE_F32X4(Z18, Z25, Z27, 0x88) \
        AVX512F_MM512_SHUFFLE_F32X4(Z19, Z25, Z27, 0xdd) \
        F_MOV(PC_AT(m, 0)(DI), Z16)                      \
        F_MOV(PC_AT(4+(m), 0)(DI), Z17)                  \
        F_MOV(PC_AT(8+(m), 0)(DI), Z18)                  \
        F_MOV(PC_AT(12+(m), 0)(DI), Z19)

// PC_STEP: the columns 0..15 into Z0..Z15, 4 at a time (PC_QUAD with Z16..Z23), then the
// rows of the panel.
#define PC_STEP                                         \
        PC_LOAD4(Z0, Z1, Z2, Z3)                        \
        PC_QUAD(Z0, Z1, Z2, Z3, Z16, Z17, Z18, Z19)     \
        PC_LOAD4(Z4, Z5, Z6, Z7)                        \
        PC_QUAD(Z4, Z5, Z6, Z7, Z20, Z21, Z22, Z23)     \
        PC_LOAD4(Z8, Z9, Z10, Z11)                      \
        PC_QUAD(Z8, Z9, Z10, Z11, Z16, Z17, Z18, Z19)   \
        PC_LOAD4(Z12, Z13, Z14, Z15)                    \
        PC_QUAD(Z12, Z13, Z14, Z15, Z20, Z21, Z22, Z23) \
        PC_ROWS(Z0, Z4, Z8, Z12, 0)                     \
        PC_ROWS(Z1, Z5, Z9, Z13, 1)                     \
        PC_ROWS(Z2, Z6, Z10, Z14, 2)                    \
        PC_ROWS(Z3, Z7, Z11, Z15, 3)

#include "packcols.h"
