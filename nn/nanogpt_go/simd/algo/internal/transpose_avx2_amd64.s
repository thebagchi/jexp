//go:build amd64 && !purego

// The AVX2 (Y registers) Transpose kernel of transpose_amd64.go (transpose.h,
// transpose_amd64.h): blocks of 8 x 4 values.

#include "textflag.h"
#include "go_asm.h"
#include "lanes_avx2_amd64.h"

// The kernel.
#define NAME_TRANSPOSE ·TransposeAVX2Asm

// The rows of a block and the vector registers of transpose.h.
#define T_ROWS 8
#define TR0 Y0
#define TR1 Y1
#define TR2 Y2
#define TR3 Y3
#define TX0 X0
#define TX1 X1
#define TX2 X2
#define TX3 X3
#define TT0 Y4
#define TT1 Y5
#define TT2 Y6
#define TT3 Y7

#include "transpose_amd64.h"
