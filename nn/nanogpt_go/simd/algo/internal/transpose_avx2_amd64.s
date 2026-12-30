//go:build amd64 && !purego

// The AVX2 (X registers, VEX) Transpose kernel of transpose_amd64.go (transpose.h,
// transpose_amd64.h).

#include "textflag.h"
#include "lanes_avx2_amd64.h"

// The kernel.
#define NAME_TRANSPOSE ·TransposeAVX2Asm

// The vector registers of transpose.h.
#define TR0 X0
#define TR1 X1
#define TR2 X2
#define TR3 X3
#define TT0 X4
#define TT1 X5
#define TT2 X6
#define TT3 X7

#include "transpose_amd64.h"
