//go:build amd64 && !purego

// The SSE2 (X registers) Transpose kernel of transpose_amd64.go (transpose.h,
// transpose_amd64.h): blocks of 4 x 4 values.

#include "textflag.h"
#include "go_asm.h"
#include "lanes_sse_amd64.h"

// The kernel.
#define NAME_TRANSPOSE ·TransposeSSEAsm

// The rows of a block and the vector registers of transpose.h.
#define T_ROWS 4
#define TR0 X0
#define TR1 X1
#define TR2 X2
#define TR3 X3
#define TX0 X0
#define TX1 X1
#define TX2 X2
#define TX3 X3
#define TT0 X4
#define TT1 X5
#define TT2 X6
#define TT3 X7

#include "transpose_amd64.h"
