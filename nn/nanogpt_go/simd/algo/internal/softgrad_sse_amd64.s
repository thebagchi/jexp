//go:build amd64 && !purego

// The SSE2 (4 lanes) kernel of softmax_amd64.go: the SoftmaxGrad kernel (softgrad.h). The
// Go wrapper gives rows of a multiple of 4 floats.

#include "textflag.h"
#include "lanes_sse_amd64.h"

// The kernel and the floats in a register (1 << SG_SHIFT).
#define NAME_SG ·SoftmaxGradSSEAsm
#define SG_SHIFT 2

// The vector registers of softgrad.h.
#define G0 X0
#define G1 X1
#define G2 X2
#define G3 X3
#define V0 X4
#define V1 X5
#define V2 X6
#define V3 X7
#define P0 X8
#define P1 X9
#define P2 X10
#define P3 X15
#define G0X X0

#include "softgrad.h"
