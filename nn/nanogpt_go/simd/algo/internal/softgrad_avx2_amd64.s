//go:build amd64 && !purego

// The AVX2 (8 lanes) kernel of softmax_amd64.go: the SoftmaxGrad kernel (softgrad.h). The
// Go wrapper gives rows of a multiple of 8 floats.

#include "textflag.h"
#include "lanes_avx2_amd64.h"

// The kernel and the floats in a register (1 << SG_SHIFT).
#define NAME_SG ·SoftmaxGradAVX2Asm
#define SG_SHIFT 3

// The vector registers of softgrad.h.
#define G0 Y0
#define G1 Y1
#define G2 Y2
#define G3 Y3
#define V0 Y4
#define V1 Y5
#define V2 Y6
#define V3 Y7
#define P0 Y8
#define P1 Y9
#define P2 Y10
#define P3 Y15
#define G0X X0

#include "softgrad.h"
