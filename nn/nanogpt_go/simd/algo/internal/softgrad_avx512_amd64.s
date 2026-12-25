//go:build amd64 && !purego

// The AVX-512 (16 lanes) kernel of softmax_amd64.go: the SoftmaxGrad kernel (softgrad.h). The
// Go wrapper gives rows of a multiple of 16 floats.

#include "textflag.h"
#include "lanes_avx512_amd64.h"

// The kernel and the floats in a register (1 << SG_SHIFT).
#define NAME_SG ·SoftmaxGradAVX512Asm
#define SG_SHIFT 4

// The vector registers of softgrad.h.
#define G0 Z0
#define G1 Z1
#define G2 Z2
#define G3 Z3
#define V0 Z4
#define V1 Z5
#define V2 Z6
#define V3 Z7
#define P0 Z8
#define P1 Z9
#define P2 Z10
#define P3 Z15
#define G0X X0

#include "softgrad.h"
