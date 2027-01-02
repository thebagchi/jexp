//go:build amd64 && !purego

// The AVX2 (8 lanes) kernels of layernorm_amd64.go: the layernorm kernels (layernorm.h).
// The Go wrappers give rows of a multiple of 16 floats.

#include "textflag.h"
#include "go_asm.h"
#include "lanes_avx2_amd64.h"

// The kernels.
#define NAME_NF ·NormForwardAVX2Asm
#define NAME_NB ·NormBackwardAVX2Asm

// The vector registers of layernorm.h.
#define S0 Y0
#define S1 Y1
#define S2 Y2
#define S3 Y3
#define T0 Y4
#define T1 Y5
#define D0 Y6
#define D1 Y7
#define DN0 Y8
#define DN1 Y9
#define MEAN Y10
#define RSTD Y15
#define MEANX X10
#define RSTDX X15

#include "layernorm.h"
