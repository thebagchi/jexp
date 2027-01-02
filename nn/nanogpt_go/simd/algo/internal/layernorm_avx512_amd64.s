//go:build amd64 && !purego

// The AVX-512 (16 lanes) kernels of layernorm_amd64.go: the layernorm kernels (layernorm.h).
// The Go wrappers give rows of a multiple of 32 floats.

#include "textflag.h"
#include "go_asm.h"
#include "lanes_avx512_amd64.h"

// The kernels.
#define NAME_NF ·NormForwardAVX512Asm
#define NAME_NB ·NormBackwardAVX512Asm

// The vector registers of layernorm.h.
#define S0 Z0
#define S1 Z1
#define S2 Z2
#define S3 Z3
#define T0 Z4
#define T1 Z5
#define D0 Z6
#define D1 Z7
#define DN0 Z8
#define DN1 Z9
#define MEAN Z10
#define RSTD Z15
#define MEANX X10
#define RSTDX X15

#include "layernorm.h"
