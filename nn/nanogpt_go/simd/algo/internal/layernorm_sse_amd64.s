//go:build amd64 && !purego

// The SSE2 (4 lanes) kernels of layernorm_amd64.go: the layernorm kernels (layernorm.h).
// The Go wrappers give rows of a multiple of 8 floats.

#include "textflag.h"
#include "go_asm.h"
#include "lanes_sse_amd64.h"

// The kernels.
#define NAME_NF ·NormForwardSSEAsm
#define NAME_NB ·NormBackwardSSEAsm

// The vector registers of layernorm.h.
#define S0 X0
#define S1 X1
#define S2 X2
#define S3 X3
#define T0 X4
#define T1 X5
#define D0 X6
#define D1 X7
#define DN0 X8
#define DN1 X9
#define MEAN X10
#define RSTD X15
#define MEANX X10
#define RSTDX X15

#include "layernorm.h"
