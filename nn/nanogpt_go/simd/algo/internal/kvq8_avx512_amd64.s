//go:build amd64 && !purego

// The AVX512F (16 lanes) kernel of kvq8_amd64.go: the Q8 values of the KV cache (kvq8.h,
// kvq8_amd64.h).

#include "textflag.h"
#include "lanes_avx512_amd64.h"

// The kernel.
#define NAME_QAXPY ·AxpyRowsQ8AVX512Asm

// The vector registers of kvq8.h and kvq8_amd64.h; the registers of o (LANE_STEPS128R)
// come before them.
#define QP Z8
#define QT Z9
#define QS Z10

#include "kvq8_amd64.h"
