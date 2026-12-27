//go:build amd64 && !purego

// The AVX2 (8 lanes) kernel of kvq8_amd64.go: the Q8 values of the KV cache (kvq8.h,
// kvq8_amd64.h).

#include "textflag.h"
#include "lanes_avx2_amd64.h"

// The kernel.
#define NAME_QAXPY ·AxpyRowsQ8AVX2Asm

// The vector registers of kvq8.h and kvq8_amd64.h; the registers of o (LANE_STEPS128R)
// come before them.
#define QP Y8
#define QT Y9
#define QS Y10

#include "kvq8_amd64.h"
