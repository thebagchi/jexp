//go:build amd64 && !purego

// The AVX2 (8 lanes) kernels of kvq8_amd64.go: the Q8, Q4 and Q1 values of the KV cache
// (kvq8.h, kvq8_amd64.h).

#include "textflag.h"
#include "lanes_avx2_amd64.h"

// The kernels.
#define NAME_QAXPY ·AxpyRowsQ8AVX2Asm
#define NAME_QAXPY4 ·AxpyRowsQ4AVX2Asm
#define NAME_QAXPY1 ·AxpyRowsQ1AVX2Asm
#define NAME_QAXPY4B ·AxpyRowsQ4BiasAVX2Asm
#define NAME_QAXPY1B ·AxpyRowsQ1BiasAVX2Asm
#define NAME_QENC4 ·EncodeRowQ4AVX2Asm
#define NAME_QENC1 ·EncodeRowQ1AVX2Asm

// The vector registers of kvq8.h and kvq8_amd64.h; the registers of o (LANE_STEPS128R)
// come before them.
#define QP Y8
#define QT Y9
#define QS Y10
#define QH Y4
#define QB Y5
#define QZ Y6
#define QF Y7
#define QP2 Y13

// The vector registers of the Q4 encoder (kvq8.h), and their X names.
#define QEMP Y0
#define QEMN Y1
#define QET Y2
#define QEM Y3
#define QEA Y4
#define QEB Y5
#define QED Y6
#define QEID Y7
#define QEL Y8
#define QEH Y9
#define QEZ Y10
#define QEMPX X0
#define QEMNX X1
#define QEAX X4
#define QEDX X6
#define QELX X8

// The Q1 encoder (kvq8_amd64.h): the 2 registers of the partial sums Y6 (QED) Y7, 8
// steps; the bits from VCMPPS (x >= 0, ordered) and VMOVMSKPS, 8 for each step.
#define QE1_ZERO   \
        F_ZERO(Y6) \
        F_ZERO(Y7)

#define QE1_STEPS(m)                                                            \
        m(0, Y6) m(1, Y7) m(2, Y6) m(3, Y7) m(4, Y6) m(5, Y7) m(6, Y6) m(7, Y7)

#define QE1_BITS(s)                         \
        AVX_MM256_CMP_PS(QEB, QET, QEZ, 13) \
        AVX_MM256_MOVEMASK_PS(R9, QEB)      \
        SHLQ    $(8*(s)), R9                \
        ORQ     R9, BX

#define QE1_FOLD          \
        F_ADD(Y6, Y6, Y7) \
        F_HSUM(Y6)

#include "kvq8_amd64.h"
