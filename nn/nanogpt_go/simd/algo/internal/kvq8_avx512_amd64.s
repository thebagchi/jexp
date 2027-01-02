//go:build amd64 && !purego

// The AVX512F (16 lanes) kernels of kvq8_amd64.go: the Q8, Q4 and Q1 values of the KV cache
// (kvq8.h, kvq8_amd64.h).

#include "textflag.h"
#include "lanes_avx512_amd64.h"

// The kernels.
#define NAME_QAXPY ·AxpyRowsQ8AVX512Asm
#define NAME_QAXPY4 ·AxpyRowsQ4AVX512Asm
#define NAME_QAXPY1 ·AxpyRowsQ1AVX512Asm
#define NAME_QAXPY4B ·AxpyRowsQ4BiasAVX512Asm
#define NAME_QAXPY1B ·AxpyRowsQ1BiasAVX512Asm
#define NAME_QENC4 ·EncodeRowQ4AVX512Asm
#define NAME_QENC1 ·EncodeRowQ1AVX512Asm

// The vector registers of kvq8.h and kvq8_amd64.h; the registers of o (LANE_STEPS128R)
// come before them.
#define QP Z8
#define QT Z9
#define QS Z10
#define QH Z4
#define QB Z5
#define QZ Z6
#define QF Z7
#define QP2 Z13

// The vector registers of the Q4 encoder (kvq8.h), and their X names.
#define QEMP Z0
#define QEMN Z1
#define QET Z2
#define QEM Z3
#define QEA Z4
#define QEB Z5
#define QED Z6
#define QEID Z7
#define QEL Z8
#define QEH Z9
#define QEZ Z10
#define QEMPX X0
#define QEMNX X1
#define QEAX X4
#define QEDX X6
#define QELX X8

// The Q1 encoder (kvq8_amd64.h): the partial sums in Z6 (QED), 4 steps; the bits from
// VCMPPS (x >= 0, ordered) into K2 and KMOVW, 16 for each step.
#define QE1_ZERO F_ZERO(Z6)
#define QE1_STEPS(m) m(0, Z6) m(1, Z6) m(2, Z6) m(3, Z6)

#define QE1_BITS(s)                                 \
        AVX512F_MM512_CMP_PS_MASK(K2, QET, QEZ, 13) \
        AVX512F_CVTMASK16_U32(R9, K2)               \
        SHLQ    $(16*(s)), R9                       \
        ORQ     R9, BX
#define QE1_FOLD F_HSUM(Z6)

#include "kvq8_amd64.h"
