//go:build amd64 && !purego

// The SSE2 (4 lanes) kernels of kvq8_amd64.go: the Q8, Q4 and Q1 values of the KV cache
// (kvq8.h, kvq8_amd64.h).

#include "textflag.h"
#include "lanes_sse_amd64.h"

// The kernels.
#define NAME_QAXPY ·AxpyRowsQ8SSEAsm
#define NAME_QAXPY4 ·AxpyRowsQ4SSEAsm
#define NAME_QAXPY1 ·AxpyRowsQ1SSEAsm
#define NAME_QAXPY4B ·AxpyRowsQ4BiasSSEAsm
#define NAME_QAXPY1B ·AxpyRowsQ1BiasSSEAsm
#define NAME_QENC4 ·EncodeRowQ4SSEAsm
#define NAME_QENC1 ·EncodeRowQ1SSEAsm

// The vector registers of kvq8.h and kvq8_amd64.h; the registers of o (LANE_STEPS128R)
// come before them.
#define QP X8
#define QT X9
#define QS X10
#define QH X15
#define QB X12
#define QZ X13
#define QF X11
#define QP2 X13 // the register of QZ: QZ is only in NAME_QAXPY1, QP2 only in NAME_QAXPY1B

// The vector registers of the Q4 encoder (kvq8.h), and their X names.
#define QEMP X0
#define QEMN X1
#define QET X2
#define QEM X3
#define QEA X4
#define QEB X5
#define QED X6
#define QEID X7
#define QEL X8
#define QEH X9
#define QEZ X10
#define QEMPX X0
#define QEMNX X1
#define QEAX X4
#define QEDX X6
#define QELX X8

// The Q1 encoder (kvq8_amd64.h): the 4 registers of the partial sums X6 (QED) X7 X8 X9,
// 16 steps; the bits from CMPPS (0 <= x, QEB) and MOVMSKPS, 4 for each step.
#define QE1_ZERO   \
        F_ZERO(X6) \
        F_ZERO(X7) \
        F_ZERO(X8) \
        F_ZERO(X9)

#define QE1_STEPS(m)                                                                  \
        m(0, X6) m(1, X7) m(2, X8) m(3, X9) m(4, X6) m(5, X7) m(6, X8) m(7, X9)       \
        m(8, X6) m(9, X7) m(10, X8) m(11, X9) m(12, X6) m(13, X7) m(14, X8) m(15, X9)

#define QE1_BITS(s)                 \
        F_ZERO(QEB)                 \
        SSE_MM_CMPGE_PS(QET, QEB)   \
        SSE_MM_MOVEMASK_PS(R9, QEB) \
        SHLQ    $(4*(s)), R9        \
        ORQ     R9, BX

#define QE1_FOLD          \
        F_ADD(X6, X6, X8) \
        F_ADD(X7, X7, X9) \
        F_ADD(X6, X6, X7) \
        F_HSUM(X6)

#include "kvq8_amd64.h"
