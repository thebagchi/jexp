//go:build amd64 && !purego

// The SSE2 (4 lanes) kernel of packcols_amd64.go: the PackColumns kernel (packcols.h) for
// the 8 columns of the tile of the sse set. The Go wrapper gives k as a multiple of 4.

#include "textflag.h"
#include "lanes_sse_amd64.h"

// The kernel, the columns of a panel and the floats in a register (1 << PC_SHIFT).
#define NAME_PC ·PackColumnsSSEAsm
#define PC_WIDTH 8
#define PC_SHIFT 2

// PC_STEP: columns 0..3 into X0..X3 and 4..7 into X4..X7 (PC_QUAD with X8..X11), then X_m
// and X_4+m are row m of the panel.
#define PC_STEP                                   \
        PC_LOAD4(X0, X1, X2, X3)                  \
        PC_QUAD(X0, X1, X2, X3, X8, X9, X10, X11) \
        PC_LOAD4(X4, X5, X6, X7)                  \
        PC_QUAD(X4, X5, X6, X7, X8, X9, X10, X11) \
        F_MOV(PC_AT(0, 0)(DI), X0)                \
        F_MOV(PC_AT(0, 4)(DI), X4)                \
        F_MOV(PC_AT(1, 0)(DI), X1)                \
        F_MOV(PC_AT(1, 4)(DI), X5)                \
        F_MOV(PC_AT(2, 0)(DI), X2)                \
        F_MOV(PC_AT(2, 4)(DI), X6)                \
        F_MOV(PC_AT(3, 0)(DI), X3)                \
        F_MOV(PC_AT(3, 4)(DI), X7)

#include "packcols.h"
