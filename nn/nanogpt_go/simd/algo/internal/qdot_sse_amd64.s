//go:build amd64 && !purego

// The SSE2 kernels of qdot_amd64.go: the integer dot4 kernels (qdot.h) with X registers,
// one part of 16 bytes in a register. A byte product is two PMADDWD of the 16-bit values
// of the even and of the odd bytes.

#include "textflag.h"
#include "go_asm.h"
#include "lanes_sse_amd64.h"

// The kernels.
#define NAME_P8 ·Dot4IntQ8PackedSSEAsm
#define NAME_P4 ·Dot4IntQ4PackedSSEAsm
#define NAME_I8 ·Dot4IntQ8SSEAsm
#define NAME_I4 ·Dot4IntQ4SSEAsm
#define NAME_I1 ·Dot4IntQ1SSEAsm
#define NAME_R1 ·Dot4RowsQ1SSEAsm

// The vector registers of qdot.h.
#define QACC X0
#define QI0 X1
#define QI0X X1
#define QI1 X2
#define QI2 X3
#define QI3 X4
#define QW X5
#define QX X6
#define QH X7
#define QS X8
#define QD X9
#define QC X10
#define QT X15

#include "qdot.h"
